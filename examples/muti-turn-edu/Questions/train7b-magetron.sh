#!/bin/bash

set -e

# ============================================================================
# 设置路径
# ============================================================================
PROJECT_DIR="/inspire/qb-ilm/project/ai4education/public/wwb/elemes_agent_lightning"
WORKSPACE_DIR="${PROJECT_DIR}/examples/Contextualized_Questions"
LOG_DIR="${WORKSPACE_DIR}/logs/qwen7b_2gpu"
WANDB_LOG_DIR="${WORKSPACE_DIR}/wandb_logs/qwen7b_2gpu"

cd ${PROJECT_DIR}
source .venv/bin/activate
cd ${WORKSPACE_DIR}
mkdir -p ${LOG_DIR} ${WANDB_LOG_DIR}
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# ============================================================================
# 🔥 关键修复：正确检测网络接口
# ============================================================================
echo "=== 网络接口检测 ==="

# 获取可用的网络接口（排除 lo、docker、veth 等虚拟接口）
get_valid_interface() {
    # 优先级：eth0 > bond0 > ens* > eno* > 其他物理接口
    for iface in eth0 bond0; do
        if ip addr show ${iface} &>/dev/null; then
            local ip=$(ip addr show ${iface} | grep "inet " | awk '{print $2}' | cut -d'/' -f1 | head -1)
            if [ -n "${ip}" ]; then
                echo "${iface}"
                return 0
            fi
        fi
    done

    # 查找 ens* 或 eno* 接口
    for iface in $(ip link show | grep -oP '(ens|eno)\w+' | head -5); do
        local ip=$(ip addr show ${iface} 2>/dev/null | grep "inet " | awk '{print $2}' | cut -d'/' -f1 | head -1)
        if [ -n "${ip}" ]; then
            echo "${iface}"
            return 0
        fi
    done

    # 最后尝试获取默认路由的接口
    local default_iface=$(ip route | grep default | awk '{print $5}' | head -1)
    if [ -n "${default_iface}" ]; then
        echo "${default_iface}"
        return 0
    fi

    # 回退到 lo（本地回环）
    echo "lo"
}

SOCKET_IF=$(get_valid_interface)
MY_IP=$(ip addr show ${SOCKET_IF} | grep "inet " | awk '{print $2}' | cut -d'/' -f1 | head -1)

# 如果还是获取不到，使用 127.0.0.1
if [ -z "${MY_IP}" ]; then
    SOCKET_IF="lo"
    MY_IP="127.0.0.1"
fi

echo "✓ 检测到网络接口: ${SOCKET_IF}"
echo "✓ 本节点 IP: ${MY_IP}"
echo ""

# ============================================================================
# 环境变量配置
# ============================================================================
export TORCH_CUDA_ARCH_LIST="9.0"
export TORCH_SYMM_MEM_DISABLE_MULTICAST=1
export NCCL_NVLS_ENABLE=0
export CUDA_HOME=/usr/local/cuda
export CUDA_VISIBLE_DEVICES=0,1
export AGENTLIGHTNING_TRIPLET_SAVE_PATH=${WORKSPACE_DIR}/triplets
export AGENTLIGHTNING_REWARD_BLEND_WEIGHT=0.5
export WANDB_MODE=offline
export WANDB_DIR=${WANDB_LOG_DIR}
export VLLM_USE_V1=1
export VLLM_DISABLE_SYMM_MEM=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENGINE_ITERATION_TIMEOUT_S=1800
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_NVLS_ENABLE=0
export VLLM_ATTENTION_BACKEND=FLASH_ATTN

# Ray 连接超时设置
export RAY_gcs_rpc_server_connect_timeout_s=60
export RAY_raylet_client_connect_timeout_ms=60000
export RAY_JOB_SUBMISSION_CLIENT_TIMEOUT_S=60

# ============================================================================
# 🔥🔥🔥 关键修复：正确设置网络接口环境变量
# ============================================================================
# NCCL 配置
export NCCL_SOCKET_IFNAME=${SOCKET_IF}
export NCCL_IB_DISABLE=1
export NCCL_P2P_LEVEL=NVL
export NCCL_DEBUG=WARN

# 🔥 Gloo 配置 - 必须是具体的接口名，不能是 "auto"
export GLOO_SOCKET_IFNAME=${SOCKET_IF}

# 🔥 PyTorch 分布式配置
export TP_SOCKET_IFNAME=${SOCKET_IF}
export MASTER_ADDR=${MY_IP}
export MASTER_PORT=29500

# ============================================================================
# 分布式超时配置
# ============================================================================
export NCCL_TIMEOUT=1800
export TORCH_NCCL_BLOCKING_WAIT=1
export GLOO_TIMEOUT=1800000
export TORCH_DISTRIBUTED_TIMEOUT=1800
export TORCH_DIST_INIT_BARRIER_TIMEOUT=1800
export TORCH_NCCL_BLOCKING_WAIT=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=0

# ============================================================================
# 单节点配置
# ============================================================================
GPUS_PER_NODE=2
RAY_PORT=${RAY_PORT:-6379}
RAY_DASHBOARD_PORT=8265

# ============================================================================
# 打印关键配置（调试用）
# ============================================================================
echo "=== 关键网络配置 ==="
echo "  SOCKET_IF: ${SOCKET_IF}"
echo "  MY_IP: ${MY_IP}"
echo "  NCCL_SOCKET_IFNAME: ${NCCL_SOCKET_IFNAME}"
echo "  GLOO_SOCKET_IFNAME: ${GLOO_SOCKET_IFNAME}"
echo "  MASTER_ADDR: ${MASTER_ADDR}"
echo "  MASTER_PORT: ${MASTER_PORT}"
echo ""

# 验证接口存在
echo "=== 验证网络接口 ==="
if ip addr show ${SOCKET_IF} &>/dev/null; then
    echo "✓ 接口 ${SOCKET_IF} 存在"
    ip addr show ${SOCKET_IF} | grep "inet "
else
    echo "❌ 接口 ${SOCKET_IF} 不存在！"
    echo "可用接口列表："
    ip link show | grep -E "^[0-9]+:" | awk -F: '{print $2}'
    exit 1
fi
echo ""

# ============================================================================
# 启动 Ray (单节点模式)
# ============================================================================
echo "=== 启动 Ray 进程 (单节点模式) ==="

# 清理旧进程
ray stop --force 2>/dev/null || true
pkill -9 -f "ray::" 2>/dev/null || true
rm -rf /tmp/ray/* 2>/dev/null || true
sleep 3

LOG_FILE="${LOG_DIR}/training_${TIMESTAMP}.log"

echo "🚀 正在启动 Ray Head 节点..."

ray start \
    --head \
    --node-ip-address=${MY_IP} \
    --port=${RAY_PORT} \
    --dashboard-host=0.0.0.0 \
    --dashboard-port=${RAY_DASHBOARD_PORT} \
    --num-gpus=${GPUS_PER_NODE} \
    --disable-usage-stats \
    --block &

RAY_PID=$!

# 等待 Ray 启动
echo "⏳ 等待 Ray 启动..."
for i in {1..30}; do
    if ray status >/dev/null 2>&1; then
        echo "✅ Ray 服务已就绪！"
        break
    fi
    if [ $i -eq 30 ]; then
        echo "❌ Ray 启动超时！"
        exit 1
    fi
    sleep 2
done

# 验证 GPU 可用
echo "🔍 验证 GPU 资源..."
python -c "
import ray
ray.init(address='auto', logging_level=50)
resources = ray.cluster_resources()
gpus = resources.get('GPU', 0)
print(f'可用 GPU 数量: {gpus}')
if gpus < 2:
    print('⚠️ 警告: GPU 数量不足!')
ray.shutdown()
"

# ============================================================================
# 开始训练
# ============================================================================
echo ""
echo "=============================================="
echo "🎯 开始训练 Qwen2.5-7B (单节点 2 GPU)"
echo "=============================================="
echo "  - 训练脚本: train_question_generation_agent_7b.py"
echo "  - GPU 数量: ${GPUS_PER_NODE}"
echo "  - 日志文件: ${LOG_FILE}"
echo "=============================================="
echo ""

# 运行训练脚本
python train_question_generation_agent_7b.py 2>&1 | tee ${LOG_FILE}

# ============================================================================
# 清理
# ============================================================================
echo ""
echo "🧹 清理 Ray 进程..."
ray stop --force

echo "✅ 训练完成！"
echo "日志保存在: ${LOG_FILE}"
