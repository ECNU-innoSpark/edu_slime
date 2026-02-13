#!/bin/bash

set -e

# ============================================================================
# 设置路径
# ============================================================================
PROJECT_DIR="/inspire/hdd/project/ai4education/bishuzhen-CZXS24220022/agent-lightning"
WORKSPACE_DIR="${PROJECT_DIR}/examples/Contextualized_Questions"
LOG_DIR="${WORKSPACE_DIR}/logs/jiaoan235b"
WANDB_LOG_DIR="${WORKSPACE_DIR}/wandb_logs/jiaoan235b"

cd ${PROJECT_DIR}
source .venv/bin/activate
cd ${WORKSPACE_DIR}
mkdir -p ${LOG_DIR} ${WANDB_LOG_DIR}
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# ============================================================================
# 环境变量配置
# ============================================================================
export TORCH_CUDA_ARCH_LIST="9.0"
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export AGENTLIGHTNING_TRIPLET_SAVE_PATH=${WORKSPACE_DIR}/triplets
export AGENTLIGHTNING_REWARD_BLEND_WEIGHT=0.5
export WANDB_MODE=offline
export WANDB_DIR=${WANDB_LOG_DIR}
export VLLM_USE_V1=1
export VLLM_DISABLE_SYMM_MEM=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENGINE_ITERATION_TIMEOUT_S=3600
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_NVLS_ENABLE=0
export VLLM_ATTENTION_BACKEND=FLASH_ATTN

# Ray 连接超时设置 (60s)
export RAY_gcs_rpc_server_connect_timeout_s=60
export RAY_raylet_client_connect_timeout_ms=60000
export RAY_JOB_SUBMISSION_CLIENT_TIMEOUT_S=60

# ============================================================================
# 🔥🔥🔥 关键修改：大幅增加分布式超时时间 🔥🔥🔥
# ============================================================================
# 235B 模型有 118 个分片，加载需要很长时间
# 设置为 2 小时 (7200秒)
export NCCL_TIMEOUT=7200

export TORCH_NCCL_BLOCKING_WAIT=1

# 🔥 Gloo 超时单位是毫秒，设置为 2 小时
export GLOO_TIMEOUT=7200000

# 🔥 PyTorch 分布式超时
export TORCH_DISTRIBUTED_TIMEOUT=7200

# 🔥🔥🔥 新增：PyTorch 初始化超时设置 🔥🔥🔥
export TORCH_DIST_INIT_BARRIER_TIMEOUT=7200
export TORCH_NCCL_BLOCKING_WAIT=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=0

# 🔥🔥🔥 新增：Rendezvous 超时 (针对多节点初始化) 🔥🔥🔥
export TORCH_ELASTIC_RENDEZVOUS_TIMEOUT=7200
export TORCHELASTIC_RESTART_COUNT=3

# 🔥🔥🔥 新增：FSDP/verl 相关超时 🔥🔥🔥
export VERL_INIT_TIMEOUT=7200
export FSDP_TIMEOUT=7200

# ============================================================================
# 集群配置
# ============================================================================
TOTAL_NODES=8
GPUS_PER_NODE=8
EXPECTED_GPUS=$((TOTAL_NODES * GPUS_PER_NODE))
RAY_PORT=${RAY_PORT:-6379}
RAY_DASHBOARD_PORT=8265

# ============================================================================
# 获取本节点 IP
# ============================================================================
echo "=== 网络接口检测 ==="
MY_IP=""
SOCKET_IF=""
if ip addr show bond0 &>/dev/null; then
    MY_IP=$(ip addr show bond0 | grep "inet " | awk '{print $2}' | cut -d'/' -f1 | head -1)
    [ -n "${MY_IP}" ] && SOCKET_IF="bond0"
fi
if [ -z "${MY_IP}" ] && ip addr show cilium_host &>/dev/null; then
    MY_IP=$(ip addr show cilium_host | grep "inet " | awk '{print $2}' | cut -d'/' -f1 | head -1)
    [ -n "${MY_IP}" ] && SOCKET_IF="cilium_host"
fi
if [ -z "${MY_IP}" ]; then
    MY_IP=$(hostname -I | awk '{print $1}')
    SOCKET_IF="auto"
fi
if [ -z "${MY_IP}" ]; then
    echo "❌ 错误: 无法获取本节点 IP!"
    exit 1
fi
echo "本节点 IP: ${MY_IP} (接口: ${SOCKET_IF})"
echo ""

# ============================================================================
# 协调文件设置 & Session ID 生成
# ============================================================================
if [ -n "${SLURM_JOB_ID}" ]; then
    SESSION_ID="${SLURM_JOB_ID}"
    COORD_DIR="${WORKSPACE_DIR}/.cluster_coord_${SESSION_ID}"
else
    COORD_DIR="${WORKSPACE_DIR}/.cluster_coord_manual"
    SESSION_ID="manual_session"
fi

COORD_FILE="${COORD_DIR}/head_info"
LOCK_FILE="${COORD_DIR}/lock"
WORKER_COUNT_FILE="${COORD_DIR}/worker_count"
mkdir -p ${COORD_DIR}

echo "任务 Session ID: ${SESSION_ID}"
echo "协调目录: ${COORD_DIR}"

acquire_lock() {
    local max_wait=120
    local wait_count=0
    while ! mkdir "${LOCK_FILE}" 2>/dev/null; do
        wait_count=$((wait_count + 1))
        if [ ${wait_count} -ge ${max_wait} ]; then
            rm -rf "${LOCK_FILE}"
            mkdir "${LOCK_FILE}"
            break
        fi
        sleep 1
    done
}

release_lock() {
    rm -rf "${LOCK_FILE}"
}

NODE_RANK="${RANK:-${SLURM_PROCID:-${PMI_RANK:-${OMPI_COMM_WORLD_RANK:-}}}}"
if [ "${NODE_RANK}" = "0" ]; then
    rm -f "${COORD_FILE}" "${WORKER_COUNT_FILE}"
    rm -rf "${LOCK_FILE}"
    echo "🧹 [HEAD] 已初始化协调目录"
fi

# ============================================================================
# 节点角色判定与 MASTER_ADDR
# ============================================================================
echo "=== 节点角色判定 ==="

if [ -z "${NODE_RANK}" ]; then
    acquire_lock
    if [ ! -f "${COORD_FILE}" ]; then
        NODE_RANK=0
        echo "${SESSION_ID}:${MY_IP}" > "${COORD_FILE}"
        echo "0" > "${WORKER_COUNT_FILE}"
    else
        CURRENT_COUNT=$(cat "${WORKER_COUNT_FILE}" 2>/dev/null || echo "0")
        NODE_RANK=$((CURRENT_COUNT + 1))
        echo "${NODE_RANK}" > "${WORKER_COUNT_FILE}"
    fi
    release_lock
fi
echo "当前 RANK: ${NODE_RANK}"

MASTER_ADDR=""

if [ "${NODE_RANK}" = "0" ]; then
    MASTER_ADDR="${MY_IP}"
    echo "${SESSION_ID}:${MY_IP}" > "${COORD_FILE}"
else
    echo "⏳ 正在等待 Head 节点启动 (Session: ${SESSION_ID})..."
    for i in {1..300}; do
        if [ -f "${COORD_FILE}" ]; then
            FILE_CONTENT=$(cat "${COORD_FILE}")
            READ_SESSION_ID=$(echo "${FILE_CONTENT}" | cut -d':' -f1)
            READ_IP=$(echo "${FILE_CONTENT}" | cut -d':' -f2)
            if [ "${READ_SESSION_ID}" = "${SESSION_ID}" ]; then
                if [[ "${READ_IP}" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
                    MASTER_ADDR="${READ_IP}"
                    echo "✓ 成功获取 Head IP: ${MASTER_ADDR} (Session 匹配)"
                    break
                fi
            else
                if [ $((i % 10)) -eq 1 ]; then
                    echo "   ⚠ 检测到不匹配的 Session ID (${READ_SESSION_ID} != ${SESSION_ID})，等待 Head 更新..."
                fi
            fi
        fi
        sleep 2
    done
fi

if [ -z "${MASTER_ADDR}" ]; then
    echo "❌ 错误: 无法获取 Head IP，超时退出！"
    exit 1
fi

echo "最终 HEAD 地址: ${MASTER_ADDR}"
echo ""

# ============================================================================
# 配置 NCCL
# ============================================================================
export NCCL_SOCKET_IFNAME=${SOCKET_IF}
export GLOO_SOCKET_IFNAME=${SOCKET_IF}
export TP_SOCKET_IFNAME=${SOCKET_IF}

if ls /sys/class/infiniband/mlx5_* 1> /dev/null 2>&1; then
    echo "✓ 检测到 InfiniBand 设备，启用 RDMA"
    export NCCL_IB_DISABLE=0
    HCA_LIST=$(for i in /sys/class/infiniband/mlx5_*; do [ "$(cat $i/ports/1/state 2>/dev/null | awk '{print $2}')" = "ACTIVE" ] && echo -n "$(basename $i),"; done)
    export NCCL_IB_HCA=${HCA_LIST%,}
    echo "  NCCL_IB_HCA: ${NCCL_IB_HCA}"
else
    echo "⚠️  未检测到 IB 设备，使用 TCP"
    export NCCL_IB_DISABLE=1
fi

# 🔥 降低 NCCL DEBUG 级别，减少日志量
export NCCL_DEBUG=WARN

# ============================================================================
# 🔥🔥🔥 新增：预热模型缓存 (可选但推荐) 🔥🔥🔥
# ============================================================================
MODEL_PATH="/inspire/hdd/project/ai4education/public/Models/Qwen/Qwen3-235B-A22B-Instruct-2507"  # 修改为实际路径
if [ -d "${MODEL_PATH}" ]; then
    echo "📁 预热模型文件缓存..."
    # 触发文件系统缓存，加速后续加载
    find "${MODEL_PATH}" -name "*.safetensors" -exec cat {} > /dev/null \; 2>/dev/null &
    PREHEAT_PID=$!
fi

# ============================================================================
# 启动 Ray
# ============================================================================
echo "=== 启动 Ray 进程 ==="
ray stop --force 2>/dev/null || true
pkill -9 -f "ray::" 2>/dev/null || true
rm -rf /tmp/ray/* 2>/dev/null || true
sleep 3

LOG_FILE="${LOG_DIR}/training_${TIMESTAMP}_rank${NODE_RANK}.log"
NODE_RESOURCE="{\"node_${NODE_RANK}\": 1}"

# ----------------------------------------------------------------------------
# HEAD 节点
# ----------------------------------------------------------------------------
if [ "${NODE_RANK}" = "0" ]; then
    echo "🚀 [HEAD] 正在启动 Ray Head 节点..."

    # 🔥 等待预热完成
    if [ -n "${PREHEAT_PID}" ]; then
        echo "⏳ 等待模型预热完成..."
        wait ${PREHEAT_PID} 2>/dev/null || true
    fi

    ray start \
        --head \
        --node-ip-address=${MY_IP} \
        --port=${RAY_PORT} \
        --dashboard-host=0.0.0.0 \
        --dashboard-port=${RAY_DASHBOARD_PORT} \
        --num-gpus=${GPUS_PER_NODE} \
        --resources="${NODE_RESOURCE}" \
        --disable-usage-stats \
        --block &

    echo "⏳ 等待本地 Ray 启动..."
    for i in {1..60}; do
        if ray status >/dev/null 2>&1; then
            echo "✅ Head 节点 Ray 服务已就绪！"
            break
        fi
        sleep 2
    done

    # 🔥 增加等待时间，235B 模型节点启动慢
    echo "⏳ 等待 Worker 加入 (最长等待 30 分钟)..."
    for i in {1..360}; do
        CURRENT_NODES=$(python -c "
import ray
try:
    ray.init(address='auto', logging_level=50)
    active_nodes = [n for n in ray.nodes() if n['Alive']]
    print(len(active_nodes))
except:
    print('0')
")
        echo "Wait Loop [${i}/360]: Detected ${CURRENT_NODES}/${TOTAL_NODES} nodes"
        if [ "${CURRENT_NODES}" -ge "${TOTAL_NODES}" ]; then
            echo "✅ 集群全员就绪！(Nodes: ${CURRENT_NODES})"
            break
        fi
        sleep 5
    done

    # 🔥🔥🔥 新增：启动前再等待一段时间确保所有节点稳定 🔥🔥🔥
    echo "⏳ 额外等待 30 秒确保集群稳定..."
    sleep 30

    echo "🎯 开始训练..."

    # 🔥🔥🔥 关键：在 Python 中也设置超时 🔥🔥🔥
    python -c "
import torch.distributed as dist
import datetime
import os

# 设置默认超时为 2 小时
os.environ['TORCH_DISTRIBUTED_TIMEOUT'] = '7200'
" 2>/dev/null || true

    python train_question_generation_agent_235b.py 2>&1 | tee ${LOG_FILE}

    if [ -n "${SLURM_JOB_ID}" ]; then
        rm -rf "${COORD_DIR}"
    fi
    ray stop --force

# ----------------------------------------------------------------------------
# WORKER 节点
# ----------------------------------------------------------------------------
else
    echo "🔗 [WORKER ${NODE_RANK}] 准备加入 Head: ${MASTER_ADDR}"

    # 🔥 等待预热完成
    if [ -n "${PREHEAT_PID}" ]; then
        echo "⏳ 等待模型预热完成..."
        wait ${PREHEAT_PID} 2>/dev/null || true
    fi

    echo "🔍 检查 Head 节点 (${MASTER_ADDR}:${RAY_PORT}) 是否可达..."
    PORT_OPEN=false
    for i in {1..120}; do
        if timeout 2 bash -c "echo > /dev/tcp/${MASTER_ADDR}/${RAY_PORT}" 2>/dev/null; then
            echo "✅ 成功连接到 Head 端口！"
            PORT_OPEN=true
            break
        fi
        echo "   [$i/120] 等待 Head 端口开放..."
        sleep 2
    done

    if [ "${PORT_OPEN}" = "false" ]; then
        echo "❌ 错误: 无法连接到 Head 节点端口，连接超时！"
        exit 1
    fi

    # 🔥 增加错峰等待时间，避免同时加载模型
    SLEEP_TIME=$((NODE_RANK * 5))
    echo "错峰等待 ${SLEEP_TIME}s (避免同时加载大模型)..."
    sleep ${SLEEP_TIME}

    MAX_RETRIES=10
    for ((i=1; i<=MAX_RETRIES; i++)); do
        echo "执行 ray start [${i}/${MAX_RETRIES}]..."
        if ray start \
            --address="${MASTER_ADDR}:${RAY_PORT}" \
            --node-ip-address=${MY_IP} \
            --num-gpus=${GPUS_PER_NODE} \
            --resources="${NODE_RESOURCE}" \
            --disable-usage-stats \
            --block; then
            break
        else
            echo "⚠️ ray start 失败，5秒后重试..."
            ray stop --force 2>/dev/null || true
            sleep 5
        fi
    done
fi
