#!/bin/bash

set -e

# ============================================================================
# 路径配置
# ============================================================================
PROJECT_DIR="/inspire/qb-ilm/project/ai4education/public/wwb/elemes_agent_lightning"
WORKSPACE_DIR="${PROJECT_DIR}/examples/Contextualized_Questions"
LOG_DIR="${WORKSPACE_DIR}/logs/question235b"
WANDB_LOG_DIR="${WORKSPACE_DIR}/wandb_logs/question235b"

cd ${PROJECT_DIR}
source .venv/bin/activate
cd ${WORKSPACE_DIR}
mkdir -p ${LOG_DIR} ${WANDB_LOG_DIR}
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# ============================================================================
# 环境变量配置 (仅设置训练脚本相关的本地变量，NCCL/分布式变量已从外部传入)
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
export VLLM_ATTENTION_BACKEND=FLASH_ATTN

# Ray 连接超时设置 (60s)
export RAY_gcs_rpc_server_connect_timeout_s=60
export RAY_raylet_client_connect_timeout_ms=60000
export RAY_JOB_SUBMISSION_CLIENT_TIMEOUT_S=60

# ============================================================================
# 网络辅助函数
# ============================================================================

get_ipv4_for_iface() {
    local iface="$1"
    ip -4 -o addr show "${iface}" 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -1
}

get_prefix24() {
    local ip="$1"
    echo "${ip}" | awk -F. '{print $1"."$2"."$3"."}'
}

find_ib_dev_for_netdev() {
    local netdev="$1"
    local dev=""
    if command -v ibdev2netdev >/dev/null 2>&1; then
        dev=$(ibdev2netdev 2>/dev/null | awk -v n="${netdev}" '$0 ~ " netdev "n {print $1; exit}')
    fi
    if [ -z "${dev}" ]; then
        for path in /sys/class/infiniband/*; do
            [ -d "${path}/device/net/${netdev}" ] || continue
            dev=$(basename "${path}")
            break
        done
    fi
    if [ -z "${dev}" ]; then
        dev=$(python - <<'PY' "${netdev}"
import ipaddress
import os
import sys

netdev = sys.argv[1]
mac_path = f"/sys/class/net/{netdev}/address"
try:
    mac = open(mac_path).read().strip().lower()
except Exception:
    sys.exit(1)

parts = mac.split(":")
if len(parts) != 6:
    sys.exit(1)

mac_bytes = [int(p, 16) for p in parts]
mac_bytes[0] ^= 0x02
eui64 = mac_bytes[:3] + [0xFF, 0xFE] + mac_bytes[3:]
ll = ipaddress.IPv6Address(int(ipaddress.IPv6Address("fe80::")) + int.from_bytes(bytes(eui64), "big"))
ll_str = ll.compressed

for dev in os.listdir("/sys/class/infiniband"):
    gid_dir = f"/sys/class/infiniband/{dev}/ports/1/gids"
    if not os.path.isdir(gid_dir):
        continue
    for name in os.listdir(gid_dir):
        try:
            gid = open(os.path.join(gid_dir, name)).read().strip().lower()
        except Exception:
            continue
        if gid == ll_str:
            print(dev)
            sys.exit(0)
sys.exit(1)
PY
)
    fi
    echo "${dev}"
}

find_gid_index_for_ip() {
    local dev="$1"
    local ip="$2"
    [ -n "${dev}" ] || return 1
    [ -n "${ip}" ] || return 1

    # 🔥🔥🔥 修复：纯 bash 正确处理 IPv4-mapped IPv6 格式 🔥🔥🔥
    local gid_dir="/sys/class/infiniband/${dev}/ports/1/gids"
    [ -d "${gid_dir}" ] || return 1

    # 验证 IPv4 格式
    if ! [[ "${ip}" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
        echo "⚠️ 警告: IP 地址 ${ip} 非 IPv4 格式" >&2
        return 1
    fi

    # 构建 IPv4-mapped IPv6 格式目标值
    local ipv4_mapped="::ffff:${ip}"

    local gid_raw gid_str gid_clean idx

    # 方法1: 优先匹配精确的 IPv4-mapped IPv6 格式 (::ffff:xxx)
    for idx in $(ls -v "${gid_dir}"); do
        gid_path="${gid_dir}/${idx}"
        [ -f "${gid_path}" ] || continue

        gid_raw=$(cat "${gid_path}" 2>/dev/null || true)
        [ -n "${gid_raw}" ] || continue

        gid_str=$(echo "${gid_raw}" | tr 'A-Z' 'a-z' | tr -d '\r\n')
        gid_clean=$(echo "${gid_str}" | cut -d'%' -f1)

        # 直接匹配完整的 IPv4-mapped IPv6
        if [ "${gid_clean}" = "${ipv4_mapped}" ]; then
            echo "${idx}"
            return 0
        fi
    done

    # 方法2: 匹配 Link-Local GID (fe80::...)
    # 这是本地通信的默认 GID，且不需要匹配 IP
    for idx in $(ls -v "${gid_dir}"); do
        gid_path="${gid_dir}/${idx}"
        [ -f "${gid_path}" ] || continue

        gid_raw=$(cat "${gid_path}" 2>/dev/null || true)
        [ -n "${gid_raw}" ] || continue

        gid_str=$(echo "${gid_raw}" | tr 'A-Z' 'a-z' | tr -d '\r\n')
        gid_clean=$(echo "${gid_str}" | cut -d'%' -f1)

        if [ -n "${gid_clean}" ] && [ "${gid_clean#fe80}" != "${gid_clean}" ]; then
            echo "${idx}"
            return 0
        fi
    done

    # 方法3: 匹配不包含 fe80 的全局唯一 GID
    for idx in $(ls -v "${gid_dir}"); do
        gid_path="${gid_dir}/${idx}"
        [ -f "${gid_path}" ] || continue

        gid_raw=$(cat "${gid_path}" 2>/dev/null || true)
        [ -n "${gid_raw}" ] || continue

        gid_str=$(echo "${gid_raw}" | tr 'A-Z' 'a-z' | tr -d '\r\n')
        gid_clean=$(echo "${gid_str}" | cut -d'%' -f1)

        if [ -n "${gid_clean}" ] && [ "${gid_clean#fe80}" = "${gid_clean}" ]; then
            # 确保它不是 localhost
            if [ "${gid_clean#::1}" = "${gid_clean}" ] && [ "${gid_clean#127.}" = "${gid_clean}" ]; then
                echo "${idx}"
                return 0
            fi
        fi
    done

    # 方法4: 返回第一个可用的 GID 作为最后手段
    for idx in $(ls -v "${gid_dir}"); do
        gid_path="${gid_dir}/${idx}"
        if [ -f "${gid_path}" ]; then
            echo "${idx}"
            return 0
        fi
    done

    echo "❌ 错误: 未找到与 GID 匹配的 IP ${ip}" >&2
    return 1
}

find_gid_index_for_prefixes() {
    local dev="$1"
    shift
    [ -n "${dev}" ] || return 1
    local gid
    local prefix
    for gid_path in "/sys/class/infiniband/${dev}/ports/1/gids/"*; do
        [ -f "${gid_path}" ] || continue
        gid=$(cat "${gid_path}" 2>/dev/null | tr 'A-Z' 'a-z')
        for prefix in "$@"; do
            [ -n "${prefix}" ] || continue
            if echo "${gid}" | grep -q "${prefix}"; then
                basename "${gid_path}"
                return 0
            fi
        done
    done
    return 1
}

resolve_ipv4() {
    local host="$1"
    if [[ "${host}" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
        echo "${host}"
        return 0
    fi
    local ip
    ip=$(getent ahostsv4 "${host}" 2>/dev/null | awk 'NR==1{print $1}')
    if [ -z "${ip}" ]; then
        ip=$(getent hosts "${host}" 2>/dev/null | awk 'NR==1{print $1}')
    fi
    if [ -z "${ip}" ]; then
        ip=$(python - <<'PY' "${host}" 2>/dev/null
import socket,sys
try:
    print(socket.gethostbyname(sys.argv[1]))
except Exception:
    pass
PY
)
    fi
    if [ -n "${ip}" ]; then
        echo "${ip}"
        return 0
    fi
    return 1
}

# ============================================================================
# RDMA 网卡选择 (自动)
# ============================================================================
echo "=== RDMA 网卡检测 ==="

RDMA_NETDEV="${RDMA_NETDEV:-}"
if [ -z "${RDMA_NETDEV}" ]; then
    for n in /sys/class/net/brainpf*; do
        [ -e "${n}" ] || continue
        iface="$(basename "${n}")"
        ip=$(get_ipv4_for_iface "${iface}")
        if [ -n "${ip}" ]; then
            RDMA_NETDEV="${iface}"
            break
        fi
    done
fi

if [ -z "${RDMA_NETDEV}" ]; then
    echo "❌ 错误: 未找到带 IPv4 的 RDMA 网卡，请手动设置 RDMA_NETDEV=brainpfX"
    exit 1
fi

RDMA_IP=$(get_ipv4_for_iface "${RDMA_NETDEV}")
if [ -z "${RDMA_IP}" ]; then
    echo "❌ 错误: RDMA 网卡 ${RDMA_NETDEV} 没有 IPv4 地址"
    exit 1
fi

SOCKET_IF="${RDMA_NETDEV}"
MY_IP="${RDMA_IP}"

echo "RDMA 网卡: ${RDMA_NETDEV} (${RDMA_IP})"
echo ""

# ============================================================================
# 集群配置 (从环境变量读取)
# ============================================================================
TOTAL_NODES=${PET_NNODES:-1}
GPUS_PER_NODE=${PET_NPROC_PER_NODE:-8}
NODE_RANK=${PET_NODE_RANK:-0}
MASTER_PORT=${MASTER_PORT:-23456}
RAY_PORT=${RAY_PORT:-${MASTER_PORT}}
RAY_DASHBOARD_PORT=${RAY_DASHBOARD_PORT:-8265}

# MASTER_ADDR 已从外部传入，验证设置
if [ -z "${MASTER_ADDR}" ]; then
    if [ "${NODE_RANK}" = "0" ]; then
        # Head 节点使用本地 IP
        MASTER_ADDR="${MY_IP}"
        echo "✓ MASTER_ADDR (Head): ${MASTER_ADDR}"
    else
        echo "❌ 错误: Worker 节点缺少 MASTER_ADDR"
        exit 1
    fi
else
    echo "✓ MASTER_ADDR (传入): ${MASTER_ADDR}"
fi

export RAY_MASTER_ADDR="${MASTER_ADDR}"

# ============================================================================
# 配置 NCCL (简化版，让 PyTorch 自动处理)
# ============================================================================
# 只设置基础环境变量，让 PyTorch/mbridge 自动处理 RDMA 和 GID
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME=${RDMA_NETDEV}
export GLOO_SOCKET_IFNAME=${RDMA_NETDEV}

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
# 辅助函数
# ============================================================================
wait_for_ray_head() {
    local address="$1"
    local timeout="$2"
    local start_time=$(date +%s)

    while ! ray health-check --address "${address}" 2>/dev/null; do
        if [ "$(( $(date +%s) - start_time ))" -ge "${timeout}" ]; then
            echo "❌ 错误: Ray Head 启动超时 (${timeout}s)!" >&2
            ray stop --force 2>/dev/null || true
            exit 1
        fi
        echo "⏳ Ray Head 尚未就绪，5秒后重试..."
        sleep 5
    done
}

wait_for_workers() {
    local expected_nodes="$1"
    local timeout="$2"
    local start_time=$(date +%s)

    while true; do
        if [ "$(( $(date +%s) - start_time ))" -ge "${timeout}" ]; then
            echo "❌ 错误: Workers 加入超时 (${timeout}s)!" >&2
            exit 1
        fi
        ready_nodes=$(ray list nodes --format=json 2>/dev/null | python3 -c "import sys,json; print(len(json.load(sys.stdin)))" 2>/dev/null || echo "0")
        if [ "${ready_nodes}" -ge "${expected_nodes}" ]; then
            break
        fi
        echo "⏳ 等待 Workers 加入... (${ready_nodes} / ${expected_nodes} 节点就绪)"
        sleep 5
    done
    echo "✅ 集群全员就绪！(Nodes: ${ready_nodes})"
}

# ============================================================================
# 启动 Ray
# ============================================================================
echo "=== 启动 Ray 进程 ==="
ray stop --force 2>/dev/null || true
pkill -9 -f "ray::" 2>/dev/null || true
rm -rf /tmp/ray/* 2>/dev/null || true
sleep 3

LOG_FILE="${LOG_DIR}/training_${TIMESTAMP}_rank${NODE_RANK}.log"

# Ray 启动通用参数
ray_start_common_opts=(
    --num-gpus "${GPUS_PER_NODE}"
    --object-store-memory 100000000000
    --memory 100000000000
    --disable-usage-stats
)
if [ "${TOTAL_NODES}" -gt 1 ]; then
    # ----------------------------------------------------------------------------
    # HEAD 节点 (多节点模式)
    # ----------------------------------------------------------------------------
    if [ "${NODE_RANK}" = "0" ]; then
        echo "🚀 [HEAD] 正在启动 Ray Head 节点..."

        # 等待预热完成
        if [ -n "${PREHEAT_PID}" ]; then
            echo "⏳ 等待模型预热完成..."
            wait ${PREHEAT_PID} 2>/dev/null || true
        fi

        echo "⏳ 启动 Head node: 监听端口 ${RAY_PORT}..."
        ray start \
            --head \
            --port="${RAY_PORT}" \
            --dashboard-port="${RAY_DASHBOARD_PORT}" \
            "${ray_start_common_opts[@]}" \
            --system-config='{"gcs_server_request_timeout_seconds": 60, "gcs_rpc_server_reconnect_timeout_s": 60}' &

        # 等待 Head 节点健康
        wait_for_ray_head "${RAY_MASTER_ADDR}:${RAY_PORT}" 600
        echo "✅ Head 节点已就绪！"

        # 等待 Workers 加入
        echo "⏳ 等待所有 ${TOTAL_NODES} 个节点加入集群..."
        wait_for_workers "${TOTAL_NODES}" 600

        # 额外等待确保稳定
        echo "⏳ 额外等待 30 秒确保集群稳定..."
        sleep 30

        echo "🎯 开始训练..."

        # Python 超时设置
        python -c "
import os
import ray

os.environ['TORCH_DISTRIBUTED_TIMEOUT'] = '7200'
ray.init(address='auto', logging_level=50)
" 2>/dev/null || true

        # 主训练
        python train_question_generation_agent_235b.py 2>&1 | tee "${LOG_FILE}"

        echo "✅ 训练完成，清理资源..."
        ray stop --force
    else
        # ----------------------------------------------------------------------------
        # WORKER 节点 (多节点模式)
        # ----------------------------------------------------------------------------
        echo "🔗 [WORKER ${NODE_RANK}] 准备加入 Head: ${MASTER_ADDR}:${RAY_PORT}"

        # 🔥 等待预热完成
        if [ -n "${PREHEAT_PID}" ]; then
            echo "⏳ 等待模型预热完成..."
            wait ${PREHEAT_PID} 2>/dev/null || true
        fi

        # 等待 Head Ray 进程健康
        echo "🔍 等待 Head Ray (${MASTER_ADDR}:${RAY_PORT}) 健康状态..."
        wait_for_ray_head "${MASTER_ADDR}:${RAY_PORT}" 600
        echo "✅ Head 节点已就绪，Worker 开始启动..."

        # 启动 Worker (参考 235.sh:148)
        ray start --address="${MASTER_ADDR}:${RAY_PORT}" "${ray_start_common_opts[@]}" || {
            echo "⚠️ ray start 失败，重试..."
            ray stop --force 2>/dev/null || true
            sleep 5
            ray start --address="${MASTER_ADDR}:${RAY_PORT}" "${ray_start_common_opts[@]}"
        }

        # Worker 监控 Head 是否在线 (参考 235.sh:312-315)
        echo "✅ Worker 已加入集群！监控 Head 节点状态..."
        head_node_address="${MASTER_ADDR}:${RAY_PORT}"
        while ray health-check --address "${head_node_address}" 2>/dev/null; do
            sleep 15
        done
        echo "⚠️ 检测到 Head 节点已下线，Worker 退出..."
        ray stop --force
    fi
else
    # ----------------------------------------------------------------------------
    # 单节点模式 (NNODES=1, NODE_RANK=0)
    # ----------------------------------------------------------------------------
    echo "🚀 单节点模式：启动 Ray..."
    ray start --head "${ray_start_common_opts[@]}" &

    # 等待本地 Ray 启动
    for i in {1..60}; do
        if ray status >/dev/null 2>&1; then
            echo "✅ Ray 服务已就绪！"
            break
        fi
        sleep 2
    done

    echo "🎯 开始训练..."
    python train_question_generation_agent_235b.py 2>&1 | tee ${LOG_FILE}
    echo "✅ 训练完成，清理资源..."
    ray stop --force
fi
