#!/bin/bash

set -e

# ============================================================================
# 设置路径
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
# 集群配置与 MASTER_ADDR (参考成功脚本逻辑)
# ============================================================================
TOTAL_NODES=${PET_NNODES:-${TOTAL_NODES:-1}}
GPUS_PER_NODE=${PET_NPROC_PER_NODE:-${GPUS_PER_NODE:-8}}
NODE_RANK=${PET_NODE_RANK:-${NODE_RANK:-0}}
MASTER_PORT=${MASTER_PORT:-${PET_MASTER_PORT:-23456}}
RAY_PORT=${RAY_PORT:-${MASTER_PORT}}
RAY_DASHBOARD_PORT=${RAY_DASHBOARD_PORT:-8265}

# 只允许外部显式指定 RDMA_MASTER_ADDR，忽略任何已设置的 MASTER_ADDR
# 这是为了避免域名（如 job-xxx-worker-0）与 RDMA IP 冲突
MASTER_ADDR=${RDMA_MASTER_ADDR:-}

SESSION_ID=${SESSION_ID:-${SLURM_JOB_ID:-manual_session}}
COORD_DIR=${COORD_DIR:-${WORKSPACE_DIR}/.cluster_coord_rdma_${SESSION_ID}}
COORD_FILE="${COORD_DIR}/head_info"
LOCK_FILE="${COORD_DIR}/lock"
mkdir -p "${COORD_DIR}"

RESET_COORD=${RESET_COORD:-0}
if [ "${RESET_COORD}" = "1" ]; then
    rm -f "${COORD_FILE}"
    rm -rf "${LOCK_FILE}"
fi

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

echo "=== 节点角色判定 ==="
echo "当前 RANK: ${NODE_RANK}"
echo "任务 Session ID: ${SESSION_ID}"
echo "协调目录: ${COORD_DIR}"

if [ -z "${MASTER_ADDR}" ]; then
    if [ "${NODE_RANK}" = "0" ]; then
        MASTER_ADDR="${RDMA_IP}"
        echo "${SESSION_ID}:${MASTER_ADDR}" > "${COORD_FILE}"
    else
        echo "⏳ 等待 Head 写入 RDMA MASTER_ADDR..."
        for i in {1..300}; do
            if [ -f "${COORD_FILE}" ]; then
                FILE_CONTENT=$(cat "${COORD_FILE}")
                READ_SESSION_ID=$(echo "${FILE_CONTENT}" | cut -d':' -f1)
                READ_IP=$(echo "${FILE_CONTENT}" | cut -d':' -f2)
                if [ "${READ_SESSION_ID}" = "${SESSION_ID}" ] && [[ "${READ_IP}" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
                    MASTER_ADDR="${READ_IP}"
                    break
                fi
            fi
            sleep 2
        done
    fi
fi

if [ -z "${MASTER_ADDR}" ]; then
    echo "❌ 错误: 无法获取 RDMA MASTER_ADDR"
    exit 1
fi

export RAY_MASTER_ADDR="${MASTER_ADDR}"

MASTER_ADDR_IP=$(resolve_ipv4 "${MASTER_ADDR}" || true)
if [ -n "${MASTER_ADDR_IP}" ]; then
    echo "✓ MASTER_ADDR: ${MASTER_ADDR} (${MASTER_ADDR_IP})"
else
    echo "✓ MASTER_ADDR: ${MASTER_ADDR}"
fi

echo "✓ 本地 RDMA IP: ${RDMA_IP}"
echo ""

# ============================================================================
# 配置 NCCL (强制 RDMA)
# ============================================================================
export NCCL_SOCKET_IFNAME=${RDMA_NETDEV}
export GLOO_SOCKET_IFNAME=${RDMA_NETDEV}
export TP_SOCKET_IFNAME=${RDMA_NETDEV}

if ! ls /sys/class/infiniband/mlx5_* 1> /dev/null 2>&1; then
    echo "❌ 错误: 未检测到 IB 设备，无法使用 RDMA"
    exit 1
fi

echo "✓ 检测到 InfiniBand 设备，启用 RDMA"
export NCCL_IB_DISABLE=0

IB_DEV=$(find_ib_dev_for_netdev "${RDMA_NETDEV}")
if [ -z "${IB_DEV}" ] && [ -d "/sys/class/infiniband/mlx5_bond_0" ]; then
    IB_DEV="mlx5_bond_0"
fi
if [ -z "${IB_DEV}" ]; then
    echo "❌ 错误: 未找到与 ${RDMA_NETDEV} 对应的 IB 设备"
    echo "   可用 IB 设备: $(ls /sys/class/infiniband | tr '\n' ' ')"
    exit 1
fi
export NCCL_IB_HCA="${IB_DEV}"
echo "  NCCL_IB_HCA: ${NCCL_IB_HCA}"

PREFIX_MASTER=""
PREFIX_RDMA=""
if [ -n "${MASTER_ADDR_IP}" ]; then
    PREFIX_MASTER="$(echo "${MASTER_ADDR_IP}" | awk -F. '{print $1"."$2"."}')"
fi
if [ -n "${RDMA_IP}" ]; then
    PREFIX_RDMA="$(echo "${RDMA_IP}" | awk -F. '{print $1"."$2"."}')"
fi

GID_INDEX=$(find_gid_index_for_ip "${NCCL_IB_HCA}" "${RDMA_IP}" || true)
if [ -z "${GID_INDEX}" ] && [ -n "${MASTER_ADDR_IP}" ]; then
    GID_INDEX=$(find_gid_index_for_ip "${NCCL_IB_HCA}" "${MASTER_ADDR_IP}" || true)
fi
if [ -z "${GID_INDEX}" ]; then
    GID_INDEX=$(find_gid_index_for_prefixes "${NCCL_IB_HCA}" "${PREFIX_RDMA}" "${PREFIX_MASTER}" || true)
fi

if [ -z "${GID_INDEX}" ]; then
    echo "❌ 错误: 未找到与 ${RDMA_IP}/${MASTER_ADDR_IP} 匹配的 GID index，无法使用 RDMA"
    echo "   请检查 /sys/class/infiniband/${NCCL_IB_HCA}/ports/1/gids/ 中的地址"
    exit 1
fi

export NCCL_IB_GID_INDEX="${GID_INDEX}"
echo "  NCCL_IB_GID_INDEX: ${NCCL_IB_GID_INDEX}"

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
