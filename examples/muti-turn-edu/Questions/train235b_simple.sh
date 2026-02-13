#!/bin/bash

set -e

# ============================================================================
# Configuration
# ============================================================================
PROJECT_DIR="/inspire/qb-ilm/project/ai4education/public/wwb/elemes_agent_lightning"
WORKSPACE_DIR="${PROJECT_DIR}/examples/Contextualized_Questions"
LOG_DIR="${WORKSPACE_DIR}/logs/question235b"
WANDB_LOG_DIR="${WORKSPACE_DIR}/wandb_logs/question235b"

# Model path for preheating
MODEL_PATH="/inspire/hdd/project/ai4education/public/Models/Qwen/Qwen3-235B-A22B-Instruct-2507"

# Set from environment or use defaults
TOTAL_NODES=${PET_NNODES:-1}
GPUS_PER_NODE=${PET_NPROC_PER_NODE:-8}
NODE_RANK=${PET_NODE_RANK:-0}
MASTER_PORT=${MASTER_PORT:-23456}
RAY_PORT=${RAY_PORT:-${MASTER_PORT}}
RAY_DASHBOARD_PORT=${RAY_DASHBOARD_PORT:-8265}

cd "${PROJECT_DIR}"
source .venv/bin/activate
cd "${WORKSPACE_DIR}"
mkdir -p "${LOG_DIR}" "${WANDB_LOG_DIR}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# ============================================================================
# Network Setup
# ============================================================================
echo "=== Network Configuration ==="

# Try to find RDMA network interface
RDMA_NETDEV="${RDMA_NETDEV:-}"
if [ -z "${RDMA_NETDEV}" ]; then
    for n in /sys/class/net/brainpf*; do
        [ -e "${n}" ] || continue
        iface="$(basename "${n}")"
        ip=$(ip -4 -o addr show "${iface}" 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -1)
        if [ -n "${ip}" ]; then
            RDMA_NETDEV="${iface}"
            break
        fi
    done
fi

if [ -z "${RDMA_NETDEV}" ]; then
    echo "❌ Error: No RDMA network interface found. Set RDMA_NETDEV manually."
    exit 1
fi

MY_IP=$(ip -4 -o addr show "${RDMA_NETDEV}" 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -1)
if [ -z "${MY_IP}" ]; then
    echo "❌ Error: RDMA interface ${RDMA_NETDEV} has no IPv4 address"
    exit 1
fi

echo "RDMA Interface: ${RDMA_NETDEV} (${MY_IP})"
echo ""

# Set MASTER_ADDR if not provided
if [ -z "${MASTER_ADDR}" ]; then
    if [ "${NODE_RANK}" = "0" ]; then
        MASTER_ADDR="${MY_IP}"
        echo "✓ MASTER_ADDR (Head): ${MASTER_ADDR}"
    else
        echo "❌ Error: Worker node missing MASTER_ADDR"
        exit 1
    fi
else
    echo "✓ MASTER_ADDR (provided): ${MASTER_ADDR}"
fi

export RAY_MASTER_ADDR="${MASTER_ADDR}"

# ============================================================================
# Environment Variables
# ============================================================================
echo "=== Setting Environment ==="

# CUDA settings
export TORCH_CUDA_ARCH_LIST="9.0"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_DEVICE_MAX_CONNECTIONS=1

# NCCL settings - let PyTorch handle most things automatically
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME=${RDMA_NETDEV}
export GLOO_SOCKET_IFNAME=${RDMA_NETDEV}

# Ray settings
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
export RAY_gcs_rpc_server_connect_timeout_s=60
export RAY_raylet_client_connect_timeout_ms=60000
export RAY_JOB_SUBMISSION_CLIENT_TIMEOUT_S=60

# vLLM settings
export VLLM_USE_V1=1
export VLLM_DISABLE_SYMM_MEM=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENGINE_ITERATION_TIMEOUT_S=3600
export VLLM_ATTENTION_BACKEND=FLASH_ATTN

# Project-specific
export AGENTLIGHTNING_TRIPLET_SAVE_PATH="${WORKSPACE_DIR}/triplets"
export AGENTLIGHTNING_REWARD_BLEND_WEIGHT=0.5
export WANDB_MODE=offline
export WANDB_DIR="${WANDB_LOG_DIR}"

echo "Environment configured"
echo ""

# ============================================================================
# Helper Functions
# ============================================================================
wait_for_ray_head() {
    local address="$1"
    local timeout="$2"
    local start_time=$(date +%s)

    echo -n "Waiting for Ray head at ${address}..."
    while ! ray health-check --address "${address}" 2>/dev/null; do
        if [ "$(( $(date +%s) - start_time ))" -ge "${timeout}" ]; then
            echo " ❌ TIMEOUT (${timeout}s)!"
            ray stop --force 2>/dev/null || true
            exit 1
        fi
        echo -n "."
        sleep 5
    done
    echo " ✓"
}

wait_for_workers() {
    local expected="$1"
    local timeout="$2"
    local start_time=$(date +%s)

    echo -n "Waiting for ${expected} workers..."
    while true; do
        if [ "$(( $(date +%s) - start_time ))" -ge "${timeout}" ]; then
            echo " ❌ TIMEOUT (${timeout}s)!"
            exit 1
        fi
        ready=$(ray list nodes --format=json 2>/dev/null | python3 -c "import sys,json; print(len(json.load(sys.stdin)))" 2>/dev/null || echo "0")
        if [ "${ready}" -ge "${expected}" ]; then
            echo " ✓ (${ready}/${expected} nodes ready)"
            break
        fi
        echo -n "."
        sleep 5
    done
}

# ============================================================================
# Pre-heat Model Cache (optional but recommended)
# ============================================================================
if [ -d "${MODEL_PATH}" ]; then
    echo "🔥 Pre-heating model cache..."
    find "${MODEL_PATH}" -name "*.safetensors" -exec cat {} > /dev/null \; 2>/dev/null &
    PREHEAT_PID=$!
fi

# ============================================================================
# Start Ray and Training
# ============================================================================
echo "=== Starting Ray Cluster ==="

LOG_FILE="${LOG_DIR}/training_${TIMESTAMP}_rank${NODE_RANK}.log"
echo "Logging to: ${LOG_FILE}"

# Clean up any existing Ray processes
ray stop --force 2>/dev/null || true
pkill -9 -f "ray::" 2>/dev/null || true
rm -rf /tmp/ray/* 2>/dev/null || true
sleep 3

# Common Ray start options
RAY_OPTS=(
    --num-gpus "${GPUS_PER_NODE}"
    --object-store-memory 100000000000
    --memory 100000000000
    --disable-usage-stats
)

# Single node mode
if [ "${TOTAL_NODES}" -eq 1 ]; then
    echo "🚀 Single-node mode"

    # Wait for preheat if running
    if [ -n "${PREHEAT_PID:-}" ]; then
        echo "⏳ Waiting for model preheat..."
        wait ${PREHEAT_PID} 2>/dev/null || true
    fi

    echo "Starting Ray head..."
    ray start --head "${RAY_OPTS[@]}" >/dev/null 2>&1 &

    # Wait for Ray to be ready
    sleep 10
    for i in {1..30}; do
        if ray status >/dev/null 2>&1; then
            echo "✅ Ray is ready!"
            break
        fi
        if [ $i -eq 30 ]; then
            echo "❌ Ray failed to start"
            exit 1
        fi
        sleep 2
    done

    echo "🎯 Starting training..."
    python train_question_generation_agent_235b.py 2>&1 | tee "${LOG_FILE}"

    echo "✅ Training complete"
    ray stop --force

# Multi-node mode
else
    echo "🚀 Multi-node mode (${TOTAL_NODES} nodes)"

    # Head node
    if [ "${NODE_RANK}" = "0" ]; then
        echo "=== HEAD NODE ==="

        # Wait for preheat
        if [ -n "${PREHEAT_PID:-}" ]; then
            echo "⏳ Waiting for model preheat..."
            wait ${PREHEAT_PID} 2>/dev/null || true
        fi

        echo "Starting Ray head on port ${RAY_PORT}..."
        ray start \
            --head \
            --port="${RAY_PORT}" \
            --dashboard-port="${RAY_DASHBOARD_PORT}" \
            "${RAY_OPTS[@]}" \
            --system-config='{"gcs_server_request_timeout_seconds": 60, "gcs_rpc_server_reconnect_timeout_s": 60}' >/dev/null 2>&1 &

        wait_for_ray_head "127.0.0.1:${RAY_PORT}" 300
        echo "✅ Head node ready"

        echo "Waiting for all workers (${TOTAL_NODES} total)..."
        wait_for_workers "${TOTAL_NODES}" 900

        echo "⏳ Stabilization period (30s)..."
        sleep 30

        echo "🎯 Starting training..."
        python -c "import os; os.environ['TORCH_DISTRIBUTED_TIMEOUT'] = '7200'" 2>/dev/null

        python train_question_generation_agent_235b.py 2>&1 | tee "${LOG_FILE}"

        echo "✅ Training complete, shutting down..."
        ray stop --force

    # Worker node
    else
        echo "=== WORKER NODE ${NODE_RANK} ==="
        echo "Connecting to head: ${MASTER_ADDR}:${RAY_PORT}"

        # Wait for preheat
        if [ -n "${PREHEAT_PID:-}" ]; then
            echo "⏳ Waiting for model preheat..."
            wait ${PREHEAT_PID} 2>/dev/null || true
        fi

        # Wait for head to be healthy
        wait_for_ray_head "${MASTER_ADDR}:${RAY_PORT}" 900

        echo "Joining cluster..."
        ray start --address="${MASTER_ADDR}:${RAY_PORT}" "${RAY_OPTS[@]}" || {
            echo "⚠️  First join attempt failed, retrying..."
            ray stop --force 2>/dev/null || true
            sleep 5
            ray start --address="${MASTER_ADDR}:${RAY_PORT}" "${RAY_OPTS[@]}"
        }

        echo "✅ Worker joined! Monitoring head node..."
        while ray health-check --address "${MASTER_ADDR}:${RAY_PORT}" 2>/dev/null; do
            sleep 15
        done

        echo "⚠️  Head node offline, worker exiting..."
        ray stop --force
    fi
fi

echo ""
echo "🎉 All done! Log saved to: ${LOG_FILE}"