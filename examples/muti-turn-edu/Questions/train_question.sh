#!/bin/bash
set -e

# ============================================================================
# 情景化出题 Agent 训练脚本
# ============================================================================
SESSION_NAME="question_generation_train"
LOG_DIR="logs/question_generation2"
WANDB_LOG_DIR="wandb_logs/question_generation2"
CHECKPOINT_DIR="checkpoints/question_generation2"
SCRIPT_NAME="train_question_generation_agent.py"

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# ============================================================================
# 帮助信息
# ============================================================================
show_help() {
    echo -e "${BLUE}=============================================="
    echo "情景化出题 Agent 训练脚本"
    echo -e "==============================================${NC}"
    echo ""
    echo "Usage: $0 [COMMAND] [OPTIONS]"
    echo ""
    echo -e "${GREEN}Commands:${NC}"
    echo "  start [OPTIONS]   启动训练"
    echo "  dev               开发模式（快速测试）"
    echo "  evaluate          评估模式"
    echo "  attach            连接到训练会话"
    echo "  stop              停止训练"
    echo "  status            查看训练状态"
    echo "  logs              查看实时日志"
    echo "  tail [N]          查看最后N行日志（默认100）"
    echo "  clean             清理临时文件和缓存"
    echo "  create-data       创建示例数据文件"
    echo "  help              显示此帮助信息"
    echo ""
    echo -e "${GREEN}Training Options:${NC}"
    echo "  --epochs N        训练轮数（默认3）"
    echo "  --batch-size N    批大小（默认16）"
    echo "  --lr RATE         学习率（默认5e-7）"
    echo "  --train-file FILE 训练数据文件"
    echo "  --val-file FILE   验证数据文件"
    echo "  --small           使用小规模配置（4卡）"
    echo "  --resume PATH     从检查点恢复训练"
    echo ""
    echo -e "${GREEN}Examples:${NC}"
    echo "  $0 start                          # 默认配置训练"
    echo "  $0 start --epochs 5 --small       # 小规模配置，5轮"
    echo "  $0 start --resume checkpoint/     # 恢复训练"
    echo "  $0 dev                            # 开发模式测试"
    echo "  $0 evaluate --checkpoint path/    # 评估模型"
    echo "  $0 logs                           # 查看实时日志"
    echo ""
}

# ============================================================================
# 工具函数
# ============================================================================
log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 清理函数
cleanup() {
    log_info "Cleaning up processes..."
    pkill -f "python.*${SCRIPT_NAME}" 2>/dev/null || true
    ray stop --force 2>/dev/null || true
    sleep 2
    rm -rf /tmp/verl_vllm_zmq_* 2>/dev/null || true
    rm -rf /tmp/ray/* 2>/dev/null || true
    log_info "Cleanup completed"
}

# 检查依赖
check_dependencies() {
    local missing=0

    if ! command -v tmux &> /dev/null; then
        log_error "tmux is not installed"
        missing=1
    fi

    if ! command -v python &> /dev/null; then
        log_error "python is not installed"
        missing=1
    fi

    if ! command -v nvidia-smi &> /dev/null; then
        log_warn "nvidia-smi not found, GPU monitoring unavailable"
    fi

    if [ ! -f "$SCRIPT_NAME" ]; then
        log_error "Training script not found: $SCRIPT_NAME"
        missing=1
    fi

    if [ $missing -eq 1 ]; then
        exit 1
    fi
}

# 检查数据文件
check_data_files() {
    local train_file="${1:-question_train.json}"
    local val_file="${2:-question_val.json}"

    if [ ! -f "$train_file" ]; then
        log_warn "Training data file not found: $train_file"
        log_info "Use '$0 create-data' to create sample data files"
        return 1
    fi

    if [ ! -f "$val_file" ]; then
        log_warn "Validation data file not found: $val_file"
        log_info "Use '$0 create-data' to create sample data files"
        return 1
    fi

    return 0
}

# ============================================================================
# 主要功能
# ============================================================================

# 启动训练
start_training() {
    check_dependencies

    # 检查是否已有会话
    if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
        log_error "Training session already exists!"
        echo "Use '$0 attach' to connect or '$0 stop' to stop first."
        exit 1
    fi

    # 创建目录
    mkdir -p "$LOG_DIR" "$WANDB_LOG_DIR" "$CHECKPOINT_DIR"

    TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    LOG_FILE="${LOG_DIR}/training_${TIMESTAMP}.log"
    TRAIN_ARGS="$@"

    echo -e "${BLUE}=============================================="
    echo "Starting Question Generation Agent Training"
    echo -e "==============================================${NC}"
    echo "Timestamp:  $TIMESTAMP"
    echo "Log file:   $LOG_FILE"
    echo "Arguments:  $TRAIN_ARGS"
    echo ""

    # 清理旧进程
    cleanup

    # 创建启动脚本
    cat > /tmp/question_train_start.sh << SCRIPT
#!/bin/bash
cd $(pwd)

# 激活 conda 环境
source ~/.bashrc 2>/dev/null || true
conda activate agentlightning 2>/dev/null || true

# 环境变量设置
export WANDB_MODE=offline
export WANDB_DIR=$(pwd)/${WANDB_LOG_DIR}
export WANDB_PROJECT="AgentLightning-QuestionGeneration"

# ==============================================
# PyTorch 分布式配置（解决 backend 冲突）
# ==============================================
export TORCH_DISTRIBUTED_BACKEND=nccl
unset TORCH_DISTRIBUTED_CUSTOM_BACKEND

# ==============================================
# vLLM 配置
export VLLM_DISABLE_SYMM_MEM=1
export VLLM_USE_V1=1

# ==============================================
# NCCL 配置（多卡训练）
# ==============================================
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_SHM_DISABLE=1
export NCCL_NVLS_ENABLE=0
export NCCL_NET_GDR_LEVEL=0
export NCCL_DEBUG=WARN

# ==============================================
# CUDA 配置
# ==============================================
export CUDA_DEVICE_MAX_CONNECTIONS=1
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7


# ==============================================
# 其他配置
# ==============================================
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export RAY_DEDUP_LOGS=0

echo "=============================================="
echo "Question Generation Agent Training"
echo "Started at: \$(date)"
echo "Working directory: \$(pwd)"
echo "Python: \$(which python)"
echo "Arguments: ${TRAIN_ARGS}"
echo "=============================================="
echo ""

# 显示 GPU 信息
echo "=== GPU Information ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv 2>/dev/null || echo "GPU info unavailable"
echo ""

# 运行训练
python ${SCRIPT_NAME} ${TRAIN_ARGS} 2>&1 | tee -a ${LOG_FILE}

EXIT_CODE=\$?
echo ""
echo "=============================================="
echo "Training finished at: \$(date)"
echo "Exit code: \$EXIT_CODE"
echo "=============================================="
echo ""
echo "Press Enter to close this session..."
read
SCRIPT

    chmod +x /tmp/question_train_start.sh

    # 启动 tmux 会话
    tmux new-session -d -s "$SESSION_NAME" "/tmp/question_train_start.sh"

    sleep 3

    # 验证启动
    if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
        echo ""
        log_info "Training started successfully!"
        echo ""
        echo -e "${GREEN}Available commands:${NC}"
        echo "  $0 attach   - 连接到训练会话（Ctrl+B D 退出）"
        echo "  $0 logs     - 查看实时日志"
        echo "  $0 status   - 查看训练状态"
        echo "  $0 stop     - 停止训练"
        echo ""
    else
        log_error "Failed to start training session!"
        echo "Check log file: $LOG_FILE"
        if [ -f "$LOG_FILE" ]; then
            echo ""
            echo "=== Last 20 lines of log ==="
            tail -20 "$LOG_FILE"
        fi
        exit 1
    fi
}

# 开发模式
start_dev() {
    check_dependencies

    mkdir -p "$LOG_DIR"

    TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    LOG_FILE="${LOG_DIR}/dev_${TIMESTAMP}.log"

    echo -e "${BLUE}=============================================="
    echo "Development Mode - Quick Test"
    echo -e "==============================================${NC}"

    # 检查数据文件，如果不存在则创建
    if ! check_data_files; then
        log_info "Creating sample data files..."
        python "$SCRIPT_NAME" --create-sample-data
    fi

    # 设置环境变量
    export PYTHONUNBUFFERED=1
    export TOKENIZERS_PARALLELISM=false

    # 运行开发模式
    python "$SCRIPT_NAME" --dev "$@" 2>&1 | tee "$LOG_FILE"
}

# 评估模式
start_evaluate() {
    check_dependencies

    mkdir -p "$LOG_DIR"

    TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    LOG_FILE="${LOG_DIR}/eval_${TIMESTAMP}.log"

    echo -e "${BLUE}=============================================="
    echo "Evaluation Mode"
    echo -e "==============================================${NC}"

    # 设置环境变量
    export PYTHONUNBUFFERED=1
    export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

    # 运行评估
    python "$SCRIPT_NAME" --evaluate "$@" 2>&1 | tee "$LOG_FILE"
}

# 连接到会话
attach_session() {
    if ! tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
        log_error "No training session found!"
        echo "Use '$0 start' to start training first."
        exit 1
    fi

    log_info "Attaching to session '$SESSION_NAME'..."
    echo "Press Ctrl+B then D to detach without stopping training"
    echo ""

    tmux attach -t "$SESSION_NAME"
}

# 停止训练
stop_training() {
    log_info "Stopping training..."

    cleanup

    if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
        tmux kill-session -t "$SESSION_NAME"
        log_info "Training session stopped"
    else
        log_info "No active session found"
    fi
}

# 查看状态
check_status() {
    echo -e "${BLUE}=============================================="
    echo "Training Status"
    echo -e "==============================================${NC}"
    echo ""

    # Tmux 会话状态
    echo -e "${GREEN}=== Session Status ===${NC}"
    if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
        echo -e "  Tmux session: ${GREEN}✓ Running${NC}"
    else
        echo -e "  Tmux session: ${RED}✗ Not running${NC}"
    fi

    # 训练进程状态
    if pgrep -f "$SCRIPT_NAME" > /dev/null; then
        echo -e "  Training process: ${GREEN}✓ Running${NC}"
        echo ""
        echo "  Process details:"
        ps aux | grep "$SCRIPT_NAME" | grep -v grep | head -3
    else
        echo -e "  Training process: ${RED}✗ Not running${NC}"
    fi
    echo ""

    # GPU 状态
    echo -e "${GREEN}=== GPU Status ===${NC}"
    if command -v nvidia-smi &> /dev/null; then
        nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo "  Unable to query GPU"
    else
        echo "  nvidia-smi not available"
    fi
    echo ""

    # 最新日志
    echo -e "${GREEN}=== Latest Log ===${NC}"
    LATEST_LOG=$(ls -t "$LOG_DIR"/*.log 2>/dev/null | head -1)
    if [ -n "$LATEST_LOG" ]; then
        echo "  File: $LATEST_LOG"
        echo "  Size: $(du -h "$LATEST_LOG" | cut -f1)"
        echo "  Last modified: $(stat -c %y "$LATEST_LOG" 2>/dev/null || stat -f %Sm "$LATEST_LOG" 2>/dev/null)"
        echo ""
        echo "  Last 5 lines:"
        tail -5 "$LATEST_LOG" | sed 's/^/    /'
    else
        echo "  No log files found"
    fi
    echo ""

    # 检查点状态
    echo -e "${GREEN}=== Checkpoints ===${NC}"
    if [ -d "$CHECKPOINT_DIR" ]; then
        CKPT_COUNT=$(find "$CHECKPOINT_DIR" -type d -name "checkpoint*" 2>/dev/null | wc -l)
        echo "  Directory: $CHECKPOINT_DIR"
        echo "  Checkpoints: $CKPT_COUNT"
        LATEST_CKPT=$(ls -td "$CHECKPOINT_DIR"/checkpoint* 2>/dev/null | head -1)
        if [ -n "$LATEST_CKPT" ]; then
            echo "  Latest: $(basename "$LATEST_CKPT")"
        fi
    else
        echo "  No checkpoint directory"
    fi
    echo ""
}

# 查看日志
view_logs() {
    LATEST_LOG=$(ls -t "$LOG_DIR"/*.log 2>/dev/null | head -1)

    if [ -z "$LATEST_LOG" ]; then
        log_error "No log files found in $LOG_DIR"
        exit 1
    fi

    log_info "Viewing log: $LATEST_LOG"
    echo "Press Ctrl+C to stop"
    echo ""

    tail -f "$LATEST_LOG"
}

# 查看日志尾部
tail_logs() {
    local lines="${1:-100}"
    LATEST_LOG=$(ls -t "$LOG_DIR"/*.log 2>/dev/null | head -1)

    if [ -z "$LATEST_LOG" ]; then
        log_error "No log files found in $LOG_DIR"
        exit 1
    fi

    log_info "Last $lines lines of: $LATEST_LOG"
    echo ""

    tail -n "$lines" "$LATEST_LOG"
}

# 清理
clean_all() {
    log_info "Cleaning up..."

    # 停止进程
    cleanup

    # 询问是否删除日志
    echo ""
    read -p "Delete log files? (y/N): " delete_logs
    if [[ "$delete_logs" =~ ^[Yy]$ ]]; then
        rm -rf "$LOG_DIR"/*.log
        log_info "Log files deleted"
    fi

    # 询问是否删除 wandb 日志
    read -p "Delete wandb logs? (y/N): " delete_wandb
    if [[ "$delete_wandb" =~ ^[Yy]$ ]]; then
        rm -rf "$WANDB_LOG_DIR"/*
        log_info "Wandb logs deleted"
    fi

    # 清理 Python 缓存
    find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
    find . -type f -name "*.pyc" -delete 2>/dev/null || true

    log_info "Cleanup completed"
}

# 创建示例数据
create_sample_data() {
    log_info "Creating sample data files..."
    python "$SCRIPT_NAME" --create-sample-data
}

# ============================================================================
# 主逻辑
# ============================================================================
case "${1:-help}" in
    start)
        shift
        start_training "$@"
        ;;
    dev)
        shift
        start_dev "$@"
        ;;
    evaluate|eval)
        shift
        start_evaluate "$@"
        ;;
    attach)
        attach_session
        ;;
    stop)
        stop_training
        ;;
    status)
        check_status
        ;;
    logs|log)
        view_logs
        ;;
    tail)
        shift
        tail_logs "$@"
        ;;
    clean)
        clean_all
        ;;
    create-data)
        create_sample_data
        ;;
    help|--help|-h)
        show_help
        ;;
    *)
        log_error "Unknown command: $1"
        echo ""
        show_help
        exit 1
        ;;
esac
