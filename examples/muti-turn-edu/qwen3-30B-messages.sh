#!/bin/bash

# for rerun the task
pkill -9 sglang
sleep 3
ray stop --force
pkill -9 ray
pkill -9 python
sleep 3
pkill -9 ray
pkill -9 python

set -ex

# will prevent ray from buffering stdout/stderr
export PYTHONBUFFERED=16

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
source "/inspire/hdd/project/ai4education/public/edurl_slime_26/slime/scripts/models/qwen3-30B-A3B.sh"
MODEL_ARGS+=(--rotary-base 10000000)

CKPT_ARGS=(
   --hf-checkpoint /inspire/hdd/project/ai4education/public/Models/Qwen/Qwen3-30B-A3B-Instruct-2507
   --ref-load /inspire/hdd/project/ai4education/public/edurl_slime_26/slime/models/Qwen3-30B-A3B-Instruct-2507-Instruct_torch_dist
   # --load /root/Qwen2.5-3B_slime/
   --save /inspire/hdd/project/ai4education/public/edurl_slime_26/slime/examples/muti-turn-edu/ckpt-messages
   --save-interval 20
)

ROLLOUT_ARGS=(
   # Use conversation dataset in messages format
   --prompt-data /inspire/hdd/project/ai4education/public/edurl_slime_26/slime/examples/muti-turn-edu/conversation_data.jsonl
   --input-key prompt
   --label-key answer
   --metadata-key metadata

   # Do NOT apply automatic chat template - we handle in custom function
   --apply-chat-template
   --rollout-shuffle
   --num-rollout 1500  # Reduced since conversations are longer
   --rollout-batch-size 16  # Reduced due to longer sequences
   --n-samples-per-prompt 2
   --rollout-max-response-len 4096  # Increased for multi-turn
   --rollout-temperature 1.0

   # eval args (optional - for using conversation format testing)
   # --eval-interval 25
   # --eval-prompt-data conv_test /path/to/test_conversations.jsonl
   # --eval-input-key prompt
   # --eval-label-key reward_model
   # --n-samples-per-eval-prompt 1

   --global-batch-size 64
   --balance-data
)

PERF_ARGS=(
   --tensor-model-parallel-size 4
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 8
   --expert-tensor-parallel-size 1

   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1

   # --micro-batch-size 1
   --use-dynamic-batch-size
   --max-tokens-per-gpu 20480
)

GRPO_ARGS=(
   --advantage-estimator grpo
   --use-kl-loss
   --kl-loss-coef 0.001
   --kl-loss-type low_var_kl
   --entropy-coef 0.00
   --eps-clip 0.2
   --eps-clip-high 0.28

   # whether enabling TIS
   # --use-tis
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98

   --optimizer-cpu-offload
   --overlap-cpu-optimizer-d2h-h2d
   --use-precision-aware-optimizer
)

WANDB_ARGS=(
   # --use-wandb
   # --wandb-project slime-dev
   # --wandb-group search-r1_qwen2.5-3B-test-messages
   # --wandb-key ${WANDB_KEY}
)

SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 8
   --sglang-mem-fraction-static 0.7
   --sglang-cuda-graph-bs 1 2 4 8 $(seq 16 8 256)
)

MISC_ARGS=(
   # default dropout in megatron is 0.1
   --attention-dropout 0.0
   --hidden-dropout 0.0
   # should be good for model performance
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   # need to comment this when using model with MLA
   --attention-backend flash
)

CUSTOM_ARGS=(
   # Use the NEW messages-based custom generate function
   --custom-generate-function-path examples.muti-turn-edu.generate_with_edu_messages.generate
   --custom-rm-path examples.muti-turn-edu.generate_with_edu_messages.reward_func

   # TIS-related args, recommended to enable when using TIS
   # --custom-config-path examples/train_infer_mismatch_helper/mis.yaml
   # --custom-tis-function-path examples.train_infer_mismatch_helper.mis.compute_mis_weights_with_cp

   # New: Message format specific configs (store as metadata)
   --custom-messages-format true
   --custom-conversation-mode true
)

# launch the master node of ray in container
export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
ray start --head --node-ip-address ${MASTER_ADDR} --num-gpus 8 --disable-usage-stats

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"/root/Megatron-LM/:${SCRIPT_DIR}\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\"
  }
}"

ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 train.py \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node 8 \
   --colocate \
   ${MODEL_ARGS[@]} \
   ${CKPT_ARGS[@]} \
   ${ROLLOUT_ARGS[@]} \
   ${OPTIMIZER_ARGS[@]} \
   ${GRPO_ARGS[@]} \
   ${WANDB_ARGS[@]} \
   ${PERF_ARGS[@]} \
   ${SGLANG_ARGS[@]} \
   ${MISC_ARGS[@]} \
   ${CUSTOM_ARGS[@]}