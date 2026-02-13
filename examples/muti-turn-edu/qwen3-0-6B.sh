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
source "/inspire/hdd/project/ai4education/public/edurl_slime_26/slime/scripts/models/qwen3-0.6B.sh"

function test_data_install() {
    cd /inspire/hdd/project/ai4education/public/edurl_slime_26/slime
    source scripts/models/qwen3-0.6B.sh
PYTHONPATH=/root/Megatron-LM:$PYTHONPATH torchrun --nproc-per-node 1 \
   tools/convert_hf_to_torch_dist.py \
   ${MODEL_ARGS[@]} \
   --hf-checkpoint /inspire/hdd/project/ai4education/public/Models/Qwen/Qwen3-0.6B \
   --save /inspire/hdd/project/ai4education/public/Models/Qwen/Qwen3-06B_torch_dist/

   cd /inspire/hdd/project/ai4education/public/edurl_slime_26/slime;bash /inspire/hdd/project/ai4education/public/edurl_slime_26/slime/examples/muti-turn-edu/qwen3-0-6B.sh
}
CKPT_ARGS=(
   --hf-checkpoint /inspire/hdd/project/ai4education/public/Models/Qwen/Qwen3-0.6B
#   tree /inspire/hdd/project/ai4education/public/Models/Qwen/Qwen3-06B_torch_dist/
#/inspire/hdd/project/ai4education/public/Models/Qwen/Qwen3-06B_torch_dist/
#|-- latest_checkpointed_iteration.txt
#`-- release
#    |-- __0_0.distcp
#    |-- __0_1.distcp
#    |-- common.pt
#    |-- metadata.json
#    `-- modelopt_run_config.yaml
#
#1 directory, 6 files
   --ref-load /inspire/hdd/project/ai4education/public/Models/Qwen/Qwen3-06B_torch_dist/
   # --load /root/Qwen2.5-3B_slime/
   --save /inspire/hdd/project/ai4education/public/edurl_slime_26/ckpt/muti-turn-edu/qwen3-0-6B
   --save-interval 20
)

ROLLOUT_ARGS=(
   --prompt-data /inspire/hdd/project/ai4education/public/edurl_slime_26/slime/examples/muti-turn-edu/data.jsonl
   --input-key prompt
   --label-key answer
   --metadata-key metadata

   --apply-chat-template
   --rollout-shuffle
   --num-rollout 3000
   --rollout-batch-size 1
   --n-samples-per-prompt 2
   --rollout-max-response-len 2048
   --rollout-temperature 1
   # eval args
   # --eval-interval 25
   # --eval-prompt-data nq_test /root/Search-R1/data/nq_hotpotqa_train/test.parquet@[0:3000]
   # # --eval-prompt-data nq_test /root/nq_search/test.parquet
   # --eval-input-key prompt
   # --eval-label-key reward_model
   # --n-samples-per-eval-prompt 1
   --global-batch-size 2
   --balance-data
)

PERF_ARGS=(
   --tensor-model-parallel-size 1
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1
   --micro-batch-size 1
   --max-tokens-per-gpu 4096
)

GRPO_ARGS=(
   --advantage-estimator grpo
   --use-kl-loss
   --kl-loss-coef 0.001
   --kl-loss-type low_var_kl
   --entropy-coef 0.00
   --eps-clip 0.2
   --eps-clip-high 0.28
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

SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 1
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
   --custom-generate-function-path examples.muti-turn-edu.generate_with_edu.generate
   --custom-rm-path examples.muti-turn-edu.generate_with_edu.reward_func
)

# launch the master node of ray in container
export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
ray start --head --node-ip-address ${MASTER_ADDR} --num-gpus 1 --disable-usage-stats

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
   --actor-num-gpus-per-node 1 \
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
