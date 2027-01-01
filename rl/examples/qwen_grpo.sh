#!/usr/bin/env bash
# Local two-GPU Qwen2.5-VL GRPO example. Run from the IVG checkout.
set -euo pipefail
umask 077
examples="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-}" in
  screensim|cooksim) export IVG_TASKS="$examples/$1.jsonl" ;;
  both) export IVG_TASKS="$examples/tasks.jsonl" ;;
  *) echo "Usage: bash rl/examples/qwen_grpo.sh {screensim|cooksim|both} [Slime options]" >&2; exit 2 ;;
esac
profile=$1
shift
slime="$(cd "${SLIME_DIR:-./slime}" && pwd)"
ckpt="$(cd "${CKPT:-./Qwen2.5-VL-3B-Instruct}" && pwd)"
[[ -f "$slime/train.py" && -f "$ckpt/config.json" ]] || {
  echo 'Set SLIME_DIR to the Slime checkout and CKPT to the Qwen2.5-VL-3B-Instruct directory.' >&2
  exit 2
}
source "$slime/scripts/models/qwen2.5-3B.sh"
export PYTHONPATH="$examples/..:$slime${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p interact-runs
run="$(mktemp -d "$PWD/interact-runs/$profile.XXXXXXXX")"
export INTERACT_OUTPUT_ROOT="$run/episodes"
export CUDA_DEVICE_MAX_CONNECTIONS=1
echo "Run directory: $run"
cd "$slime"
exec bash "$examples/train.sh" python "$examples/train_qwen.py" "${MODEL_ARGS[@]}" \
  --hf-checkpoint "$ckpt" --load "$ckpt" --save "$run/checkpoints" --save-interval 2 \
  --make-vocab-size-divisible-by 64 --num-rollout 2 --num-gpus-per-node 2 \
  --actor-num-nodes 1 --actor-num-gpus-per-node 2 --colocate \
  --tensor-model-parallel-size 2 --sequence-parallel --pipeline-model-parallel-size 1 --context-parallel-size 1 \
  --moe-token-dispatcher-type alltoall \
  --custom-model-provider-path interact_env.slime_bridge.qwen25_vl.model_provider \
  --custom-megatron-init-path interact_env.slime_bridge.qwen25_vl.register \
  --rollout-batch-size 1 --micro-batch-size 1 --global-batch-size 2 --rollout-temperature 0.8 \
  --kl-coef 0 --kl-loss-coef 0 --entropy-coef 0 \
  --optimizer adam --lr 5e-7 --lr-decay-style constant --weight-decay 0 \
  --attention-dropout 0 --hidden-dropout 0 --attention-backend flash \
  --rollout-num-gpus-per-engine 1 --sglang-mem-fraction-static 0.35 \
  --sglang-server-concurrency 2 --sglang-max-running-requests 2 --sglang-chunked-prefill-size 2048 \
  --sglang-disable-cuda-graph "$@"
