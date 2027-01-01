#!/usr/bin/env bash
# Append IVG hooks and example data to an existing model-specific Slime launch.
set -euo pipefail
if (( $# == 0 )); then
  echo "Usage: bash rl/examples/train.sh <Slime launch command> [arguments...]" >&2
  exit 2
fi
examples="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$@" \
  --prompt-data "${IVG_TASKS:-$examples/tasks.jsonl}" --input-key prompt \
  --custom-generate-function-path interact_env.slime_bridge.generate.generate \
  --custom-reward-post-process-path interact_env.slime_bridge.rewards.normalize \
  --custom-rollout-log-function-path interact_env.slime_bridge.metrics.log_rollout \
  --advantage-estimator grpo --n-samples-per-prompt 2 --rollout-top-p 1 \
  --rollout-max-context-len 16384 --rollout-max-response-len 512 --use-rollout-logprobs
