# Interact RL

## Train Qwen2.5-VL-3B with GRPO

Use a two-GPU Linux node with [Slime at 4c193f1](https://github.com/THUDM/slime/tree/4c193f1f37509cca70f0e88807a9305b70f63f4e), Megatron Bridge and SGLang installed. From the IVG root, set `SLIME_DIR` and `CKPT` if your Slime checkout and local model differ from the defaults below.

```bash
export SLIME_DIR="$PWD/slime" CKPT="$PWD/Qwen2.5-VL-3B-Instruct"
python -m pip install -e cooksim -e screensim -e 'rl[dev]'
python -m playwright install chromium
```

Choose one run. Each step uses two episodes with a scripted user. Checkpoints are saved under `interact-runs/`.

```bash
bash rl/examples/qwen_grpo.sh screensim --num-rollout 9 --save-interval 9  # screenshots, detection F1
bash rl/examples/qwen_grpo.sh cooksim                   # text map, task success
bash rl/examples/qwen_grpo.sh both                      # one text step per engine
```

Keep traces private and exclude these training cases from held-out evaluation.

## CPU checks

```bash
python rl/examples/silent.py
python -m pytest -q rl/tests
```
