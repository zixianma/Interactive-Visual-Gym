# Interact RL

Run CookSim and ScreenSim with scripted users and a silent assistant. Use Linux with Python 3.10+ and run these commands from the repository root.

```bash
python -m pip install -e cooksim -e screensim -e 'rl[dev]'
python rl/examples/silent.py
python -m pytest -q rl/tests
```

The examples use text observations and require no GPU or API key. Keep the traces in `interact-runs/episodes/` private.

## Train with Slime

Pass your configured [Slime](https://github.com/THUDM/slime/tree/4c193f1f37509cca70f0e88807a9305b70f63f4e) launch command to the wrapper. The launcher must forward extra arguments to the trainer.

```bash
bash rl/examples/train.sh bash /path/to/your-slime-launcher.sh
```

Edit [tasks.jsonl](examples/tasks.jsonl) to choose training cases. Keep evaluation cases held out.
