# Interact RL

Train an assistant that observes a simulated user and offers advice. CookSim and ScreenSim run the task, apply the user's actions and produce the final report. The optional Slime hooks turn each assistant decision into a training sample. This package leaves the engine code, official grading and submission tools unchanged.

## Run two offline episodes

Use Python 3.10+ on Linux and run from the repository root in a fresh environment. Editable installs keep each engine next to its benchmark files.

```bash
python -m pip install -e cooksim -e screensim -e 'rl[dev]'
python rl/examples/silent.py
python -m pytest -q rl/tests
```

[The example](examples/silent.py) runs a silent policy against both scripted users with text observations. It prints each task's decision count, outcome, reward version, reward and output directory. These are integration checks. Scripted users, privileged text maps and zero CookSim latency differ from benchmark conditions. Keep the [example cases](examples/tasks.jsonl) out of training for any evaluation that treats them as held out.

| Engine key | Default observation | Text example | Default training reward |
|---|---|---|---|
| `cooking` | `text_state_map` | CookSim v5, baseline persona, tight pace, zero latency ticks | `native_outcome_v1` gives 1 for a win and 0 for any other completed outcome |
| `screensim` | `frames` | `relational` uses the sv2 map without images | `screensim_f1_v1` uses native detection F1 and requires at least one fired error |

Set `metadata.episode.config.observation` to `frames` for visual rollouts. Install Chromium with `python -m playwright install chromium`. For CookSim, also run `cooksim-server --port 17773` in another terminal. ScreenSim uses sv1 with two frames by default. VH-Home has no adapter here.

## Connect a policy

Create one `Environment` per `EpisodeSpec`. Await `reset()`, then respond to each `Decision` with an `Action` carrying the same episode ID, decision ID and raw model output. Pass only the observation's system text, user text and ordered images to the policy. Each engine defines its own response schema in the prompt. Stop on `EpisodeResult` and always await `close()` in a `finally` block.

The worker runs in a separate process and inherits the environment. Use trusted configurations. The default `human="scripted"` uses engine grading. Setting `human="gemini"` and an explicit `human_model` enables potentially billable calls and switches to the simulated user's judgments. Keep credentials outside episode specs. Treat episode directories as private because they contain settings, prompts, images, replies, logs, reports and, for Slime, token audits.

<details>
<summary>Slime training configuration</summary>

The hooks target [THUDM/Slime at 4c193f1](https://github.com/THUDM/slime/tree/4c193f1f37509cca70f0e88807a9305b70f63f4e). Install `rl` in the trainer environment and make the engines available to workers. Set `IVG` to the absolute checkout path and add these arguments to a working Slime launch for your model.

```bash
--prompt-data "$IVG/rl/examples/tasks.jsonl" --input-key prompt \
--custom-generate-function-path interact_env.slime_bridge.generate.generate \
--custom-reward-post-process-path interact_env.slime_bridge.rewards.normalize \
--custom-rollout-log-function-path interact_env.slime_bridge.metrics.log_rollout \
--advantage-estimator grpo --n-samples-per-prompt 2 --rollout-top-p 1 \
--rollout-max-context-len 16384 --rollout-max-response-len 512 --use-rollout-logprobs
```

The dataset prompt is a placeholder. The worker generates the actual observations. Use a compatible multimodal processor for images. Slime's optional `--custom-config-path` accepts an `interact` mapping with `worker_python` (absolute interpreter path), `worker_timeout` (180 seconds per response), `inference_timeout` (120 seconds), `max_decisions` (300), and `output_root` (defaults to `interact-runs/episodes`, overridden by `INTERACT_OUTPUT_ROOT`).

Each rollout ID must identify one episode across the batch. GRPO centers rewards across episodes sharing the same spec and reward version, then broadcasts each advantage to its turns. Slime uses the sum of response masks per rollout for token weighting. Use the episode metrics for comparisons because generic per-turn means overweight longer episodes. Partial rollouts and group reward models are unsupported. An exceeded decision limit, worker failure or context overflow raises an error before training data is returned. A native terminal timeout can still be a valid task outcome.

The offline tests substitute the trainer and inference server. They do not validate GPU training, model-specific tokenization or paid user behavior.
</details>

<details>
<summary>Alternative training rewards</summary>

[ScreenSim](interact_env/adapters/screensim_rewards.py) also supports `screensim_intime_success_v1` for strict binary success. The goal can be met without meeting that stricter criterion.

[CookSim](interact_env/adapters/cooking_rewards.py) supports `assistant_detection_v1` for error-bearing tasks. It averages win credit and detected errors divided by planned errors, then subtracts 0.1 per false flag up to 1. Single-error variants separately add prevention credit, false-flag penalties and a turn cost. Select a version with `config.reward_version` and keep its name with reported training results.
</details>
