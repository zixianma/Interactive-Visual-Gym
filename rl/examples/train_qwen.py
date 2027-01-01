"""Run the pinned Slime trainer with Qwen2.5-VL model registration."""

import os
import signal

from interact_env.slime_bridge.qwen25_vl import register


def interrupted(signum, _frame):
    raise SystemExit(128 + signum)


def main():
    register()
    from slime.utils.arguments import parse_args

    args = parse_args()
    if os.environ.get("IVG_PARSE_ONLY") == "1":
        print("Parsed", args.prompt_data, args.custom_model_provider_path, flush=True)
        return

    import ray
    from train import train

    signal.signal(signal.SIGTERM, interrupted)
    try:
        ray.init(
            address="local", num_cpus=16, num_gpus=2, object_store_memory=4 * 1024**3, include_dashboard=False
        )
        train(args)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
