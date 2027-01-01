"""Check the public GRPO commands without importing GPU libraries."""

import json
import os
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("profile", "modes"),
    [
        ("screensim", [("screensim", "frames")]),
        ("cooksim", [("cooking", "text_state_map")]),
        ("both", [("screensim", "relational"), ("cooking", "text_state_map")]),
    ],
)
def test_qwen_command(tmp_path, profile, modes):
    examples = Path(__file__).resolve().parents[1] / "examples"
    model = tmp_path / "slime/scripts/models/qwen2.5-3B.sh"
    model.parent.mkdir(parents=True)
    model.write_text("MODEL_ARGS=(--num-layers 36)\n")
    (tmp_path / "slime/train.py").touch()
    checkpoint = tmp_path / "Qwen2.5-VL-3B-Instruct"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    capture = tmp_path / "python"
    capture.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$INTERACT_OUTPUT_ROOT.args"\n')
    capture.chmod(0o700)
    subprocess.run(
        ["bash", str(examples / "qwen_grpo.sh"), profile, "--num-rollout", "9"],
        cwd=tmp_path,
        env={"PATH": f"{tmp_path}:{os.environ['PATH']}"},
        check=True,
    )
    argv = next(tmp_path.glob("interact-runs/*/episodes.args")).read_text().splitlines()
    assert Path(argv[0]) == examples / "train_qwen.py"
    assert argv[argv.index("--advantage-estimator") + 1] == "grpo"
    assert argv[argv.index("--hf-checkpoint") + 1] == str(checkpoint)
    assert argv[argv.index("--global-batch-size") + 1] == "2"
    assert argv[argv.index("--custom-model-provider-path") + 1].endswith("qwen25_vl.model_provider")
    assert [argv[i + 1] for i, arg in enumerate(argv) if arg == "--num-rollout"][-1] == "9"
    data = Path(argv[argv.index("--prompt-data") + 1])
    episodes = [json.loads(row)["metadata"]["episode"] for row in data.read_text().splitlines()]
    assert [(ep["engine"], ep["config"]["observation"]) for ep in episodes] == modes
