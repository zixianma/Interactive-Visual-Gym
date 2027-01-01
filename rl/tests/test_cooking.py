"""Compare the worker against CookSim's native, model-free assistant callback."""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from interact_env import Action, Decision, Environment, EpisodeSpec
from interact_env.adapters.cooking import CookingSpec, _image_url, parse_reply
from interact_env.adapters.cooking_rewards import score


def test_scripted_cook_prompt_and_outcome_parity(tmp_path, monkeypatch):
    pytest.importorskip("cooksim_bench")
    spec = CookingSpec()
    # Run the reference in its own process. CookSim reads settings at import.
    code = """
import json, sys
from contextlib import redirect_stdout
import random
import numpy as np
from cooksim.interact.persona_v2 import BY_NAME
from cooksim_bench.e2e_stepin_rollout import run

random.seed(0)
np.random.seed(0)

class Silent:
    def __init__(self):
        self.prompts = []

    def sup_call(self, system, user, frames):
        assert not frames
        self.prompts.append([system, user])
        return {"text": "", "flag": None}

policy = Silent()
with redirect_stdout(sys.stderr):
    report = run(sys.argv[1], "pv2_baseline", "hardsoft", None, None,
                 persona_v2=BY_NAME["baseline"], obs_mode="text_state_map", sup_client=policy)
print(json.dumps([report, policy.prompts], default=str))
"""
    reference = subprocess.run(
        [sys.executable, "-c", code, spec.case],
        cwd=tmp_path,
        env={
            **{k: v for k, v in os.environ.items() if not k.startswith("COOKSIM_")},
            "COOKSIM_SCRIPTED_COOK": "template",
            "COOKSIM_SCRIPTED_ACCEPT": "1",
            "COOKSIM_GRADER": "engine",
            "COOKSIM_PACE": "tight",
            "COOKSIM_NO_VIDEO": "1",
            "COOKSIM_ASSIST_LATENCY": "0",
            "COOKSIM_SCHED": "v5",
        },
        text=True,
        capture_output=True,
        check=True,
        timeout=120,
    )
    expected, expected_prompts = json.loads(reference.stdout)

    async def rollout():
        env = Environment(EpisodeSpec("cooking", spec.case), tmp_path)
        prompts = []
        try:
            msg = await env.reset()
            while isinstance(msg, Decision):
                assert msg.tick is not None and msg.time_unit == "cooksim_tick"
                assert not msg.observation.images
                prompts.append([msg.observation.system, msg.observation.user])
                msg = await env.step(Action(env.episode_id, msg.decision_id, '{"text":"","flag":null}'))
            assert msg.eligible and msg.reward == float(expected["outcome"] == "won")
            assert msg.components["assistant_calls"] == len(prompts)
            assert msg.components["invalid_responses"] == 0
            return json.loads(Path(msg.artifacts["native_report"]).read_text()), prompts
        finally:
            await env.close()

    # Inherited switches must not bypass the external policy.
    monkeypatch.setenv("COOKSIM_SILENT_ASSISTANT", "1")
    actual, prompts = asyncio.run(rollout())
    assert prompts and prompts == expected_prompts
    assert actual["grader"] == "engine"
    for key in ("outcome", "ticks", "actions", "flags", "injections", "errors_offered", "plate_seq"):
        assert actual[key] == expected[key], key


def test_gemini_requires_explicit_model():
    with pytest.raises(ValueError, match="human_model"):
        CookingSpec(human="gemini").validate()


def test_cooking_callback():
    assert parse_reply('<think>{"text":"private"}') == {}
    assert parse_reply('<think>{"text":"private"}</think> ```json {"text":"hello"} ```') == {"text": "hello"}
    assert parse_reply('{"cook_progress":{"text":123}}') == {}
    assert parse_reply('{"flag":"wrong order"}') == {}
    assert _image_url(b"\xff\xd8").startswith("data:image/jpeg;base64,")
    assert _image_url(b"\x89PNG").startswith("data:image/png;base64,")


def test_training_reward_boundaries():
    report = {
        "outcome": "won",
        "errors_planned": 1,
        "injections": [{"family": "error", "prevented": True}],
        "false_positives": [{}] * 20,
    }
    assert score(report)[0] == 1
    assert score(report, "cooking_success_prevention_v1")[0] == 1.30
    assert score(report, "cooking_prevention_turns_v1", 200)[0] == pytest.approx(0.95)
    with pytest.raises(ValueError, match="assistant_turns"):
        score(report, "cooking_prevention_turns_v1", 201)
    with pytest.raises(ValueError, match="exactly one"):
        score({**report, "errors_planned": 2}, "cooking_success_only_v1")
    with pytest.raises(ValueError, match="aborted"):
        score({"outcome": "timeout", "aborted": "wall_clock"})
