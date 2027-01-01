import asyncio
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from interact_env import Action, Decision, Environment, EpisodeResult, EpisodeSpec, Observation

ROOT = Path(__file__).resolve().parents[1]


def test_runtime_imports_no_trainer_or_native_engine():
    code = "import sys, interact_env; assert not any(k.startswith(('slime.', 'openwebrl', 'cooksim', 'e2e_stepin_rollout')) for k in sys.modules)"
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        check=True,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        timeout=15,
    )


def test_worker_timeout_identifies_episode_and_log(tmp_path, fixture_adapter):
    from types import SimpleNamespace

    async def stalled_read():
        await asyncio.sleep(10)

    async def run():
        env = Environment(EpisodeSpec("fixture", "task"), tmp_path, timeout=0.001)
        env.process = SimpleNamespace(stdout=SimpleNamespace(readline=stalled_read))
        with pytest.raises(TimeoutError, match="Native worker response timed out") as error:
            await env._receive()
        assert env.episode_id in str(error.value) and "worker.log" in str(error.value)

    asyncio.run(run())


def test_policy_observation_is_an_allowlist():
    with pytest.raises(TypeError):
        Observation("system", "user", hidden_plan="secret")
    with pytest.raises(ValueError):
        Observation("system", "user", images=("/private/image.png",))
    with pytest.raises(ValueError):
        EpisodeResult("id", "infra_failure", False, True, True, 0.0, "bad")
    assert EpisodeSpec("vh", "task").group_key != EpisodeSpec("cooking", "task").group_key


def test_shared_runtime_is_not_cooking_specific(tmp_path, fixture_adapter):
    async def run():
        env = Environment(EpisodeSpec("fixture", "task", config={"hidden_plan": "secret"}), tmp_path)
        try:
            msg = await env.reset()
            ticks = []
            while isinstance(msg, Decision):
                assert "secret" not in json.dumps(asdict(msg))
                assert msg.action_schema == "fixture.free_text" and msg.time_unit == "seconds"
                ticks.append(msg.tick)
                with pytest.raises(ValueError):
                    await env.step(Action("other-episode", msg.decision_id, "oops"))
                msg = await env.step(Action(env.episode_id, msg.decision_id, "arbitrary non-JSON speech"))
            assert ticks == [0, 0.25, 0.5] and msg.outcome == "fixture_finished"
            assert msg.reward == 1.0
        finally:
            await env.close()
        assert env.process.returncode == 0

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["cancel", "worker_error", "timeout"])
def test_failed_episode_reaps_worker_and_rejects_replay(fixture_adapter, tmp_path, failure):
    async def run():
        env = Environment(EpisodeSpec("fixture", "task"), tmp_path)
        if failure == "timeout":
            env.timeout = 0.000001
            with pytest.raises(TimeoutError, match="worker.log"):
                await env.reset()
        else:
            msg = await env.reset()
            if failure == "cancel":
                await env.close()
            else:
                with pytest.raises(RuntimeError, match="native worker failed"):
                    await env.step(Action(msg.episode_id, msg.decision_id, "invalid fixture response"))
        assert env.process.returncode is not None
        assert env.pending is None
        with pytest.raises(ValueError, match="pending"):
            await env.step(Action(env.episode_id, 0, "arbitrary non-JSON speech"))
        await env.close()

    asyncio.run(run())
