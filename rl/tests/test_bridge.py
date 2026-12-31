"""Exercise the real worker and hooks with local stand-ins for Slime and inference."""

import asyncio
import json
import sys
from types import SimpleNamespace

import pytest

from interact_env.slime_bridge.generate import apply_completion, generate
from interact_env.slime_bridge.rewards import normalize


class Sample(SimpleNamespace):
    Status = SimpleNamespace(COMPLETED="completed", TRUNCATED="truncated")

    def __init__(self, **kwargs):
        super().__init__(weight_versions=[], **kwargs)

    def get_reward_value(self, args):
        return self.reward


def samples():
    return [
        Sample(
            group_index=0,
            rollout_id=i,
            reward=float(i),
            metadata={
                "group_key": "same",
                "episode_id": str(i),
                "reward_version": "v1",
                "turn_index": j,
                "num_turns": n,
            },
        )
        for i, n in enumerate([1, 3])
        for j in range(n)
    ]


def test_normalize_counts_each_episode_once():
    args = SimpleNamespace(advantage_estimator="grpo")
    a, b, c, d = samples()
    raw, rewards = normalize(args, [b, a, d, c])
    assert raw == [1, 0, 1, 1]
    assert rewards == pytest.approx([2**-0.5, -(2**-0.5), 2**-0.5, 2**-0.5], abs=1e-6)
    with pytest.raises(ValueError, match="incomplete"):
        normalize(args, [a, b, c])
    b.metadata["group_key"] = "other"
    with pytest.raises(ValueError, match="mixed engine"):
        normalize(args, [a, b, c, d])
    a.group_index = 2
    a.rollout_id = b.rollout_id
    with pytest.raises(ValueError, match="reused"):
        normalize(args, [a, b, c, d])


@pytest.fixture
def server(monkeypatch):
    requests = []

    async def post(url, payload, **kwargs):
        requests.append(payload)
        return {
            "text": "arbitrary non-JSON speech",
            "meta_info": {
                "finish_reason": {"type": "stop"},
                "prompt_tokens": 2,
                "completion_tokens": 2,
                "output_token_logprobs": [[-0.1, 42], [-0.2, 99]],
                "weight_version": 3,
            },
        }

    tokenizer = SimpleNamespace(
        apply_chat_template=lambda messages, **kw: json.dumps(messages), encode=lambda text, **kw: [10, 11]
    )
    state = SimpleNamespace(tokenizer=tokenizer, processor=None, aborted=False)
    for name, module in {
        "slime.utils.types": SimpleNamespace(Sample=Sample),
        "slime.utils.http_utils": SimpleNamespace(post=post),
        "slime.utils.processing_utils": SimpleNamespace(build_processor_kwargs=dict),
        "slime.rollout.sglang_rollout": SimpleNamespace(
            GenerateState=lambda args: state, get_model_url=lambda *args: "mock"
        ),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return requests


@pytest.mark.parametrize("limit", [2, 3])
def test_generation_contract(server, fixture_adapter, tmp_path, limit):
    args = SimpleNamespace(
        interact={"output_root": str(tmp_path), "max_decisions": limit}, rollout_max_context_len=50
    )
    sample = Sample(
        index=5,
        group_index=1,
        rollout_id=8,
        metadata={"episode": {"engine": "fixture", "task_id": "private", "config": {"plan": "secret"}}},
    )
    run = generate(args, sample, {"max_new_tokens": 4})
    if limit == 2:
        with pytest.raises(RuntimeError, match="decision limit"):
            asyncio.run(run)
        assert not list(tmp_path.glob("*/training_audit.json"))
        return
    turns = asyncio.run(run)
    assert len(turns) == len(server) == 3
    assert len({t.index for t in turns}) == 3
    for t, request in zip(turns, server, strict=True):
        assert "secret" not in t.prompt and "private" not in t.prompt
        assert t.tokens == request["input_ids"] + [42, 99]
        assert t.rollout_log_probs == [-0.1, -0.2] and t.loss_mask == [1, 1]
        assert t.rollout_id == 8 and t.reward == 1 and t.metadata["num_turns"] == 3


@pytest.mark.parametrize(
    "change",
    [
        {"prompt_tokens": 5},
        {"completion_tokens": 3},
        {"finish_reason": {"type": "abort"}},
        {"output_token_logprobs": [[float("nan"), 3]]},
    ],
)
def test_invalid_completion(server, change):
    meta = {"finish_reason": {"type": "stop"}, "output_token_logprobs": [[-0.1, 1]]}
    with pytest.raises(RuntimeError):
        apply_completion(Sample(tokens=[1]), {"text": "x", "meta_info": {**meta, **change}})


def test_visual_observation_preserves_image_order(server):
    import base64
    import io

    from PIL import Image

    from interact_env.slime_bridge.generate import encode_decision

    def frame(color):
        stream = io.BytesIO()
        Image.new("RGB", (1, 1), color).save(stream, format="PNG")
        return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()

    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            assert messages[0] == {"role": "system", "content": "instructions"}
            assert messages[1]["content"] == [
                {"type": "text", "text": "question"},
                {"type": "image"},
                {"type": "image"},
            ]
            return "rendered"

        def __call__(self, text, images):
            assert text == "rendered"
            return {
                "input_ids": [[1, 2]],
                "attention_mask": [[1, 1]],
                "pixel_values": [image.getpixel((0, 0)) for image in images],
            }

    observation = {"system": "instructions", "user": "question", "images": [frame("red"), frame("blue")]}
    _, ids, _, inputs = encode_decision(observation, None, Processor())
    assert ids == [1, 2]
    assert inputs == {"pixel_values": [(255, 0, 0), (0, 0, 255)]}


@pytest.mark.parametrize("failure", ["timeout", "weight_change", "context_overflow"])
def test_incomplete_generation_has_no_training_audit(server, fixture_adapter, tmp_path, monkeypatch, failure):
    http = sys.modules["slime.utils.http_utils"]
    post = http.post

    async def broken_post(*args, **kwargs):
        if failure == "timeout":
            await asyncio.sleep(10)
        output = await post(*args, **kwargs)
        output["meta_info"]["weight_version"] = len(server)
        return output

    monkeypatch.setattr(http, "post", broken_post)
    args = SimpleNamespace(
        interact={"output_root": str(tmp_path), "inference_timeout": 0.1},
        rollout_max_context_len=5 if failure == "context_overflow" else 50,
    )
    sample = Sample(
        index=5,
        group_index=1,
        rollout_id=8,
        metadata={"episode": {"engine": "fixture", "task_id": "example"}},
    )
    message = {
        "timeout": "inference timed out",
        "weight_change": "weights changed",
        "context_overflow": "context budget",
    }[failure]
    with pytest.raises(TimeoutError if failure == "timeout" else RuntimeError, match=message):
        asyncio.run(generate(args, sample, {"max_new_tokens": 4}))
    assert not list(tmp_path.glob("*/training_audit.json"))
    if failure == "timeout":
        receipt = json.loads(next(tmp_path.glob("*/failure.json")).read_text())
        assert receipt["phase"] == "inference" and receipt["completed_turns"] == 0
