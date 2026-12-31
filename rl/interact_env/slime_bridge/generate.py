"""Engine-neutral Slime custom generation; no native simulator imports."""

import asyncio
import base64
import hashlib
import io
import json
import math
import os
from dataclasses import asdict

from ..protocol import Action, Decision, EpisodeSpec
from ..runtime import Environment


def encode_decision(decision, tokenizer, processor):
    from PIL import Image
    from slime.utils.processing_utils import build_processor_kwargs

    images = [
        Image.open(io.BytesIO(base64.b64decode(s.split(",", 1)[1]))).convert("RGB")
        for s in decision["images"]
    ]
    # Native clients send the user text first, then ordered observation images.
    content = [{"type": "text", "text": decision["user"]}] + [{"type": "image"} for _ in images]
    messages = [{"role": "system", "content": decision["system"]}] if decision["system"] else []
    messages.append({"role": "user", "content": content if images else decision["user"]})
    template = processor if images else tokenizer
    if template is None:
        raise ValueError("image observations require a multimodal processor")
    prompt = template.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    if images:
        encoded = processor(text=prompt, **build_processor_kwargs({"images": images}))
        ids = encoded["input_ids"][0]
        train_inputs = {k: v for k, v in encoded.items() if k not in ("input_ids", "attention_mask")}
    else:
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        train_inputs = None
    return prompt, [int(token) for token in ids], images, train_inputs


def apply_completion(turn, output):
    """Use the server's exact generated token IDs, including its real stop tokens."""
    from slime.utils.types import Sample

    meta = output["meta_info"]
    reason = meta["finish_reason"]["type"]
    if reason not in ("stop", "length"):
        raise RuntimeError(f"inference did not complete: {reason}")
    pairs = meta.get("output_token_logprobs", [])
    if not pairs or any(not isinstance(p[1], int) or p[0] is None or not math.isfinite(p[0]) for p in pairs):
        raise RuntimeError("missing or invalid on-policy token likelihoods")
    if meta.get("completion_tokens", len(pairs)) != len(pairs):
        raise RuntimeError("completion token/logprob count mismatch")
    if meta.get("prompt_tokens", len(turn.tokens)) != len(turn.tokens):
        raise RuntimeError("server/learner prompt token count mismatch")
    turn.tokens = turn.tokens + [p[1] for p in pairs]
    turn.response = output["text"]
    turn.response_length = len(pairs)
    turn.rollout_log_probs = [float(p[0]) for p in pairs]
    turn.loss_mask = [1] * len(pairs)
    turn.status = Sample.Status.COMPLETED if reason == "stop" else Sample.Status.TRUNCATED
    if "weight_version" in meta:
        turn.weight_versions.append(str(meta["weight_version"]))
    turn.metadata["finish_reason"] = reason
    return turn


async def generate(args, sample, sampling_params, evaluation=False):
    from slime.rollout.sglang_rollout import GenerateState, get_model_url
    from slime.utils.http_utils import post
    from slime.utils.types import Sample

    if getattr(args, "partial_rollout", False) or getattr(args, "group_rm", False):
        raise ValueError("initial environment bridge supports complete trajectories with native rewards only")
    if sampling_params.get("top_p", 1.0) != 1.0:
        raise ValueError("top-p replay is not implemented by this bridge; use top_p=1")
    state = GenerateState(args)
    settings = dict(getattr(args, "interact", {}))
    # Task/human/timing configuration is private and never passed to encode_decision.
    spec = EpisodeSpec(**sample.metadata["episode"])
    env = Environment(
        spec,
        os.environ.get("INTERACT_OUTPUT_ROOT", settings.get("output_root", "interact-runs/episodes")),
        timeout=settings.get("worker_timeout", 180),
        python=settings.get("worker_python"),
    )
    rollout_id = sample.rollout_id if sample.rollout_id is not None else sample.index
    if not isinstance(rollout_id, int) or not isinstance(sample.index, int):
        raise TypeError("Slime parent sample needs integer index and rollout_id")
    turns = []
    limit = settings.get("max_decisions", 300)
    if not isinstance(limit, int) or not 1 <= limit <= 65536:
        raise ValueError("max_decisions must be in [1, 65536]")
    try:
        decision = await env.reset()
        while isinstance(decision, Decision):
            if state.aborted:
                raise RuntimeError("rollout cancelled; incomplete trajectory is not training data")
            if len(turns) >= limit:
                raise RuntimeError("decision limit reached before native terminal reward")
            observation = asdict(decision.observation)
            prompt, ids, images, train_inputs = encode_decision(observation, state.tokenizer, state.processor)
            if (
                args.rollout_max_context_len is not None
                and len(ids) + sampling_params["max_new_tokens"] > args.rollout_max_context_len
            ):
                raise RuntimeError("native prompt exceeds context budget; no silent truncation")
            turn = Sample(
                group_index=sample.group_index,
                index=(sample.index << 16) | len(turns),
                rollout_id=rollout_id,
                prompt=prompt,
                tokens=ids,
                multimodal_inputs={"images": images} if images else None,
                multimodal_train_inputs=train_inputs,
                metadata={
                    "engine": spec.engine,
                    "task_id": spec.task_id,
                    "group_key": spec.group_key,
                    "episode_id": env.episode_id,
                    "turn_index": len(turns),
                    "tick": decision.tick,
                    "time_unit": decision.time_unit,
                    "action_schema": decision.action_schema,
                    "observation_profile": decision.observation.profile,
                    "prompt_hash": decision.observation.content_hash,
                    "evaluation": evaluation,
                },
            )
            payload = {"input_ids": ids, "sampling_params": dict(sampling_params), "return_logprob": True}
            if evaluation and settings.get("fixed_eval_sampling_seed") is not None:
                # Stable across checkpoint evaluations; independent across scenario,
                # attempt and assistant turn. This does not claim bitwise kernels.
                seed_key = (
                    f"{settings['fixed_eval_sampling_seed']}:{spec.group_key}:{sample.index}:{len(turns)}"
                )
                payload["sampling_params"]["sampling_seed"] = int.from_bytes(
                    hashlib.sha256(seed_key.encode()).digest()[:4], "little"
                ) % (2**31)
            if images:
                payload["image_data"] = list(decision.observation.images)
                if settings.get("multimodal_request_format") == "text":
                    # Newer SGLang processors expand image placeholders themselves.
                    # Retain locally encoded IDs and verify the server token count.
                    payload.pop("input_ids")
                    payload["text"] = prompt
            try:
                output = await asyncio.wait_for(
                    post(
                        get_model_url(args, "policy"),
                        payload,
                        headers={"X-SMG-Routing-Key": env.episode_id},
                        max_retries=1,
                    ),
                    timeout=settings.get("inference_timeout", 120),
                )
            except asyncio.TimeoutError as exc:
                failure = {
                    "phase": "inference",
                    "episode_id": env.episode_id,
                    "task": spec.task_id,
                    "decision_id": decision.decision_id,
                    "completed_turns": len(turns),
                    "timeout": settings.get("inference_timeout", 120),
                }
                (env.directory / "failure.json").write_text(json.dumps(failure) + "\n")
                raise TimeoutError(f"Policy inference timed out: {failure}") from exc
            apply_completion(turn, output)
            turns.append(turn)
            decision = await env.step(Action(env.episode_id, decision.decision_id, turn.response))
        if not turns or not decision.eligible:
            raise RuntimeError("episode has no eligible completed trajectory")
        if len({v for t in turns for v in t.weight_versions}) > 1:
            raise RuntimeError("policy weights changed inside one on-policy episode")
        for turn in turns:
            turn.reward = decision.reward
            turn.metadata.update(
                num_turns=len(turns),
                reward_version=decision.reward_version,
                reward_components=decision.components,
                artifacts=decision.artifacts,
                outcome=decision.outcome,
            )
        audit = [
            {
                "tokens": t.tokens,
                "response_length": t.response_length,
                "rollout_id": t.rollout_id,
                "rollout_log_probs": t.rollout_log_probs,
                "loss_mask": t.loss_mask,
                "reward": t.reward,
                "weight_versions": t.weight_versions,
                "metadata": t.metadata,
            }
            for t in turns
        ]
        (env.directory / "training_audit.json").write_text(json.dumps(audit) + "\n")
        return turns
    finally:
        await env.close()
