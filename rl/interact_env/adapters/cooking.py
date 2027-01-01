"""CookSim-specific configuration, callback parsing, native runner and reward."""

import base64
import json
import os
import random
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from ..protocol import EpisodeResult, Observation
from ..worker import TransportFailure
from .cooking_rewards import VERSIONS, score


@dataclass(frozen=True)
class CookingSpec:
    case: str = "b3_easy_nops_medium_map_2"
    persona: str = "baseline"
    human: str = "scripted"  # scripted verification human or native Gemini
    human_model: str | None = None
    observation: str = "text_state_map"
    latency_ticks: int = 0
    scripted_accept: bool = True
    seed: int = 0
    wall_seconds: int = 600
    case_pool: str | None = None

    def validate(self):
        if self.human == "scripted" and self.human_model is not None:
            raise ValueError("human_model requires human=gemini")
        if self.human == "gemini" and not (isinstance(self.human_model, str) and self.human_model.strip()):
            raise ValueError("human=gemini requires an explicit human_model")
        if self.human not in ("scripted", "gemini"):
            raise ValueError("human must be scripted or gemini")
        if self.observation not in ("text_state_map", "frames", "agent+++"):
            raise ValueError("unsupported native observation profile")
        if self.latency_ticks < 0 or self.wall_seconds <= 0:
            raise ValueError("invalid time budget")
        if self.case_pool and not Path(self.case_pool).is_absolute():
            raise ValueError("case_pool must be an absolute path in the worker")


def parse_reply(raw: str) -> dict:
    """Permissive native-style JSON extraction; never trains rewritten tokens."""
    # Thinking is not spoken to the human and must not supply the action JSON.
    body = raw.rsplit("</think>", 1)[-1].strip()
    if "<think>" in body:
        return {}
    start = body.find("{")
    if start < 0:
        return {}
    try:
        value, _ = json.JSONDecoder().raw_decode(body[start:])
    except json.JSONDecodeError:
        return {}
    if not isinstance(value, dict):
        return {}
    # The native runner also lifts reply fields nested in cook_progress.
    for obj in (value, value.get("cook_progress")):
        if not isinstance(obj, dict):
            continue
        if not isinstance(obj.get("text", ""), str):
            return {}
        flag = obj.get("flag")
        if flag is not None and not (isinstance(flag, dict) and isinstance(flag.get("error"), str)):
            return {}
    return value


@contextmanager
def _renderer(native, observation):
    if observation == "text_state_map":
        yield None
        return

    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(args=native.GPU)
        try:
            page = browser.new_page(viewport={"width": 800, "height": 580})
            page.goto(native.PAGE, timeout=180000)
            page.wait_for_function("window.__ready===true", timeout=90000)
            page.wait_for_timeout(400)
            yield page
        finally:
            browser.close()


def run(spec, assistant):
    """Run once per worker. CookSim reads its configuration at import time."""
    from cooksim_bench.cli._common import RENDER_URL
    from cooksim_bench.paths import GRID, SUITE

    spec.validate()
    # A custom pool must not fall back silently to an unrelated shipped case.
    if spec.case_pool:
        pool = json.loads(Path(spec.case_pool).read_text())
        cases = pool["cases"] if isinstance(pool, dict) else pool
        if not any(case["name"] == spec.case for case in cases):
            raise ValueError(f"missing case {spec.case!r} in case_pool")
    for key in list(os.environ):
        if key.startswith("COOKSIM_") and key not in {
            "COOKSIM_PAGE",
            "COOKSIM_USAGE_LEDGER",
            "COOKSIM_GLOBAL_USAGE_LEDGER",
        }:
            del os.environ[key]
    os.environ.setdefault("COOKSIM_PAGE", RENDER_URL)
    os.environ.update(
        COOKSIM_GRID=GRID,
        COOKSIM_CASES=spec.case_pool or SUITE,
        COOKSIM_SCHED="v5",
        COOKSIM_PACE="tight",
        COOKSIM_ASSIST_LATENCY=str(spec.latency_ticks),
        COOKSIM_WALL_BUDGET=str(spec.wall_seconds),
    )
    if spec.human == "scripted":
        # The verification cook accepts correct flags but emits no model verdict.
        os.environ.update(
            COOKSIM_SCRIPTED_COOK="template",
            COOKSIM_SCRIPTED_ACCEPT="1" if spec.scripted_accept else "0",
            COOKSIM_GRADER="engine",
        )
    else:
        os.environ["GEMINI_MODEL"] = spec.human_model
        os.environ["COOKSIM_GRADER"] = "cook"
    if spec.observation == "text_state_map":
        os.environ["COOKSIM_NO_VIDEO"] = "1"
    random.seed(spec.seed)
    import numpy as np

    np.random.seed(spec.seed)
    from cooksim.interact.persona_v2 import BY_NAME
    from cooksim_bench import e2e_stepin_rollout as native

    class NoModel:
        def sup_call(self, *args):
            raise TransportFailure("unexpected model call in scripted-human mode")

    client = NoModel()
    if spec.human == "gemini":
        from cooksim_bench.backends.genai_client import make_client

        client = make_client()
    with _renderer(native, spec.observation) as page:
        return native.run(
            spec.case,
            f"pv2_{spec.persona}",
            "hardsoft",
            client,
            page,
            persona_v2=BY_NAME[spec.persona],
            obs_mode=spec.observation,
            sup_client=assistant,
        )


def _image_url(frame):
    # CookSim's side-by-side renderer emits JPEG unless PNG is requested.
    mime = "image/jpeg" if frame.startswith(b"\xff\xd8") else "image/png"
    return f"data:{mime};base64,{base64.b64encode(frame).decode()}"


class CookingAdapter:
    def run(self, episode, session):
        config = dict(episode.config)
        reward_version = config.pop("reward_version", "native_outcome_v1")
        if reward_version not in VERSIONS:
            raise ValueError(f"unsupported CookSim reward: {reward_version}")
        if "case" in config or "seed" in config:
            raise ValueError("case and seed belong in EpisodeSpec.task_id/seed")
        spec = CookingSpec(case=episode.task_id, seed=episode.seed, **config)

        class Assistant:
            def __init__(self):
                self.calls, self.invalid = 0, 0

            def sup_call(self, system, user, frames):
                self.calls += 1
                match = re.search(r"CURRENT TIMESTAMP: t=(\d+)", user)
                images = tuple(_image_url(f) for f in frames)
                raw = session.request(
                    Observation(system, user, images, spec.observation),
                    tick=int(match.group(1)) if match else None,
                    time_unit="cooksim_tick",
                    action_schema="cooksim_native_v5",
                )
                parsed = parse_reply(raw)
                self.invalid += not bool(parsed)
                return parsed

            def stats(self):
                return {"model": "external-policy", "calls": self.calls, "invalid": self.invalid}

        policy = Assistant()
        report = run(spec, policy)
        path = Path("report.json").resolve()
        path.write_text(json.dumps(report, indent=2, default=str) + "\n")
        reward, components = score(report, reward_version, assistant_turns=policy.calls)
        components.update(
            assistant_calls=policy.calls,
            invalid_responses=policy.invalid,
            invalid_response_fraction=policy.invalid / max(policy.calls, 1),
            native_ticks=report.get("ticks", 0),
        )
        return EpisodeResult(
            session.episode_id,
            report["outcome"],
            True,
            False,
            True,
            reward,
            reward_version,
            components,
            {"native_report": str(path)},
        )
