"""Native ScreenSim v2 assistant adapter; initial deterministic-human profile."""

import base64
import json
import random
import re
from contextlib import nullcontext
from pathlib import Path

from ..protocol import EpisodeResult, Observation
from ..worker import TransportFailure
from .screensim_rewards import VERSIONS, score


class ScriptedDialogueHuman:
    """Test human: native scripted hands; accept only native-verified corrections.

    Privileged engine_hint stays inside this environment human, never the policy.
    """

    def turn(self, *, engine_hint="unspotted", mistakes=(), **kwargs):
        correct = engine_hint == "correct"
        about = mistakes[0].get("kind", "") if correct and mistakes else ""
        return {
            "utterance": "",
            "move": "accept" if correct else "ignore",
            "assistant_error_call": "correct" if correct else "none",
            "call_about": about,
            "close_conversation": True,
            "plan_update": {"op": "drop", "actions": []},
        }


def run_native(spec, client=None, control=None):
    config = dict(spec.config)
    human = config.pop("human", "scripted")
    human_model = config.pop("human_model", None)
    observation = config.pop("observation", "frames")
    persona_name = config.pop("persona", "baseline")
    episode_index = config.pop("episode_index", 0)
    k_frames = config.pop("k_frames", 2)
    max_turns = config.pop("max_turns", 500)
    reward_version = config.pop("reward_version", "screensim_f1_v1")
    if config:
        raise ValueError(f"unknown ScreenSim configuration keys: {sorted(config)}")
    if human not in ("scripted", "gemini"):
        raise ValueError("ScreenSim human must be scripted or gemini")
    if human == "scripted" and human_model is not None:
        raise ValueError("human_model is only meaningful for the gemini human")
    if observation not in ("frames", "relational") or reward_version not in VERSIONS:
        raise ValueError("unsupported ScreenSim observation/reward profile")
    if human == "gemini" and not human_model:
        raise ValueError("set human_model explicitly for the Gemini human")
    if control not in (None, "silent", "oracle") or (control is None and client is None):
        raise ValueError("provide an assistant client or a silent/oracle control")
    if k_frames < 1 or max_turns < 1:
        raise ValueError("k_frames and max_turns must be positive")
    random.seed(spec.seed)
    from screensim.interact.agents import AssistantV2, PlanHuman, make_client
    from screensim.interact.composite import design_composite_episodes
    from screensim.interact.composite_run_v2 import OracleV2, SilentV2, run_composite_v2
    from screensim.interact.manual import manual_context
    from screensim.interact.personas import PERSONAS
    from screensim.render.capture import Capturer
    from screensim.tasks import by_id

    task = by_id(spec.task_id)
    ir, episodes = design_composite_episodes(task, per_task=3)
    if not 0 <= episode_index < len(episodes):
        raise ValueError(f"no certified episode {episode_index} for {spec.task_id}")
    episode = episodes[episode_index]
    if not episode.ok:
        raise ValueError("uncertified ScreenSim composite")
    persona = PERSONAS[persona_name]
    if control == "silent":
        assistant = SilentV2()
    elif control == "oracle":
        assistant = OracleV2()
    else:
        assistant = AssistantV2(
            persona,
            client,
            use_relational=observation == "relational",
            task_desc=task.instruction,
            manual=manual_context(task.id),
        )
    if human == "gemini":
        person = PlanHuman(persona, task.instruction, make_client(human_model))
        human_mode = "free"
        grader = "person"
        adapter_profile = f"plan_human_v3:{human_model}"
    else:
        person = ScriptedDialogueHuman()
        human_mode = "scripted"
        grader = "engine"
        adapter_profile = "scripted_human_v1"
    with Capturer(scale=1.0) if observation == "frames" else nullcontext() as cap:

        def capture(device):
            # Native ScreenSim skips failed screenshots. Do not train on stale frames.
            try:
                return cap.snap(device)
            except Exception as exc:
                raise TransportFailure("ScreenSim frame capture failed") from exc

        report = run_composite_v2(
            episode,
            ir,
            persona,
            assistant,
            person,
            frame_fn=capture if cap else None,
            k_frames=k_frames,
            # sv1 suppresses the relational map even if requested by AssistantV2.
            interface_version="sv2" if observation == "relational" else "sv1",
            max_turns=max_turns,
            contestant=control or "external-policy",
            human_mode=human_mode,
            grader=grader,
        )
    report.pop("_film", None)
    report["observation"] = observation
    report["adapter_profile"] = adapter_profile
    report["human_model"] = human_model if human == "gemini" else None
    report["reward_version"] = reward_version
    return report


class ScreenSimAdapter:
    def run(self, spec, session):
        class Client:
            calls = 0
            empty = 0
            failures = 0

            def text(self, prompt, images=None, **kwargs):
                self.calls += 1
                match = re.search(r"CURRENT TIME \(tick (\d+)\)", prompt)
                encoded = tuple(
                    "data:image/png;base64," + base64.b64encode(png).decode() for png in (images or [])
                )
                return session.request(
                    Observation("", prompt, encoded, spec.config.get("observation", "frames")),
                    tick=int(match.group(1)) if match else None,
                    time_unit="screensim_tick",
                    action_schema="screensim_native_v2",
                )

        report = run_native(spec, Client())
        path = Path("report.json").resolve()
        path.write_text(json.dumps(report, indent=2, default=str) + "\n")
        if report["call_health"]["human"]["failures"]:
            raise RuntimeError("ScreenSim human model calls failed")
        version = report["reward_version"]
        reward = score(report, version)
        components = {
            k: report[k]
            for k in (
                "f1",
                "recall",
                "precision",
                "dt",
                "success",
                "cc",
                "false_flags",
                "n_fired",
                "n_designed",
                "n_polls",
            )
        }
        components.update(
            success_lenient=report["success_lenient"],
            goal_ok=report["goal_ok"],
            final_tick=report["final_tick"],
        )
        return EpisodeResult(
            session.episode_id,
            "goal_met" if report["goal_ok"] else "goal_unmet",
            True,
            False,
            True,
            reward,
            version,
            components,
            {"native_report": str(path)},
        )
