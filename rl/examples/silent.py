"""Run the two scripted examples without a renderer, model, or trainer."""

import asyncio
import json
from pathlib import Path

from interact_env import Action, Decision, Environment, EpisodeSpec


async def rollout(spec):
    env = Environment(spec, "interact-runs/episodes")
    try:
        message = await env.reset()
        turns = 0
        while isinstance(message, Decision):
            # A policy would receive only message.observation here.
            action = Action(message.episode_id, message.decision_id, '{"text":"","flag":null}')
            message = await env.step(action)
            turns += 1
        print(spec.engine, turns, message.outcome, message.reward_version, message.reward, env.directory)
    finally:
        await env.close()


async def main():
    rows = Path(__file__).with_name("tasks.jsonl").read_text().splitlines()
    specs = [EpisodeSpec(**json.loads(row)["metadata"]["episode"]) for row in rows]
    await asyncio.gather(*(rollout(spec) for spec in specs))


if __name__ == "__main__":
    asyncio.run(main())
