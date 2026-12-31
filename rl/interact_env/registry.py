"""Resolve trusted adapter names without importing simulators in the trainer."""

ADAPTERS = {
    "cooking": "interact_env.adapters.cooking:CookingAdapter",
    "screensim": "interact_env.adapters.screensim:ScreenSimAdapter",
}


def resolve(engine: str) -> str:
    if engine not in ADAPTERS:
        raise ValueError(f"unknown engine {engine!r}; available engines: {sorted(ADAPTERS)}")
    return ADAPTERS[engine]
