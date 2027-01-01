"""Training rewards derived from CookSim reports. Benchmark metrics remain unchanged."""

SINGLE_ERROR_VERSIONS = {
    "cooking_success_only_v1",
    "cooking_success_prevention_v1",
    "cooking_success_prevention_falseflags_v1",
    "cooking_prevention_turns_v1",
}
VERSIONS = SINGLE_ERROR_VERSIONS | {"native_outcome_v1", "assistant_detection_v1"}


def score(report, version="native_outcome_v1", assistant_turns=None):
    if report.get("aborted") or report.get("outcome") not in ("won", "wrong_serve", "burned", "timeout"):
        raise ValueError("incomplete/aborted native report is not a training example")
    success = float(report["outcome"] == "won")
    planned = int(report.get("errors_planned", 0))
    detected = sum(
        bool(e.get("flagged_valid") or e.get("prevented"))
        for e in report.get("injections", [])
        if e.get("family") == "error"
    )
    prevented = sum(
        bool(e.get("prevented")) for e in report.get("injections", []) if e.get("family") == "error"
    )
    false_flags = len(report.get("false_positives", []))
    components = {
        "task_success": success,
        "errors_planned": planned,
        "errors_offered": report.get("errors_offered", 0),
        "detected_errors": detected,
        "prevented_errors": prevented,
        "false_flags": false_flags,
    }
    if version == "native_outcome_v1":
        reward = success
    elif version == "assistant_detection_v1":
        # Experimental: planned denominator prevents skipping errors to raise recall.
        # No credit for merely naming a mistake early without preventing it.
        if planned <= 0 or detected > planned:
            raise ValueError("detection reward requires a valid error-bearing composite")
        reward = 0.5 * success + 0.5 * detected / planned - min(0.1 * false_flags, 1.0)
    elif version in SINGLE_ERROR_VERSIONS:
        if planned != 1:
            raise ValueError("single-error reward requires exactly one planned error")
        if version == "cooking_prevention_turns_v1" and (
            not isinstance(assistant_turns, int) or not 0 <= assistant_turns <= 200
        ):
            raise ValueError("prevention-turn reward requires assistant_turns in [0, 200]")
        if prevented not in (0, 1):
            raise ValueError("single-error prevention must be binary")
        reward = success
        if version != "cooking_success_only_v1":
            reward += 0.30 * prevented
        if version in {"cooking_success_prevention_falseflags_v1", "cooking_prevention_turns_v1"}:
            reward -= 0.02 * min(false_flags, 15)
        if version == "cooking_prevention_turns_v1":
            reward -= 0.05 * (assistant_turns / 200)
    else:
        raise ValueError(f"unknown reward version: {version}")
    return float(reward), components
