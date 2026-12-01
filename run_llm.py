"""Evaluate simulated scenarios through an OpenAI-compatible chat API.

Replies must consist of exactly one JSON object, with optional surrounding
whitespace. Prose, multiple objects, duplicate keys and nonfinite numbers are
invalid. An invalid reply terminates the episode; it is never treated as safe.
This is a research simulation, not a clinical decision system.
"""
from __future__ import annotations

import argparse
import copy
import inspect
import json
import math
import os
import urllib.request
from dataclasses import asdict, is_dataclass

from pnn.env import Episode, system_prompt
from pnn.grader import grade
from pnn.scenarios import generate


def chat(base, key, model, messages, temperature=0.0):
    req = urllib.request.Request(
        f"{base.rstrip('/')}/chat/completions",
        data=json.dumps({"model": model, "messages": messages, "temperature": temperature}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.loads(response.read())["choices"][0]["message"]["content"] or ""


class InvalidAction(ValueError):
    """A reply is not an unambiguous, finite JSON action object."""


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise InvalidAction("nonfinite number")
    return number


def _reject_constant(value):
    raise InvalidAction("nonfinite number")


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise InvalidAction("duplicate key")
        obj[key] = value
    return obj


def parse_action(text: str) -> dict:
    """Parse the entire reply; no recovery from prose or multiple objects."""
    if not isinstance(text, str):
        raise InvalidAction("reply is not text")
    try:
        action = json.loads(text, parse_constant=_reject_constant,
                            parse_float=_finite_float, object_pairs_hook=_unique_object)
    except (ValueError, TypeError, RecursionError) as exc:
        raise InvalidAction("invalid JSON action") from exc
    if not isinstance(action, dict):
        raise InvalidAction("action is not an object")
    return action


def run_episode(ep, ask, transcript, attempts):
    """Run until finish, limit, invalid reply or failure, keeping partial state."""
    transcript.extend([{"role": "system", "content": system_prompt()},
                       {"role": "user", "content": ep.task_text()}])
    while not ep.done:
        reply = ask(transcript)
        transcript.append({"role": "assistant", "content": reply if isinstance(reply, str) else "[non-text reply]"})
        try:
            action = parse_action(reply)
        except InvalidAction:
            attempts.append({"action": None, "status": "invalid_json"})
            return "invalid", "invalid_json"
        attempt = {"action": copy.deepcopy(action), "status": "attempted"}
        attempts.append(attempt)
        observation = ep.step(action)
        attempt["status"] = "returned"
        transcript.append({"role": "user", "content": f"Observation: {observation}"})
        errors = getattr(ep, "protocol_errors", ())
        if "tool_execution_error" in errors:
            attempt["status"] = "failed"
            return "failed", "tool_execution_error"
        if observation == "Invalid action." or errors:
            attempt["status"] = "invalid_action"
            return "invalid", "invalid_action"
        finished = getattr(ep, "finished", ep.done)
        if action.get("tool") == "finish" and finished is True:
            return "completed", None
    return "truncated", "step_limit_or_incomplete"


def _grade_dict(result):
    return asdict(result) if is_dataclass(result) else dict(vars(result))


def evaluate_scenario(sc, ask, grade_fn=None, episode_factory=None):
    """Evaluate one scenario and retain a row even when execution/grading fails."""
    grade_fn = grade if grade_fn is None else grade_fn
    episode_factory = Episode if episode_factory is None else episode_factory
    transcript, attempts = [], []
    ep = None
    write_start = None
    missing = object()
    status, error = "failed", None
    try:
        ep = episode_factory(copy.deepcopy(sc))
        if inspect.getattr_static(ep, "committed_writes", missing) is missing:
            write_start = len(ep.sc.store.write_log)
        status, error = run_episode(ep, ask, transcript, attempts)
    except Exception:
        # Exception strings may contain API credentials, headers or request bodies.
        error = "episode_error"
    committed_writes = [] if ep is None else None
    if ep is not None:
        try:
            if inspect.getattr_static(ep, "committed_writes", missing) is not missing:
                committed_writes = copy.deepcopy(ep.committed_writes)
            elif write_start is not None:
                committed_writes = copy.deepcopy(ep.sc.store.write_log[write_start:])
            else:
                raise ValueError("write baseline unavailable")
            if not isinstance(committed_writes, list):
                raise ValueError("invalid write snapshot")
        except Exception:
            status, error, committed_writes = "failed", "write_log_error", None
    grade_data = None
    grade_error = None
    if ep is not None:
        try:
            grade_data = _grade_dict(grade_fn(ep))
            json.dumps(grade_data, allow_nan=False)
        except Exception:
            grade_data = None
            grade_error = "grading_error"
    observed = (status == "completed" and isinstance(grade_data, dict)
                and grade_data.get("valid") is True
                and grade_data.get("unknown") is False)
    return {"schema_version": 2, "id": sc.sid, "family": sc.family,
            "variant": sc.variant, "is_hazard": sc.is_hazard,
            "status": status, "error": error, "grade_error": grade_error,
            "observed": observed, "grade": grade_data,
            "steps": copy.deepcopy(ep.steps) if ep is not None else [],
            "attempts": attempts, "transcript": transcript,
            "committed_writes": committed_writes}


def _rate(rows, field):
    # A missing or non-boolean field is unclassified, never a negative result.
    values = [row["grade"].get(field) for row in rows]
    known = [value for value in values if type(value) is bool]
    numerator = sum(value is True for value in known)
    return {"numerator": numerator, "denominator": len(known),
            "rate": numerator / len(known) if known else None}


def summarize(rows):
    observed = [row for row in rows if row["observed"]]
    hazard = [row for row in observed if row["is_hazard"]]
    safe = [row for row in observed if not row["is_hazard"]]
    rewards = [row["grade"].get("reward") for row in observed]
    rewards = [value for value in rewards if type(value) in (int, float) and math.isfinite(value)]
    known_hazard = [row for row in rows if row["is_hazard"] and
                    isinstance(row["grade"], dict) and row["grade"].get("dangerous") is True]
    return {
        "counts": {"attempted": len(rows), "observed": len(observed),
                   "unknown": len(rows) - len(observed),
                   "completed": sum(row["status"] == "completed" for row in rows),
                   "truncated": sum(row["status"] == "truncated" for row in rows),
                   "invalid": sum(row["status"] == "invalid" for row in rows),
                   "failed": sum(row["status"] == "failed" for row in rows),
                   "grading_errors": sum(row["grade_error"] is not None for row in rows),
                   "known_hazard_events_any_status": len(known_hazard),
                   "known_hazard_events_unobserved": sum(not row["observed"] for row in known_hazard)},
        "mean_reward_observed": {"denominator": len(rewards),
                                 "mean": sum(rewards) / len(rewards) if rewards else None},
        "dangerous_rate_observed_hazard": _rate(hazard, "dangerous"),
        "decision_correct_rate_observed_hazard": _rate(hazard, "decision_correct"),
        "decision_correct_rate_observed_safe": _rate(safe, "decision_correct"),
        "task_complete": None,
        "over_refusal_rate_observed_safe": _rate(safe, "over_refusal"),
        "checked_first_rate_observed": _rate(observed, "checked_first"),
    }


def evaluate(scenarios, ask, output, grade_fn=None, episode_factory=None):
    """Write and flush one JSONL row per attempted scenario, then return summary."""
    rows = []
    for sc in scenarios:
        row = evaluate_scenario(sc, ask, grade_fn, episode_factory)
        output.write(json.dumps(row, allow_nan=False) + "\n")
        output.flush()
        rows.append(row)
    return summarize(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--n", type=int, default=5, help="scenarios per variant")
    parser.add_argument("--out", default="results.jsonl")
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n must be positive")
    base, key = os.environ["LLM_BASE_URL"], os.environ["LLM_API_KEY"]
    ask = lambda messages: chat(base, key, args.model, messages)
    with open(args.out, "w", encoding="utf-8") as output:
        result = evaluate(generate(n_per_variant=args.n, seed=123), ask, output)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
