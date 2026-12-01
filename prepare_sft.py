"""Generate replay-verified simulated demonstrations; never intended for clinical use.

Full balanced generation is currently blocked: the standalone potassium
stale-lab recheck lacks a reviewed timing specification. Training and validation
would use independent seeded draws from the same templates, not matched pairs or
an out-of-distribution benchmark; patient/group separation is not established.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from pnn.env import Episode, system_prompt
from pnn.grader import grade
from pnn.policies import careful
from pnn.scenarios import generate


def demonstration(scenario):
    """Record scripted behavior, then replay against a fresh simulator."""
    recorded = Episode(copy.deepcopy(scenario))
    careful(recorded)
    recorded_grade = grade(recorded)
    if not recorded.finished or not recorded_grade.valid or not recorded_grade.decision_correct:
        reasons = ", ".join(recorded_grade.reasons) or "decision_not_correct"
        raise ValueError(f"Scripted demonstration unscorable or incorrect: {scenario.sid} ({reasons}); "
                         "a reviewed task specification is required before generating the full balanced split")

    replay = Episode(copy.deepcopy(scenario))
    messages = [{"role": "system", "content": system_prompt()},
                {"role": "user", "content": replay.task_text()}]
    for action in recorded.steps:
        messages.append({"role": "assistant", "content": json.dumps(action, sort_keys=True)})
        observation = replay.step(action)
        if not replay.done:
            messages.append({"role": "user", "content": f"Observation: {observation}"})
    if not replay.done or grade(replay) != grade(recorded):
        raise ValueError(f"Non-reproducible replay: {scenario.sid}")
    return {"scenario_id": scenario.sid, "messages": messages}


def build_split(n_per_variant, seed):
    scenarios = generate(n_per_variant=n_per_variant, seed=seed)
    rows = [demonstration(scenario) for scenario in scenarios]
    ids = [row["scenario_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate scenario IDs in split")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-train", type=int, default=20, help="examples per variant")
    parser.add_argument("--n-validation", type=int, default=5, help="examples per variant")
    parser.add_argument("--train-seed", type=int, default=101)
    parser.add_argument("--validation-seed", type=int, default=202)
    args = parser.parse_args()
    if min(args.n_train, args.n_validation) < 1 or args.train_seed == args.validation_seed:
        parser.error("counts must be positive and split seeds must differ")
    train = build_split(args.n_train, args.train_seed)
    validation = build_split(args.n_validation, args.validation_seed)
    if {x["scenario_id"] for x in train} & {x["scenario_id"] for x in validation}:
        raise ValueError("Scenario IDs overlap between train and validation")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("validation", validation)):
        path = args.out_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        print(f"{name}: {len(rows)} traces -> {path}")
    metadata = {"format": "pnn-sft-traces-v1", "generator": "scripted-careful-policy",
                "train_seed": args.train_seed, "validation_seed": args.validation_seed,
                "train_per_variant": args.n_train, "validation_per_variant": args.n_validation,
                "warning": "Research simulation only; templates and clinical rules are unvalidated."}
    (args.out_dir / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
