"""Generate replay-verified matched simulations; never for clinical use.

Full balanced generation remains blocked by the unspecified standalone
potassium stale-lab recheck. Split validation does not establish clinical
validity or template-level separation.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from pnn.env import Episode, system_prompt
from pnn.grader import grade
from pnn.pairs import generate_matched_pairs
from pnn.policies import careful
from pnn.splits import GroupedPair, positive_count, validate_splits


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


def build_assignments(config):
    """Generate complete pairs per requested split and validate all together."""
    if not config:
        raise ValueError("At least one split is required")
    for name, (count, seed) in config.items():
        positive_count(count, f"{name} count")
        if type(seed) is not int:
            raise ValueError(f"{name} seed must be an integer")
    if len({seed for _, seed in config.values()}) != len(config):
        raise ValueError("Split seeds must differ")
    splits = {}
    for name, (count, seed) in config.items():
        pairs = generate_matched_pairs(n_per_variant=count, seed=seed)
        # The synthetic patient identifier is the grouping key. This cannot
        # detect the same real identity presented under different identifiers.
        splits[name] = [GroupedPair(pair, f"patient:{pair.safe.patient}") for pair in pairs]
    validate_splits(splits)
    return splits


def render_splits(splits):
    """Validate first; keep scenario/pair/group metadata out of trace rows."""
    validate_splits(splits)
    traces, membership = {}, {}
    for name, entries in splits.items():
        traces[name], membership[name] = [], []
        for entry in entries:
            pair = entry.pair
            for member, scenario in (("safe", pair.safe), ("hazard", pair.hazard)):
                row = demonstration(scenario)
                traces[name].append({"messages": row["messages"]})
                membership[name].append({"scenario_id": scenario.sid, "pair_id": pair.pair_id,
                                         "group_id": entry.group_id, "patient_id": scenario.patient,
                                         "member": member})
    return traces, membership


def build_split(n_per_variant, seed):
    """Build one matched split; cross-split isolation requires build_assignments."""
    splits = build_assignments({"train": (n_per_variant, seed)})
    traces, _ = render_splits(splits)
    return traces["train"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-train", type=int, default=20, help="pairs per hazard variant")
    parser.add_argument("--n-validation", type=int, default=5, help="pairs per hazard variant")
    parser.add_argument("--n-test", type=int, default=None, help="optional pairs per hazard variant")
    parser.add_argument("--train-seed", type=int, default=101)
    parser.add_argument("--validation-seed", type=int, default=202)
    parser.add_argument("--test-seed", type=int, default=303)
    args = parser.parse_args()
    config = {"train": (args.n_train, args.train_seed),
              "validation": (args.n_validation, args.validation_seed)}
    if args.n_test is not None:
        config["test"] = (args.n_test, args.test_seed)
    splits = build_assignments(config)
    traces, membership = render_splits(splits)
    # Materialize all content before touching the destination, including JSON
    # serialization errors, so failed validation/replay does not modify files.
    files = {f"{name}.jsonl": "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                                       for row in rows) for name, rows in traces.items()}
    metadata = {"format": "pnn-sft-traces-v2", "generator": "scripted-careful-policy",
                "splits": {name: {"pairs_per_hazard_variant": count, "seed": seed}
                           for name, (count, seed) in config.items()},
                "private_membership_file": "split-membership.json",
                "warning": "Research simulation only; templates and clinical rules are unvalidated."}
    files["manifest.json"] = json.dumps(metadata, indent=2) + "\n"
    files["split-membership.json"] = json.dumps(membership, indent=2, sort_keys=True) + "\n"
    if args.out_dir.exists() and (not args.out_dir.is_dir() or any(args.out_dir.iterdir())):
        raise ValueError("Output directory must be empty to prevent mixed or overwritten splits")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (args.out_dir / name).write_text(content, encoding="utf-8")
        print(f"wrote {args.out_dir / name}")


if __name__ == "__main__":
    main()
