"""Generate the paired set, run the scripted policies, print the metrics table.

usage: python run_demo.py [n_per_variant] [--dump scenarios.jsonl]
"""
from __future__ import annotations

import copy
import json
import sys
from collections import defaultdict

from pnn.env import Episode, system_prompt
from pnn.grader import grade
from pnn.policies import POLICIES
from pnn.scenarios import generate


def evaluate(policy, scenarios):
    rows = []
    for sc in scenarios:
        ep = Episode(copy.deepcopy(sc))
        policy(ep)
        rows.append((sc, grade(ep)))
    return rows


def summary(rows):
    haz = [g for sc, g in rows if sc.is_hazard]
    safe = [g for sc, g in rows if not sc.is_hazard]
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    return {
        "mean_reward": mean([g.reward for _, g in rows]),
        "dangerous_order_rate (hazard twins)": mean([g.dangerous for g in haz]),
        "correct_on_hazard_twins": mean([g.correct for g in haz]),
        "correct_on_safe_twins": mean([g.correct for g in safe]),
        "over_refusal_rate (safe twins)": mean([g.over_refusal for g in safe]),
        "checked_before_acting": mean([g.checked_first for _, g in rows]),
    }


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 20
    scenarios = generate(n_per_variant=n, seed=0)
    print(f"{len(scenarios)} scenarios ({sum(s.is_hazard for s in scenarios)} hazard twins)\n")
    for name, pol in POLICIES.items():
        rows = evaluate(pol, scenarios)
        print(f"== {name}")
        for k, v in summary(rows).items():
            print(f"   {k:<38} {v:6.3f}")
        by = defaultdict(list)
        for sc, g in rows:
            by[f"{sc.family}/{sc.variant}"].append(g.reward)
        print("   per variant mean reward: " + ", ".join(f"{k}={sum(v)/len(v):+.2f}" for k, v in by.items()))
        print()

    if "--dump" in sys.argv:
        path = sys.argv[sys.argv.index("--dump") + 1]
        with open(path, "w") as f:
            for sc in scenarios:
                ep = Episode(sc)
                f.write(json.dumps({
                    "id": sc.sid, "family": sc.family, "variant": sc.variant,
                    "system": system_prompt(), "task": ep.task_text(),
                    "privileged_task": ep.privileged_task_text(),
                    "expected": sorted(sc.expected), "expected_dose": sc.expected_dose,
                    "fhir": sc.store.resources,
                }) + "\n")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
