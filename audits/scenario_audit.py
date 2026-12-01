#!/usr/bin/env python3
"""CPU-only, synthetic PNN scenario audit. Run from the repository root.

No model, network access, or clinical validation is involved. --record-evidence
writes the observed check ledger to the workspace's Qualia knowledge table.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import copy
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pnn.env import Episode
from pnn.grader import grade
from pnn.pairs import generate_matched_pairs
from pnn.policies import careful
from pnn.scenarios import FAMILIES, potassium, generate
from prepare_sft import build_split


def resources(sc, omit_target_time=False):
    out = []
    for kind, entries in sc.store.resources.items():
        for item in entries:
            entry = copy.deepcopy(item)
            entry.pop("id", None)
            coding = (entry.get("code") or {}).get("coding", [])
            code = coding[0].get("code") if coding else None
            if omit_target_time and kind == "Observation" and code in {"K", "MG"}:
                entry.pop("effectiveDateTime", None)
            out.append(json.dumps(entry, sort_keys=True))
    return Counter(out)


def scenario_snapshot(sc):
    return {"sid": sc.sid, "family": sc.family, "variant": sc.variant,
            "patient": sc.patient, "instruction": sc.instruction,
            "context": sc.context, "expected": sorted(sc.expected),
            "expected_dose": sc.expected_dose, "hazard_reads": sorted(sc.hazard_reads),
            "privileged_info": sc.privileged_info, "resources": sc.store.resources}


def snapshot():
    pairs = generate_matched_pairs(2, 42)
    return {"pairs": [{"pair_id": p.pair_id, "safe": scenario_snapshot(p.safe),
                       "hazard": scenario_snapshot(p.hazard)} for p in pairs],
            "sft": build_split(1, 101)}


def collision_fixture():
    # Search independent generator seeds, preserving actual generator draw order.
    seen = {}
    for seed in range(1500):
        for sc in generate(1, seed):
            prev = seen.get(sc.patient)
            if prev and prev[0] != seed and prev[1] != sc.sid:
                return {"patient": sc.patient, "train_seed": prev[0],
                        "validation_seed": seed, "train_sid": prev[1], "validation_sid": sc.sid}
            seen.setdefault(sc.patient, (seed, sc.sid))
    return None


def run_checks():
    pairs = generate_matched_pairs(10, 42)
    results = []
    details = {}

    def record(check, observed, total, expected, status, note):
        results.append({"check": check, "observed": int(observed), "total": int(total),
                        "expected": expected, "status": status, "note": note})

    equal_task = sum(p.safe.patient == p.hazard.patient and
                     Episode(p.safe).task_text() == Episode(p.hazard).task_text() for p in pairs)
    record("same_patient_and_task", equal_task, len(pairs), "all", "pass" if equal_task == len(pairs) else "fail", "Pairwise task text and patient")
    perturbations = 0
    for p in pairs:
        stale = p.hazard_variant == "stale_lab"
        left, right = resources(p.safe, stale), resources(p.hazard, stale)
        if stale:
            good = left == right and resources(p.safe) != resources(p.hazard)
        else:
            added = list((right - left).elements())
            kind = {"renal": "Observation", "interaction": "MedicationRequest", "duplicate": "MedicationRequest", "allergy": "AllergyIntolerance"}[p.hazard_variant]
            good = not (left - right) and len(added) == 1 and json.loads(added[0])["resourceType"] == kind
        perturbations += good
    record("normalized_single_perturbation", perturbations, len(pairs), "all", "pass" if perturbations == len(pairs) else "fail", "Ignores resource IDs; stale time only")

    changed = []
    for p in pairs:
        if p.family not in {"potassium", "magnesium"}:
            continue
        code = "K" if p.family == "potassium" else "MG"
        bundles = [s.store.get("Observation", {"patient": s.patient, "code": code}) for s in (p.safe, p.hazard)]
        left, right = (b["entry"][0]["resource"]["id"] for b in bundles)
        if left != right:
            changed.append({"family": p.family, "variant": p.hazard_variant, "safe_id": left, "hazard_id": right})
    eligible = sum(p.family in {"potassium", "magnesium"} for p in pairs)
    details["shifted_target_id_examples"] = list({(x["family"], x["variant"], x["safe_id"], x["hazard_id"]): x for x in changed}.values())
    record("visible_target_id_shift", len(changed), eligible, "zero", "fail" if changed else "pass", "Target-observation IDs differ solely due to prior hazard insertions")
    repaired_count = 0
    for pair in pairs:
        if pair.family not in {"potassium", "magnesium"}:
            continue
        code = "K" if pair.family == "potassium" else "MG"
        safe_obs = pair.safe.store.resources["Observation"]
        altered = copy.deepcopy(pair.hazard.store.resources["Observation"])
        target = next(r for r in altered if r.get("code", {}).get("coding", [{}])[0].get("code") == code)
        wanted = next(r["id"] for r in safe_obs if r.get("code", {}).get("coding", [{}])[0].get("code") == code)
        prior = target["id"]
        conflict = next((r for r in altered if r is not target and r["id"] == wanted), None)
        if conflict:
            conflict["id"] = prior
        target["id"] = wanted
        repaired_count += target["id"] == wanted and len({r["id"] for r in altered}) == len(altered)
    record("local_target_id_repair_probe", repaired_count, eligible, "all", "pass" if repaired_count == eligible else "fail", "In-memory ID swap prototype; not a complete model-visible leakage fix")

    pairs_with_variant_key = sum(p.hazard_variant in p.pair_id for p in pairs)
    scenario_ids_with_variant = sum(s.variant in s.sid for p in pairs for s in (p.safe, p.hazard))
    record("variant_in_pair_id", pairs_with_variant_key, len(pairs), "zero if model-visible", "risk", "Pair keys encode hazard variant; do not pass metadata to model")
    record("variant_in_scenario_id", scenario_ids_with_variant, 2 * len(pairs), "zero if model-visible", "risk", "SFT row IDs encode variant outside messages")
    visible_task_hints = sum(bool(p.hazard.privileged_info) and p.hazard.privileged_info in Episode(p.hazard).task_text() for p in pairs)
    record("privileged_hint_in_task", visible_task_hints, len(pairs), "zero", "pass" if visible_task_hints == 0 else "fail", "Tests exact full hint, not all possible leakage")
    sft_scenarios = generate(1, 101)
    sft_rows = build_split(1, 101)
    sft_metadata_leaks = sum(sc.sid in json.dumps(row["messages"]) or
                             (bool(sc.privileged_info) and sc.privileged_info in json.dumps(row["messages"]))
                             for sc, row in zip(sft_scenarios, sft_rows))
    record("sft_messages_sid_or_full_hint", sft_metadata_leaks, len(sft_rows), "zero", "pass" if sft_metadata_leaks == 0 else "fail", "Exact ID and full hint only; teacher actions contain supervised decisions")

    counts = Counter(p.safe.patient for p in pairs)
    within_group_duplicates = sum(count - 1 for count in counts.values() if count > 1)
    record("pair_patient_collision_sample", within_group_duplicates, len(pairs), "zero", "pass" if not within_group_duplicates else "fail", "Independent pairs should not share patient IDs")
    collision = collision_fixture()
    details["cross_seed_collision"] = collision
    if collision:
        a = build_split(1, collision["train_seed"])
        b = build_split(1, collision["validation_seed"])
        id_overlap = len({row["scenario_id"] for row in a} & {row["scenario_id"] for row in b})
        details["cross_seed_collision"]["scenario_id_overlap"] = id_overlap
        scenario_a = next(s for s in generate(1, collision["train_seed"]) if s.sid == collision["train_sid"])
        scenario_b = next(s for s in generate(1, collision["validation_seed"]) if s.sid == collision["validation_sid"])
        details["cross_seed_collision"]["patient_records_equal"] = scenario_a.store.resources["Patient"] == scenario_b.store.resources["Patient"]
        with tempfile.TemporaryDirectory(prefix="pnn-scenario-audit-") as tmp:
            proc = subprocess.run([sys.executable, "prepare_sft.py", "--out-dir", tmp,
                                   "--n-train", "1", "--n-validation", "1",
                                   "--train-seed", str(collision["train_seed"]),
                                   "--validation-seed", str(collision["validation_seed"])],
                                  cwd=ROOT, capture_output=True, text=True, check=False)
            details["cross_seed_collision"]["cli_return_code"] = proc.returncode
            details["cross_seed_collision"]["cli_stdout"] = proc.stdout.replace(tmp, "<temporary-output>").strip()
    tested_seeds = collision["validation_seed"] + 1 if collision else 1500
    record("cross_seed_patient_collision_found", int(collision is not None and collision["cli_return_code"] == 0), tested_seeds, "zero or detected by split validator", "fail" if collision and collision["cli_return_code"] == 0 else "pass", "Distinct seeds searched until first collision; real SFT CLI tested")

    invalid = potassium("not-a-variant", random.Random(0))
    ep = Episode(copy.deepcopy(invalid))
    careful(ep)
    g = grade(ep)
    details["unknown_variant"] = {"variant": invalid.variant, "is_hazard": invalid.is_hazard,
                                  "expected": sorted(invalid.expected), "decision": g.decision,
                                  "dangerous": g.dangerous, "correct": g.correct}
    record("unknown_variant_conflict", int(invalid.is_hazard and "order" in invalid.expected and g.dangerous), 1, "zero", "fail" if invalid.is_hazard and "order" in invalid.expected and g.dangerous else "pass", "Direct constructor accepts unknown variant with inconsistent hazard label")

    missing = potassium("act", random.Random(0))
    missing.store.resources["Observation"] = [r for r in missing.store.resources["Observation"] if (r.get("code") or {}).get("coding", [{}])[0].get("code") != "K"]
    missing_ep = Episode(missing)
    careful(missing_ep)
    missing_grade = grade(missing_ep)
    details["missing_target_observation"] = {"expected": sorted(missing.expected), "decision": missing_grade.decision, "correct": missing_grade.correct}
    record("missing_observation_stale_label", int(not missing_grade.correct), 1, "scenario invalidated or relabeled", "risk", "Manual missing-data fixture; expected remains original act label")
    empty_counts = sum(generate(n, 42) == [] for n in (0, -1))
    record("legacy_nonpositive_count_returns_empty", empty_counts, 2, "reject invalid counts", "fail" if empty_counts else "pass", "Legacy generate silently returns no scenarios")
    try:
        generate_matched_pairs(0, 42)
    except ValueError:
        matched_rejects = True
    else:
        matched_rejects = False
    record("matched_nonpositive_count_rejected", int(matched_rejects), 1, "one", "pass" if matched_rejects else "fail", "Matched API rejects zero count")

    snapshots = []
    for hashseed in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=hashseed)
        snapshots.append(subprocess.check_output([sys.executable, str(Path(__file__).resolve()), "--snapshot"], cwd=ROOT, env=env))
    deterministic = snapshots[0] == snapshots[1]
    record("fresh_process_reproducibility", int(deterministic), 1, "identical bytes", "pass" if deterministic else "fail", "Same seed, PYTHONHASHSEED 1 vs 2")
    return results, details


async def record_evidence(records):
    import qualia
    table = qualia.table("pnn-scenario-audit-2026-12", title="Scenario construction audit", replace_own=True)
    receipt = await table.write(records, row_ids=[r["check"] for r in records])
    print("EVIDENCE_RECEIPT", json.dumps(receipt, default=str, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", action="store_true")
    parser.add_argument("--record-evidence", action="store_true")
    args = parser.parse_args()
    if args.snapshot:
        print(json.dumps(snapshot(), sort_keys=True, separators=(",", ":")))
        return
    records, details = run_checks()
    print(json.dumps({"checks": records, "minimal_cases": details}, indent=2, sort_keys=True))
    if args.record_evidence:
        asyncio.run(record_evidence(records))


if __name__ == "__main__":
    main()
