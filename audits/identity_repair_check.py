#!/usr/bin/env python3
"""Run reproducible synthetic identity regressions; no model or clinical claims."""
import argparse
import asyncio
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pnn.pairs import generate_matched_pairs
from pnn.scenarios import FAMILIES
from tests.test_pair_identity_repair import (
    fixture_semantics,
    test_fresh_process_ids_are_deterministic,
    test_matched_posts_have_equal_unique_visible_ids,
    test_normalized_semantics_match_pre_repair_fixtures,
    test_shared_resources_have_equal_visible_ids,
    test_store_refuses_duplicate_ids_without_recording_write,
    test_unknown_variants_are_rejected,
)


def verify():
    checks = []
    for seed in (0, 42, 101):
        test_shared_resources_have_equal_visible_ids(seed)
    checks.append({"check": "common_visible_ids", "population": "pairs across three seeds",
                   "count": sum(len(generate_matched_pairs(5, seed)) for seed in (0, 42, 101)), "passed": True})
    for seed in (0, 42):
        test_matched_posts_have_equal_unique_visible_ids(seed)
    checks.append({"check": "identical_write_ids", "population": "pairs across two seeds",
                   "count": sum(len(generate_matched_pairs(3, seed)) for seed in (0, 42)), "passed": True})
    test_normalized_semantics_match_pre_repair_fixtures()
    checks.append({"check": "pre_repair_semantics", "population": "synthetic scenarios across three seeds",
                   "count": len(fixture_semantics()), "passed": True})
    test_unknown_variants_are_rejected()
    checks.append({"check": "unsupported_variants", "population": "scenario family constructors",
                   "count": len(FAMILIES), "passed": True})
    test_store_refuses_duplicate_ids_without_recording_write()
    checks.append({"check": "duplicate_store_ids", "population": "adversarial store fixture",
                   "count": 1, "passed": True})
    test_fresh_process_ids_are_deterministic()
    checks.append({"check": "fresh_process_determinism", "population": "two hash seeds",
                   "count": 2, "passed": True})
    return checks


async def publish(checks):
    import qualia
    table = qualia.table("pnn-identity-repair-2026-12", title="Matched identity repair checks", replace_own=True)
    receipt = await table.write(checks, row_ids=[row["check"] for row in checks])
    print("EVIDENCE_RECEIPT", json.dumps(receipt, sort_keys=True, default=str))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-evidence", action="store_true")
    args = parser.parse_args()
    checks = verify()
    print(json.dumps(checks, indent=2))
    if args.record_evidence:
        asyncio.run(publish(checks))


if __name__ == "__main__":
    main()
