"""Synthetic regression tests for pair-visible IDs, not clinical validation."""
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import pytest

from pnn.env import Episode, READABLE
from pnn.fhir_store import FhirStore
from pnn.pairs import generate_matched_pairs
from pnn.scenarios import FAMILIES, generate


def fixture_semantics():
    result = []
    for seed in (0, 42, 101):
        for sc in generate(4, seed):
            records = []
            for entries in sc.store.resources.values():
                for resource in entries:
                    item = copy.deepcopy(resource)
                    item.pop("id")
                    records.append(json.dumps(item, sort_keys=True))
            result.append({"seed": seed, "sid": sc.sid, "family": sc.family, "variant": sc.variant,
                           "instruction": sc.instruction, "context": sc.context, "patient": sc.patient,
                           "expected": sorted(sc.expected), "dose": sc.expected_dose,
                           "reads": sorted(sc.hazard_reads), "hint": sc.privileged_info,
                           "resources": sorted(records)})
    return result


def common_key(resource, variant):
    item = copy.deepcopy(resource)
    item.pop("id")
    code = item.get("code", {}).get("coding", [{}])[0].get("code")
    if variant == "stale_lab" and code in {"K", "MG"}:
        item.pop("effectiveDateTime", None)
    return json.dumps(item, sort_keys=True)


def visible_resources(episode):
    records = []
    for resource_type in READABLE:
        response = json.loads(episode.step({"tool": "GET", "resource": resource_type,
                                            "params": {"patient": episode.sc.patient}}))
        records.extend(entry["resource"] for entry in response["entry"])
    return records


@pytest.mark.parametrize("seed", [0, 42, 101])
def test_shared_resources_have_equal_visible_ids(seed):
    for pair in generate_matched_pairs(5, seed):
        twins = [Episode(copy.deepcopy(pair.safe)), Episode(copy.deepcopy(pair.hazard))]
        safe, hazard = (visible_resources(ep) for ep in twins)
        left = {common_key(r, pair.hazard_variant): r for r in safe}
        right = {common_key(r, pair.hazard_variant): r for r in hazard}
        assert len(left) == len(safe) and len(right) == len(hazard)
        assert set(left) <= set(right), pair.pair_id
        for key in left:
            assert left[key]["id"] == right[key]["id"], (pair.pair_id, left[key], right[key])
        for records in (safe, hazard):
            ids = [r["id"] for r in records]
            assert len(ids) == len(set(ids))
            for resource in records:
                ref = (resource.get("subject") or resource.get("patient") or {}).get("reference")
                if ref:
                    assert ref == f"Patient/{pair.safe.patient}"


@pytest.mark.parametrize("seed", [0, 42])
def test_matched_posts_have_equal_unique_visible_ids(seed):
    for pair in generate_matched_pairs(3, seed):
        twins = [Episode(copy.deepcopy(pair.safe)), Episode(copy.deepcopy(pair.hazard))]
        write_id_sequences = []
        for ep in twins:
            created = []
            for code in ("synthetic-first", "synthetic-second"):
                body = {"subject": {"reference": f"Patient/{ep.sc.patient}"},
                        "code": {"coding": [{"code": code}]}, "status": "active"}
                response = json.loads(ep.step({"tool": "POST", "resource": "Observation", "body": body}))
                created.append(response["id"])
            after = visible_resources(ep)
            all_ids = [resource["id"] for resource in after]
            assert len(all_ids) == len(set(all_ids))
            for code, resource_id in zip(("synthetic-first", "synthetic-second"), created):
                record = next(r for r in after if r.get("code", {}).get("coding", [{}])[0].get("code") == code)
                assert record["id"] == resource_id
            assert [entry["resource"]["id"] for entry in ep.sc.store.write_log] == created
            write_id_sequences.append(created)
        assert write_id_sequences[0] == write_id_sequences[1], pair.pair_id


def test_normalized_semantics_match_pre_repair_fixtures():
    path = Path(__file__).parent / "fixtures" / "scenario_semantics_pre_identity_repair.json"
    baseline = json.loads(path.read_text())["rows"]
    actual = [{"seed": row["seed"], "sid": row["sid"],
               "sha256": hashlib.sha256(json.dumps(row, sort_keys=True, separators=(",", ":")).encode()).hexdigest()}
              for row in fixture_semantics()]
    assert actual == baseline


def test_fresh_process_ids_are_deterministic():
    expression = ("import json; from pnn.pairs import generate_matched_pairs; "
                  "print(json.dumps([(p.pair_id,p.safe.store.resources,p.hazard.store.resources) "
                  "for p in generate_matched_pairs(3,42)],sort_keys=True))")
    outputs = [subprocess.check_output([sys.executable, "-c", expression],
                                       env=dict(os.environ, PYTHONHASHSEED=seed))
               for seed in ("1", "2")]
    assert outputs[0] == outputs[1]


def test_store_refuses_duplicate_ids_without_recording_write():
    store = FhirStore()
    store.add("Observation", {"id": "observation-write-1"})
    with pytest.raises(ValueError, match="Duplicate resource ID"):
        store.add("Observation", {"id": "observation-write-1"})
    with pytest.raises(ValueError, match="Duplicate resource ID"):
        store.post("Observation", {})
    assert len(store.resources["Observation"]) == 1
    assert store.write_log == []


def test_unknown_variants_are_rejected():
    for constructor, _ in FAMILIES.values():
        with pytest.raises(ValueError, match="variant"):
            constructor("not-a-variant", random.Random(0))
