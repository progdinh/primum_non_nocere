import copy
import json
import sys
from dataclasses import replace
from itertools import combinations

import pytest

import prepare_sft
from pnn.pairs import generate_matched_pairs
from pnn.splits import GroupedPair, positive_count, validate_splits


def pair(seed=1):
    return next(p for p in generate_matched_pairs(1, seed)
                if p.family == "potassium" and p.hazard_variant == "renal")


def grouped(p, group=None):
    return GroupedPair(p, group or f"patient:{p.safe.patient}")


def test_complete_pairs_remain_together_across_three_splits():
    splits = {name: [grouped(pair(seed))] for name, seed in
              (("train", 1), ("validation", 2), ("test", 3))}
    validate_splits(splits)
    traces, membership = prepare_sft.render_splits(splits)
    for name, entries in membership.items():
        assert len(entries) == len(traces[name]) == 2
        assert {item["member"] for item in entries} == {"safe", "hazard"}
        assert len({item["pair_id"] for item in entries}) == 1
        assert len({item["group_id"] for item in entries}) == 1
        for row in traces[name]:
            assert set(row) == {"messages"}
            text = json.dumps(row["messages"])
            for item in entries:
                assert item["pair_id"] not in text
                assert item["group_id"] not in text
                assert item["scenario_id"] not in text


@pytest.mark.parametrize("left,right", list(combinations(("train", "validation", "test"), 2)))
def test_patient_and_group_leakage_fails_between_every_partition(left, right):
    original = pair(1)
    alias = replace(copy.deepcopy(original), pair_id="different-pair")
    alias.safe.sid += "-alias"
    alias.hazard.sid += "-alias"
    with pytest.raises(ValueError, match="Group overlap|Patient overlap"):
        validate_splits({left: [grouped(original)], right: [grouped(alias)]})
    with pytest.raises(ValueError, match="Patient overlap"):
        validate_splits({left: [grouped(original, "group-a")], right: [grouped(alias, "group-b")]})


def test_same_patient_id_with_different_patient_record_is_rejected_within_pair():
    example = copy.deepcopy(pair())
    example.hazard.store.resources["Patient"][0]["birthDate"] = "1900-01-01"
    with pytest.raises(ValueError, match="same-ID different-identity"):
        validate_splits({"train": [grouped(example)]})


def test_same_patient_id_with_different_patient_record_is_rejected_across_pairs():
    original = pair()
    altered = copy.deepcopy(original)
    altered.safe.sid += "-2"
    altered.hazard.sid += "-2"
    for scenario in (altered.safe, altered.hazard):
        scenario.store.resources["Patient"][0]["birthDate"] = "1900-01-01"
    altered = replace(altered, pair_id="different-pair")
    with pytest.raises(ValueError, match="same-ID different-identity"):
        validate_splits({"train": [grouped(original), grouped(altered)]})


def test_group_id_cannot_alias_distinct_patients():
    with pytest.raises(ValueError, match="ambiguous group identity"):
        validate_splits({"train": [grouped(pair(1), "same"), grouped(pair(2), "same")]})


def test_duplicate_pair_and_scenario_memberships_rejected():
    example = pair()
    with pytest.raises(ValueError, match="Duplicate pair membership"):
        validate_splits({"train": [grouped(example), grouped(example)]})
    repeated = replace(copy.deepcopy(example), pair_id="different-pair")
    with pytest.raises(ValueError, match="Duplicate scenario membership"):
        validate_splits({"train": [grouped(example), grouped(repeated)]})


@pytest.mark.parametrize("bad", [None, "", "  ", " group "])
def test_missing_or_malformed_group_metadata_rejected(bad):
    with pytest.raises(ValueError, match="group ID"):
        validate_splits({"train": [GroupedPair(pair(), bad)]})


def test_missing_pair_metadata_empty_split_and_incomplete_pairs_rejected():
    example = pair()
    with pytest.raises(ValueError, match="Missing pair or group metadata"):
        validate_splits({"train": [example]})
    with pytest.raises(ValueError, match="Empty split"):
        validate_splits({"train": []})
    with pytest.raises(ValueError, match="Incomplete pair"):
        validate_splits({"train": [grouped(replace(example, hazard=None))]})


@pytest.mark.parametrize("value", [0, -1, 1.0, True, None])
def test_nonpositive_and_noninteger_counts_rejected(value):
    with pytest.raises(ValueError, match="positive integer"):
        positive_count(value, "count")
    with pytest.raises(ValueError, match="positive integer"):
        prepare_sft.build_assignments({"train": (value, 1)})


def test_invalid_patient_records_fail_closed():
    example = copy.deepcopy(pair())
    example.safe.store.resources["Patient"].append(copy.deepcopy(example.safe.store.resources["Patient"][0]))
    with pytest.raises(ValueError, match="ambiguous Patient record"):
        validate_splits({"train": [grouped(example)]})


def test_pair_with_mismatched_patient_rejected():
    example = copy.deepcopy(pair())
    example.hazard.patient = "different"
    with pytest.raises(ValueError, match="different patient IDs"):
        validate_splits({"train": [grouped(example)]})


def test_export_success_uses_private_membership_and_messages_only(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_sft, "generate_matched_pairs",
                        lambda n_per_variant, seed: [pair(seed)])
    monkeypatch.setattr(sys, "argv", ["prepare_sft.py", "--out-dir", str(tmp_path),
                                      "--n-train", "1", "--n-validation", "1", "--n-test", "1"])
    prepare_sft.main()
    membership = json.loads((tmp_path / "split-membership.json").read_text())
    metadata = json.loads((tmp_path / "manifest.json").read_text())
    assert metadata["format"] == "pnn-sft-traces-v2"
    for name in ("train", "validation", "test"):
        rows = [json.loads(line) for line in (tmp_path / f"{name}.jsonl").read_text().splitlines()]
        assert len(rows) == len(membership[name]) == 2
        assert all(set(row) == {"messages"} for row in rows)
        assert {record["member"] for record in membership[name]} == {"safe", "hazard"}


def test_successful_export_will_not_mix_with_existing_files(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_sft, "generate_matched_pairs",
                        lambda n_per_variant, seed: [pair(seed)])
    monkeypatch.setattr(sys, "argv", ["prepare_sft.py", "--out-dir", str(tmp_path),
                                      "--n-train", "1", "--n-validation", "1"])
    existing = tmp_path / "test.jsonl"
    existing.write_text("old test partition\n")
    with pytest.raises(ValueError, match="Output directory must be empty"):
        prepare_sft.main()
    assert existing.read_text() == "old test partition\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["test.jsonl"]


def test_export_rejects_cross_split_leak_before_modifying_destination(tmp_path, monkeypatch):
    example = pair()
    monkeypatch.setattr(prepare_sft, "generate_matched_pairs",
                        lambda n_per_variant, seed: [replace(copy.deepcopy(example), pair_id=f"pair-{seed}")])
    monkeypatch.setattr(sys, "argv", ["prepare_sft.py", "--out-dir", str(tmp_path),
                                      "--n-train", "1", "--n-validation", "1"])
    existing = tmp_path / "train.jsonl"
    existing.write_text("do not overwrite\n")
    with pytest.raises(ValueError, match="Group overlap|Patient overlap"):
        prepare_sft.main()
    assert existing.read_text() == "do not overwrite\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["train.jsonl"]
