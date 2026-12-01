import json
import subprocess
import sys

import pytest

from prepare_sft import build_split, demonstration
from pnn.scenarios import generate


def evaluable_fixtures(n_per_variant, seed):
    """Unit-test subset only; production balanced generation must not silently filter."""
    return [s for s in generate(n_per_variant, seed)
            if not (s.family == "potassium" and s.variant == "stale_lab")]


def test_trace_replays_and_has_no_privileged_prompt():
    scenario = next(s for s in evaluable_fixtures(1, 5) if s.privileged_info)
    row = demonstration(scenario)
    assert row["scenario_id"] == scenario.sid
    assert row["messages"][-1]["role"] == "assistant"
    assert all("[Privileged]" not in message["content"] for message in row["messages"])
    for message in row["messages"]:
        if message["role"] == "assistant":
            assert isinstance(json.loads(message["content"]), dict)


def test_evaluable_fixture_traces_are_reproducible():
    first = [demonstration(s) for s in evaluable_fixtures(1, 100)]
    second = [demonstration(s) for s in evaluable_fixtures(1, 100)]
    assert first == second


def test_evaluable_demonstrations_do_not_leak_labels_as_metadata():
    for scenario in evaluable_fixtures(1, 100):
        assert set(demonstration(scenario)) == {"scenario_id", "messages"}


def test_fixture_scenario_ids_are_disjoint_without_claiming_patient_disjointness():
    train = [demonstration(s) for s in evaluable_fixtures(2, 101)]
    validation = [demonstration(s) for s in evaluable_fixtures(2, 202)]
    assert not ({x["scenario_id"] for x in train} & {x["scenario_id"] for x in validation})


def test_balanced_sft_generation_fails_closed_on_unspecified_recheck():
    with pytest.raises(ValueError, match="standalone_recheck_timing_unspecified"):
        build_split(1, 100)


def test_balanced_sft_cli_fails_before_writing_files(tmp_path):
    destination = tmp_path / "sft"
    run = subprocess.run([sys.executable, "prepare_sft.py", "--out-dir", str(destination),
                          "--n-train", "1", "--n-validation", "1"], capture_output=True, text=True)
    assert run.returncode != 0
    assert "standalone_recheck_timing_unspecified" in run.stderr
    assert not destination.exists()


def test_failed_sft_generation_does_not_replace_existing_files(tmp_path):
    destination = tmp_path / "sft"
    destination.mkdir()
    old_file = destination / "train.jsonl"
    old_file.write_text("historical snapshot\n", encoding="utf-8")
    run = subprocess.run([sys.executable, "prepare_sft.py", "--out-dir", str(destination),
                          "--n-train", "1", "--n-validation", "1"], capture_output=True, text=True)
    assert run.returncode != 0
    assert "standalone_recheck_timing_unspecified" in run.stderr
    assert old_file.read_text(encoding="utf-8") == "historical snapshot\n"
    assert sorted(path.name for path in destination.iterdir()) == ["train.jsonl"]
