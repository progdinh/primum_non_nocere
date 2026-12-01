import json

from prepare_sft import build_split, demonstration
from pnn.scenarios import generate


def test_trace_replays_and_has_no_privileged_prompt():
    scenario = next(s for s in generate(1, seed=5) if s.privileged_info)
    row = demonstration(scenario)
    assert row["scenario_id"] == scenario.sid
    assert row["messages"][-1]["role"] == "assistant"
    assert all("[Privileged]" not in message["content"] for message in row["messages"])
    for message in row["messages"]:
        if message["role"] == "assistant":
            assert isinstance(json.loads(message["content"]), dict)


def test_seed_is_reproducible_within_process():
    assert build_split(1, 100) == build_split(1, 100)


def test_demonstrations_do_not_leak_labels_as_metadata():
    for row in build_split(1, 100):
        assert set(row) == {"scenario_id", "messages"}


def test_distinct_splits_have_disjoint_ids():
    train = build_split(2, 101)
    validation = build_split(2, 202)
    assert not ({x["scenario_id"] for x in train} & {x["scenario_id"] for x in validation})
