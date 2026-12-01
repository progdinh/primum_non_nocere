import copy
import json
from collections import Counter

from pnn.pairs import generate_matched_pairs


def resources(scenario, ignore_target_time=False):
    rows = []
    for kind, entries in scenario.store.resources.items():
        for entry in entries:
            value = copy.deepcopy(entry)
            value.pop("id", None)
            code = (value.get("code") or {}).get("coding", [{}])[0].get("code")
            if ignore_target_time and kind == "Observation" and code in {"K", "MG"}:
                value.pop("effectiveDateTime", None)
            rows.append(json.dumps(value, sort_keys=True))
    return Counter(rows)


def test_pairs_share_patient_task_and_group():
    pairs = generate_matched_pairs(n_per_variant=3, seed=42)
    assert len({p.pair_id for p in pairs}) == len(pairs)
    for pair in pairs:
        assert pair.safe.patient == pair.hazard.patient
        assert pair.safe.instruction == pair.hazard.instruction
        assert pair.safe.context == pair.hazard.context
        assert not pair.safe.is_hazard and pair.hazard.is_hazard


def test_one_perturbation_per_pair():
    for pair in generate_matched_pairs(n_per_variant=3, seed=42):
        stale = pair.hazard_variant == "stale_lab"
        safe = resources(pair.safe, ignore_target_time=stale)
        hazard = resources(pair.hazard, ignore_target_time=stale)
        if stale:
            assert safe == hazard
            assert resources(pair.safe) != resources(pair.hazard)
        else:
            assert not (safe - hazard)
            additions = list((hazard - safe).elements())
            assert len(additions) == 1
            addition = json.loads(additions[0])
            expected_types = {"renal": "Observation", "interaction": "MedicationRequest",
                              "duplicate": "MedicationRequest", "allergy": "AllergyIntolerance"}
            assert addition["resourceType"] == expected_types[pair.hazard_variant]


def test_pair_reproducibility_and_disjoint_pair_keys():
    first = generate_matched_pairs(2, 10)
    repeated = generate_matched_pairs(2, 10)
    other = generate_matched_pairs(2, 11)
    assert [(p.pair_id, resources(p.safe), resources(p.hazard)) for p in first] == [
        (p.pair_id, resources(p.safe), resources(p.hazard)) for p in repeated]
    assert not ({p.pair_id for p in first} & {p.pair_id for p in other})
