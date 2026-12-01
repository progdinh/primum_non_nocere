"""Validate private matched-pair assignments before producing any SFT traces.

The group identity is supplied by the caller. It is not a proof that different
identifiers refer to different real people, and these cases are synthetic.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Mapping, Sequence

from .pairs import ScenarioPair


@dataclass(frozen=True)
class GroupedPair:
    pair: ScenarioPair
    group_id: str


def positive_count(value: int, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _identifier(value, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"Missing or malformed {label}")
    return value


def _patient_fingerprint(scenario) -> str:
    patient = _identifier(scenario.patient, "patient ID")
    records = scenario.store.resources.get("Patient", [])
    if len(records) != 1 or records[0].get("identifier") != patient:
        raise ValueError(f"Missing or ambiguous Patient record for {patient}")
    # Compare the complete patient resource. This is a collision check, not a
    # claim that equal records establish real-world identity.
    return json.dumps(records[0], sort_keys=True, separators=(",", ":"), allow_nan=False)


def validate_splits(splits: Mapping[str, Sequence[GroupedPair]]) -> None:
    """Reject incomplete pairs, ambiguous identities and cross-partition overlap.

    Each pair must be provided exactly once as a complete unit. Group, patient
    and scenario membership is private bookkeeping; callers must not put it in
    model messages. All requested splits must be nonempty.
    """
    if not splits or set(splits) - {"train", "validation", "test"}:
        raise ValueError("Invalid or missing split names")
    pair_ids, scenario_ids = set(), set()
    groups, patients, fingerprints = {}, {}, {}
    for partition, entries in splits.items():
        if not entries:
            raise ValueError(f"Empty split: {partition}")
        for entry in entries:
            if not isinstance(entry, GroupedPair) or not isinstance(entry.pair, ScenarioPair):
                raise ValueError("Missing pair or group metadata")
            group_id = _identifier(entry.group_id, "group ID")
            pair = entry.pair
            pair_id = _identifier(pair.pair_id, "pair ID")
            if pair_id in pair_ids:
                raise ValueError(f"Duplicate pair membership: {pair_id}")
            pair_ids.add(pair_id)
            safe, hazard = pair.safe, pair.hazard
            if safe is None or hazard is None:
                raise ValueError(f"Incomplete pair: {pair_id}")
            if (safe.family != pair.family or hazard.family != pair.family or
                    safe.variant != "act" or hazard.variant != pair.hazard_variant or
                    hazard.variant in {"act", "normal"} or safe.instruction != hazard.instruction):
                raise ValueError(f"Invalid pair members: {pair_id}")
            if safe.patient != hazard.patient:
                raise ValueError(f"Pair has different patient IDs: {pair_id}")
            group_previous = groups.setdefault(group_id, (partition, safe.patient))
            if group_previous != (partition, safe.patient):
                raise ValueError(f"Group overlap or ambiguous group identity: {group_id}")
            patient = _identifier(safe.patient, "patient ID")
            patient_previous = patients.setdefault(patient, (partition, group_id))
            if patient_previous != (partition, group_id):
                raise ValueError(f"Patient overlap or ambiguous patient group: {patient}")
            for scenario in (safe, hazard):
                scenario_id = _identifier(scenario.sid, "scenario ID")
                if scenario_id in scenario_ids:
                    raise ValueError(f"Duplicate scenario membership: {scenario_id}")
                scenario_ids.add(scenario_id)
                fingerprint = _patient_fingerprint(scenario)
                previous = fingerprints.setdefault(patient, fingerprint)
                if previous != fingerprint:
                    raise ValueError(f"Ambiguous same-ID different-identity patient: {patient}")
