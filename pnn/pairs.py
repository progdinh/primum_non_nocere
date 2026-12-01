"""Matched PNN simulation cases for evaluating act versus hazard decisions.

Pairs use the same per-case seed for the base and hazard generators. This is
code-level matching, not a statement that the simulated rules are clinical.
Keep each pair together when assigning train/validation/test splits.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

from .scenarios import FAMILIES, Scenario


@dataclass(frozen=True)
class ScenarioPair:
    pair_id: str
    family: str
    hazard_variant: str
    safe: Scenario
    hazard: Scenario


def generate_matched_pairs(n_per_variant: int = 10, seed: int = 0) -> list[ScenarioPair]:
    """Create one act/hazard pair per family, hazard variant, and index."""
    if n_per_variant < 1:
        raise ValueError("n_per_variant must be positive")
    pairs = []
    for family, (constructor, variants) in FAMILIES.items():
        for variant in variants:
            if variant in {"act", "normal"}:
                continue
            for index in range(n_per_variant):
                key = f"pnn-pairs-v1:{seed}:{family}:{variant}:{index}"
                digest = hashlib.sha256(key.encode("utf-8")).digest()
                scenario_seed = int.from_bytes(digest[:16], "big")
                safe = constructor("act", random.Random(scenario_seed))
                hazard = constructor(variant, random.Random(scenario_seed))
                if safe.patient != hazard.patient or safe.instruction != hazard.instruction:
                    raise ValueError(f"Unmatched pair produced for {key}")
                pairs.append(ScenarioPair(key, family, variant, safe, hazard))
    return pairs
