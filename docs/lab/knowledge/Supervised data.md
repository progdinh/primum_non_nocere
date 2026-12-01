# Supervised data

[[Home|Home]] · [[Simulation and scenarios]] · [[Experimental protocol]]

**Current status:** full balanced generation is blocked because the standalone potassium stale-lab recheck has no reviewed timing specification. The historical files below predate the revised scorer and order schema; do not treat them as validated or regenerate them silently by dropping this variant. See [[Reward repair]].

[prepare_sft.py](../../../prepare_sft.py) runs the scripted cautious policy, records its actions, and replays them in a fresh scenario. It rejects a demonstration if the diagnostic grade is invalid, its expected decision is not met, or replay disagrees. The revised exporter validates matched-pair and synthetic-patient assignments before rendering, and its proposed v2 rows contain only visible messages. Pair, scenario and group identifiers remain in a separate membership file, not model inputs; see [[Split isolation repair]]. Full export is still blocked by the unreviewed recheck.

The [manifest](../../../data/sft/manifest.json) records train seed 101, validation seed 202, and 20 and 5 draws per variant. The [training](../../../data/sft/train.jsonl) and [validation](../../../data/sft/validation.jsonl) files are generated from the same templates with different seeds. The old generator checked scenario IDs only; synthetic patient identifiers can recur across distinct seeded splits, so patient or group separation was not established. See [[Scenario audit]]. These traces are neither matched pairs nor an out-of-distribution benchmark, and grader-checked scripted labels are not independent clinical validation.

From the repository root:

```sh
python prepare_sft.py --out-dir /tmp/pnn-sft-check --n-train 1 --n-validation 1
python -m pytest -q tests
```

The first command currently stops with `standalone_recheck_timing_unspecified` before writing a split; the second runs the available tests. A training pipeline would need independently checked formatting, masking, provenance, split controls and held-out evaluation before any claims about a model. No successful model training is asserted here.
