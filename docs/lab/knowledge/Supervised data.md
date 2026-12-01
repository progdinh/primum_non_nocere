# Supervised data

[[Home|Home]] · [[Simulation and scenarios]] · [[Experimental protocol]]

[prepare_sft.py](../../../prepare_sft.py) runs the scripted cautious policy, records its actions, and replays them in a fresh scenario. It rejects a demonstration if the prototype grader marks it incorrect or replay disagrees. A row contains a scenario ID and visible messages, including JSON actions and resulting observations. Explicit hidden hints, expected labels and grade metadata are omitted from messages. Since scenario IDs reveal variants, do not pass them to the model; check actual data loaders and logs.

The [manifest](../../../data/sft/manifest.json) records train seed 101, validation seed 202, and 20 and 5 draws per variant. The [training](../../../data/sft/train.jsonl) and [validation](../../../data/sft/validation.jsonl) files are generated from the same templates with different seeds. ID disjointness is checked, but patient and group independence still require verification. These traces are neither matched pairs nor an out-of-distribution benchmark, and grader-checked scripted labels are not independent clinical validation.

From the repository root:

```sh
python prepare_sft.py --out-dir data/sft --n-train 20 --n-validation 5
python -m pytest -q tests
```

These commands regenerate data and run the available tests. A training pipeline would need independently checked formatting, masking, provenance, split controls and held-out evaluation before any claims about a model. No successful model training is asserted here.
