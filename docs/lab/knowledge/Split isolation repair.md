# Split isolation repair

[[Scenario audit]] · [[Supervised data]] · [[Matched pairs]] · [[Training comparison]]

**Scope:** This is a software isolation repair for synthetic research scenarios. It does not validate the clinical rules or authorize training. The complete balanced export still fails closed on the unspecified standalone potassium stale-lab recheck; no case is filtered from the production export. See [[Reward repair]] and the [replay gate](../../../prepare_sft.py).

## Assignment and validation

The [SFT exporter](../../../prepare_sft.py) constructs matched pairs separately for each requested partition, then [validates all assignments](../../../pnn/splits.py) together before replaying or writing anything. Each pair has one `act` member and one specified hazard member from the matched generator. Both members are assigned as one unit; the validator checks their family, variant, instruction and synthetic patient identifier. Each requested partition must be nonempty, each pair and scenario ID must occur only once, and counts must be positive integers. Train, validation and optional test seeds must differ.

The group key used by this synthetic generator is `patient:<synthetic patient identifier>`. The validator rejects a patient ID or group key assigned to more than one partition, one patient ID associated with multiple groups, and one group key associated with different patient IDs. It also requires exactly one matching Patient resource per member and rejects different Patient resources under the same patient ID within a permitted group. This is deliberately conservative about collisions: equality of synthetic identifiers or Patient records does not establish real-world identity, and distinct identifiers can still refer to the same person. An external dataset needs a separately established identity and grouping contract.

A previous version checked only scenario IDs, leaving a patient-ID collision undetected across independently generated splits; see the pinned examples and scope in [[Scenario audit]]. This repair prevents the tested forms of identifier and group overlap, but it does not establish separation by template, hazard type, near-duplicate clinical content or real patient. Different seeds are not evidence of an out-of-distribution evaluation.

## Export contract

Successful `train.jsonl`, `validation.jsonl` and optional `test.jsonl` rows contain only `messages`. Pair IDs, scenario IDs, group keys, patient-ID membership and member roles are recorded separately in `split-membership.json`, with a public-format description in `manifest.json`. Treat the membership file and manifest as bookkeeping, not model inputs. Synthetic patient identifiers can still occur in the simulated chart and task text; keeping the grouping metadata outside messages is not de-identification. Membership rows follow the corresponding JSONL row order.

This is a format change to `pnn-sft-traces-v2`: consumers expecting a top-level `scenario_id` must join through the private membership file without forwarding it to the model. Counts now mean **pairs per hazard variant**, with two traces per pair; the paired export does not add the independent generator's `normal` variants. The target output directory must be absent or empty, preventing a successful export from mixing current partitions with older files. Validation and replay failures do not write or replace output files; a filesystem failure during the final write is not a transaction across all files.

## Reproduction

Run from the repository root:

```bash
python -m pytest -q tests/test_split_isolation.py tests/test_prepare_sft.py
python -m pytest -q tests
python prepare_sft.py --out-dir /tmp/pnn-sft-isolation-check --n-train 1 --n-validation 1 --n-test 1
```

The first test module exercises complete pair membership, all pairwise train/validation/test overlap checks, same-ID different-record ambiguity, duplicate memberships, missing metadata, count validation, export boundaries and a successful exporter path using selected synthetic constructor fixtures. The existing SFT tests separately assert that the full balanced generator encounters `standalone_recheck_timing_unspecified` before touching its destination. The final command is expected to fail on that clinical specification gate; use a previously nonexistent destination. It does not generate a clinical dataset. Tests of a selected fixture do not demonstrate that the complete generator is ready to export.

## Remaining gates

The [[Scenario identity repair]] addresses the audited target-observation ID shortcut in sampled cases, but does not establish the absence of other model-visible shortcuts. [[Reward integrity]] describes remaining grading-validation concerns. Qualified clinical review is required for every simulated rule, including stale-lab timing and the separately identified stale-magnesium instruction/action inconsistency, and for missing-data behavior; see [[Clinical review brief]]. Training also requires a separately reviewed split protocol and model-input loader; validation of these synthetic assignments alone is not a training-readiness result.
