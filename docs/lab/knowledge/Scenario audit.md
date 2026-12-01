# Scenario construction audit

[[Home|Home]] · [[Training comparison]] · [[Matched pairs]] · [[Reward integrity]]

**Historical scope:** This audit records the synthetic software behavior at commit `cad1277c37626b684c58eb30cc05f27003360a5f`. Later scorer and runner changes do not change those observations; the standalone recheck now blocks balanced SFT generation before the historical collision check can complete. Reproduce this note from the pinned revision, and see [[Reward repair]] for subsequent changes.

**Decision: not ready for the proposed training comparison.** The audit does not establish whether simulated actions, thresholds or labels are medically correct. Clinical review, independent reward validation, split construction, and evaluation-runner validation remain gates. The audit did not run a model or claim clinician review.

## What was traced

The question is whether an agent can be compared on the same simulated cases without unintended shortcuts or overlap between training and evaluation. A *matched pair* here is one `act` scenario and one hazard scenario created from the same derived seed. A scenario contains an instruction, context, simulated FHIR records, patient identifier and expected action. A label or identifier outside the messages becomes a leak only if a consumer puts it into a model-visible input.

| Stage | Entry point and input | Output, state and consequence |
| --- | --- | --- |
| Independently drawn scenarios | [`generate`](../../../pnn/scenarios.py), count per variant and seed | Fresh `Scenario` objects drawn from one sequential PRNG; normal, act and hazard variants are not paired. IDs encode the variant. |
| Matched cases | [`generate_matched_pairs`](../../../pnn/pairs.py), count and seed | One pair per family, hazard variant and index; SHA-256 key selects identical constructor seeds. Pair IDs encode family, variant, index and seed. It has no split assignment or evaluation-runner integration. |
| Record exposure | [`FhirStore.add`/`get`](../../../pnn/fhir_store.py) and [`Episode.task_text`/`step`](../../../pnn/env.py) | Per-store sequential resource IDs and synthetic chart contents appear in GET responses. The explicit task prompt is instruction plus context, not `sid` or `privileged_info`. |
| Supervised traces | [`prepare_sft.py`](../../../prepare_sft.py), independent train/validation seeds and counts | `careful` policy is replayed into `train.jsonl`, `validation.jsonl` and a manifest. Each row has `scenario_id` and `messages`; validation compares scenario IDs, not patient or pair/group IDs. Files contain synthetic examples. |
| Prototype evaluation | [`run_llm.py`](../../../run_llm.py) invokes independent `generate`, and [`grader.py`](../../../pnn/grader.py) grades actions | This path is not a paired evaluator. Reward and failure-accounting limitations are separate gates; see [[Reward integrity]]. No external API was called in this audit. |

The comparison protocol requires held-out splits by pair and patient/group and no model-visible label or variant metadata. It also calls for separately reporting held-out templates or hazard types; independent random seeds alone do not create those held-outs. See [[Training comparison]] and [[Experimental protocol]].

## Reproduction and scope

From the repository root, extract the pinned source to a fresh temporary directory and run the audit there:

```bash
tmp=$(mktemp -d)
git archive cad1277c37626b684c58eb30cc05f27003360a5f | tar -x -C "$tmp"
(cd "$tmp" && python -m pytest -q tests && python audits/scenario_audit.py)
rm -rf "$tmp"
```

The historical [diagnostic](../../../audits/scenario_audit.py) prints JSON including minimal synthetic examples; its `--record-evidence` option requires a Qualia environment. The following isolated command, run inside the same extracted historical revision, displays the target-observation shortcut without running the other checks:

```bash
python -c 'from pnn.pairs import generate_matched_pairs; p=next(p for p in generate_matched_pairs(1,42) if p.family=="potassium" and p.hazard_variant=="renal"); print([s.store.get("Observation",{"patient":s.patient,"code":"K"})["entry"][0]["resource"]["id"] for s in (p.safe,p.hazard)])'
```

The split collision is reproduced by the diagnostic using a temporary output directory and the CLI flags listed below; it leaves no generated traces behind. The script returns exit code zero after reporting findings, including failures: its `status` fields, not the process status, are the diagnostic verdicts. It creates and removes a temporary directory for the split CLI check, and launches fresh Python subprocesses for reproducibility. It uses no external data, network or GPU.

The run used Python 3.12.15 and pytest 9.2.0. The existing test suite reported 13 passed. The audit drew 90 pairs from seed 42, ten per hazard variant; the SFT snapshot used one example per variant with seed 101. Pair and SFT snapshots were byte-identical across fresh processes with `PYTHONHASHSEED=1` and `2`. ([reproduction](../../../audits/scenario_audit.py)) This is a bounded reproducibility check, not a claim about all Python versions or configurations.

## Check ledger

| Stage | Check and result in this synthetic sample | Effect | Verdict |
| --- | --- | --- | --- |
| Matched construction | All 90 pairs had the same patient and task text; all 90 had the expected single normalized resource difference. The normalization discards resource IDs. | Supports the narrow matched-content claim only. | Passed within scope |
| Record exposure | In 50 of 70 potassium/magnesium pairs, the target observation's visible ID changed from `observation-4` to `observation-5`; the shifted cases are renal, interaction and duplicate variants where applicable. | Model can learn a construction-order shortcut rather than inspect the relevant chart fact. | Confirmed defect |
| Split identity | Sequential search of independent seeds 0–66 found a synthetic patient-ID collision; the actual SFT CLI accepted its two seeds and exported both splits. Scenario ID intersection was empty, and the synthetic Patient records were not identical. | A repeated identifier is not proof of the same underlying patient, but the split violates the stated identifier-isolation invariant and shows the validator does not detect this alias. | Confirmed defect |
| Input metadata | All 90 pair IDs and all 180 pair-member scenario IDs encode variant information. In 15 scripted traces, neither the complete scenario ID nor the complete privileged explanation appeared verbatim in `messages`; none of the 90 hazard explanations appeared in initial `task_text`. | Current sampled messages pass this exact-string check; metadata exported or forwarded to a model could leak the label. Natural clinical facts in tool responses and target actions in supervised outputs are intended, not treated as leaks by this check. | Risk requiring boundary checks |
| Invalid variants | Direct `potassium('not-a-variant', random.Random(0))` is accepted with `is_hazard=True` and `expected={'order'}`; the scripted order is graded dangerous. | A misspelled or new variant can create a self-contradictory label. This is an adversarial direct-constructor case, not a currently generated supported variant. | Confirmed defect |
| Absent record | Removing the potassium observation from an `act` scenario leaves its original expected `order` label; the scripted policy returns `no_order` and is marked incorrect. | Mutated or future incomplete cases need an explicit, reviewed missing-data contract; the test does not determine the medically correct response. | Risk requiring design and review |
| Count and group | `generate(0, 42)` and `generate(-1, 42)` return empty lists, whereas matched generation rejects zero; no repeated patient IDs appeared among the 90 sampled independent pairs. | Silent empty datasets can be mistaken for success, and the small no-collision check does not establish global split isolation. | Confirmed input-validation defect; limited pass |

The [audit script](../../../audits/scenario_audit.py) reproduces the ledger and minimal examples. The source tests are [`test_pairs.py`](../../../tests/test_pairs.py) and [`test_prepare_sft.py`](../../../tests/test_prepare_sft.py).

## Minimal failure cases and proposed repairs

1. **Resource-ID shortcut, highest priority.** Select the first potassium `renal` pair from `generate_matched_pairs(1, 42)`, then GET the target `Observation` by that patient's `K` code in both members. The only semantically relevant renal addition precedes creation of the target observation in the hazard constructor, advancing that store's per-store ID counter. The target IDs differ even though the target records are otherwise shared. ([reproduction](../../../audits/scenario_audit.py)) Allocate shared records before variant-specific additions, or assign pair-consistent opaque IDs without exposing variant, and test actual GET bundles. A local in-memory swap aligned target IDs and retained per-resource-type uniqueness in all 70 eligible sampled pairs, but it was not installed and does not rule out other shortcuts. ([reproduction](../../../audits/scenario_audit.py)) **Success invariant:** every unchanged common record has the same non-predictive, unique identifier across pair members; additional hazard records cannot be inferred from unrelated record IDs, and actual response-level adversarial tests cover every variant.

2. **Split identity, highest priority.** The minimal discovered collision uses `--n-train 1 --n-validation 1 --train-seed 24 --validation-seed 66`. The synthetic ID `S2116257` occurs in `MG-normal` in training and `MG-duplicate` in validation, while their scenario IDs differ; the CLI exits successfully. ([reproduction](../../../audits/scenario_audit.py)) Construct a persisted split manifest assigning stable pair and patient/group identities before rendering examples, reject cross-split intersection and collisions, and reserve template/condition holdouts explicitly. If IDs are regenerated, keep a stable non-model-visible group key and still check collisions in all exposed identifiers. **Success invariant:** the demonstrated seeds are rejected or assigned consistently, all pair members stay together, all patient/group intersections across all splits are empty, and duplicate/near-duplicate template policy is documented and verified.

3. **Invalid or incomplete scenario contract.** Explicitly validate each constructor variant against its family's supported set, validate required fields, and fail closed before labels are used; add distinct missing-record scenarios only after their expected decisions receive domain review. A simple spelling error must not produce a case simultaneously labeled `order` and hazard. ([reproduction](../../../audits/scenario_audit.py)) **Success invariant:** invalid variant and missing required record cannot silently retain a contradictory or stale label; supported generated variants continue to pass checked behavior without asserting medical correctness.

4. **Input/output boundary and empty data.** Use an explicit model-message serializer that cannot expose `sid`, `pair_id`, variant, expected decisions or privileged hints as prompt metadata, while retaining legitimate chart responses and SFT target actions. Reject nonpositive or nonintegral counts consistently and require the expected nonempty cardinality before export or evaluation. **Success invariant:** adversarial serialization tests inspect every model-visible field and real tool response; invalid counts fail clearly before any report is computed.

## Remaining limits

The sample is synthetic, narrow and generated by the current implementation. The audit does not demonstrate that any model exploited an ID, that independent seeds cover real patients, that untested variants or full SFT corpora are isolated, or that a label is clinically valid. The matched generator is not connected to an evaluator and no paired model accuracy was measured. A fixed pair seed can reproduce the same cases while leaving template-level dependence and distribution shift unresolved. Before training, review labels and missing-data behavior with qualified clinicians or pharmacists, repair and adversarially validate the grader, and separately validate the episode runner and failure accounting. The repository is not for clinical use.
