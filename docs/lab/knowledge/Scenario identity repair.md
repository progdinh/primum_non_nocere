# Matched scenario identity repair

[[Home|Home]] · [[Scenario audit]] · [[Matched pairs]] · [[Training comparison]]

The prior [[Scenario audit|scenario audit]] found that some paired electrolyte cases exposed a construction-order shortcut: the same target observation received a different model-visible ID when the hazard constructor inserted another record first. The current repair aligns IDs for shared records in the tested pairs and for identical simulated writes made after episode start. It does not establish clinical validity, template independence, or freedom from all model shortcuts. See [[Scenario audit]].

## Change

In the [scenario constructors](../../../pnn/scenarios.py), potassium and magnesium still draw exactly the same synthetic values and variant-specific values in the same order, but add the shared target observation before inserting the hazard-only observation or medication. This preserves shared initial-record IDs for the tested pairs without rewriting records or references after they are created. Constructors now reject variants not listed for their family, instead of silently giving an unknown variant an `act` label while classifying it as a hazard.

In the [FHIR-like store](../../../pnn/fhir_store.py), model writes receive IDs from a separate `resource-type-write-N` sequence based on the committed-write count, so a hazard-only initial record does not change the ID of an otherwise identical subsequent write. Duplicate IDs fail before a record or write event is committed. The prototype still uses sequential identifiers for other direct `add` calls; adding new constructor paths requires the same shared-before-variant discipline and new regression tests. This change does not make IDs opaque or guarantee that record count, order, content or other visible details contain no shortcuts.

This repair does not change patient identifiers, scenario and pair keys, split interfaces, or clinical labels. Existing exported demonstrations are historical artifacts and were not regenerated. The checked pre-repair signatures intentionally exclude resource IDs and sort resources; therefore, the preservation test does not assert unchanged insertion order or byte-identical model-visible traces.

## Verification

From the repository root:

```bash
python -m pytest -q tests
python audits/identity_repair_check.py
```

Add `--record-evidence` to the second command when the Qualia integration is available. The [verification runner](../../../audits/identity_repair_check.py) uses the [targeted tests](../../../tests/test_pair_identity_repair.py) and prints its checked counts and results.

| Check | Population and result |
| --- | --- |
| Model-visible GET | Across 135 pairs, covering every supported hazard variant and three seeds, unchanged records had equal IDs in actual GET responses; IDs were unique within each observed chart and patient references matched the pair. |
| Model-visible POST | Across 54 pairs and two seeds, two identical synthetic observation writes per member received equal IDs across the twins; subsequent GETs and write logs agreed and IDs remained unique. |
| Preserved synthetic content | All 180 sampled independent scenarios across three seeds matched [pre-repair normalized SHA-256 signatures](../../../tests/fixtures/scenario_semantics_pre_identity_repair.json), including expected decisions, sampled chart values, instructions, hints and patient identifiers. |
| Fail-closed inputs | All four family constructors rejected an unsupported variant; a reserved write-ID collision produced no committed write in the adversarial store fixture. |
| Fresh process | Pair resource snapshots agreed byte-for-byte between subprocesses with `PYTHONHASHSEED=1` and `2` in the tested environment. |

Table: Synthetic regression results, reproducible with the [verification runner](../../../audits/identity_repair_check.py).

The repository test suite passed 138 tests after the repair. These are software tests on generated data, not clinical or model evaluations. The baseline signatures were produced before the repair using Python 3.12.15; a deliberate future change to scenario semantics should update the fixture only after its clinical and scientific implications are reviewed.

## Remaining gates

[[Training comparison]] requires reviewed scenario labels, separate reward and runner validation, and audited group and template splits. The [[Split isolation repair|matched split exporter]] has separate validation, but the full balanced export remains blocked by an unreviewed potassium recheck. A magnesium stale-lab instruction and accepted-action mismatch also needs review; see [[Clinical review brief]]. The repair does not decide these questions, remove any safety gate, or justify training on the simulator.

The original `audits/scenario_audit.py` and [[Scenario audit]] describe the pre-repair run. That historical diagnostic assumes the old permissive generator and balanced SFT export, so it is not a current post-repair regression; use the identity check above for this repair.
