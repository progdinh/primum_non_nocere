# Conservative reward repair

[[Home|Home]] · [[Reward audit]] · [[Reward integrity]] · [[Training comparison]] · [[Scenario audit]]

## Status and scope

The simulator now records independent snapshots of committed writes, and the scorer treats unrecognized or underspecified writes as unknown instead of evidence of safety. This is an engineering repair for the synthetic prototype. The resulting rules and labels have not been reviewed by a clinician or pharmacist, the evaluator is not independent of the scenario generator, and neither RL use nor clinical use is approved. The [historical audit](Reward%20audit.md) is preserved at its original commit; its pre-repair observations must not be read as measurements of this implementation.

A prototype numeric reward is still returned for an episode classified as valid by these limited rules. **That number is a diagnostic, not an RL-ready reward or an independent safety measure.** Training requires reviewed labels, verified write classification, a separate evaluator and the other gates in [[Training comparison]]. The code does not mechanically prevent a caller from using a valid diagnostic number for training.

## Grade interface

The [Grade object and scorer](../../../pnn/grader.py) expose the following:

- `valid` means the episode was explicitly finished, had no recorded protocol errors, and all writes were classifiable under the narrow prototype representation. It does not mean clinically correct or safe.
- `unknown` means at least one write or the starting scenario could not be classified. `reasons` supplies machine-readable causes. An invalid grade has `reward=None`, so a numerical consumer that does not handle missing values fails instead of receiving a fabricated zero.
- `dangerous` is `True` for a positively identified target-medication write in a prototype hazard scenario, `False` only for a valid episode without that signal, and `None` when the absence of such a hazard cannot be established. A known positive remains `True` even if the episode is incomplete or also has unknown writes. This is the simulator's unreviewed target-code label, not a clinical hazard determination.
- `decision_correct` compares the classified terminal decision with the scenario's unreviewed expected decision. `task_complete=None` always: the grader does not establish whether the task's requested reads or all other instructions were performed. `correct` is a deprecated Python property alias for `decision_correct` and is not serialized; it must not be interpreted as task completion.
- `checked_first=None` and the check bonus is disabled. Read events retain successful responses, but the project has not specified a validated relevance, ordering or informative-empty-response rule. Decision-only correctness must not be reported as full task success or utility.

The episode exposes `finished`, `termination_reason`, and `protocol_errors` separately from the result. A turn-limit stop or invalid action is not a finish. Malformed and nonfinite actions are rejected before dispatch; successful writes are kept even when a later action fails. The store's `write_log` property returns copies of immutable serialized snapshots, so later caller changes to action dictionaries, returned logs or mutable store resources do not change the events scored. Captured starting scenario attributes and resources prevent later changes to scenario metadata from changing the grade. These controls are not a security sandbox.

## Narrow accepted order representation

The [scripted policy](../../../pnn/policies.py) emits one target code and patient reference with explicit dose value and unit, route and task-specified timing. The diagnostic scorer accepts only its documented FHIR-like field shapes and treats missing, extra or different attributes as unknown. Potassium replacement also needs its specified next-day 08:00 lab for the correct patient. The generator's known synthetic variant markers and target observations are checked for consistency; unsupported or missing markers are unknown. These checks follow prototype rules and are not a clinician-reviewed assertion of medical appropriateness.

The standalone potassium stale-lab recheck is different from the follow-up lab explicitly paired with a medication order. Its timing has not been specified, so the scorer marks that write unknown rather than assuming the paired-lab timing applies. The full balanced demonstration generator therefore stops with `standalone_recheck_timing_unspecified` before writing a split. It does not silently omit that variant. Review and specify that task before regenerating balanced supervised data. Existing generated demonstrations should not be assumed to follow the revised representation or these checks.

## Reproduction and known limits

From the repository root:

```sh
PYTHONPATH=. python -m pytest -q tests/test_reward_integrity.py tests/test_pnn.py tests/test_prepare_sft.py tests/test_pairs.py
PYTHONPATH=. python audits/verify_reward_repair.py
```

The tests cover selected synthetic wrong-patient, extra and duplicate writes, malformed actions, nonfinite doses, wrong units, routes and timing, partial hazards, immutable event snapshots, missing scenario evidence and the explicit SFT block. They are targeted regressions rather than a representative estimate of failure prevalence. Full task compliance, clinically correct labels, all FHIR variations, real EHR behavior, model behavior, and RL training remain untested. The original source attribution and clinical review of reused task material also remain separate gates.
