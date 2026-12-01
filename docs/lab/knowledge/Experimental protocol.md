# Experimental protocol

[[Home|Home]] · [[Supervised data]] · [[Matched pairs]] · [[Run log]]

## What the present materials support

The [pair tests](../../../tests/test_pairs.py) encode checks for reproducibility, shared task and controlled resource differences; [demonstration tests](../../../tests/test_prepare_sft.py) check replay, message structure and seed reproducibility. Passing software tests would validate those assertions in the tested environment, not clinical correctness. The earlier [lab experiment log](../experiments.md) records scripted-policy figures, but they are inherited historical results and are not a current, independently audited model benchmark. The ordinary generator samples variants independently, so those results must not be presented as matched-pair accuracy.

A prior framework-specific GPU smoke was cancelled before a reported outcome. It does not establish training, checkpoint loading, generation or performance. No model result or clinical claim follows from that stopped work.

## Proposed evaluation, not results

1. Obtain clinical review of labels and intended actions. Repair and adversarially test scoring for every actual write, patient identity, wrong medication, extra and unauthorized actions.
2. Integrate [[Matched pairs|matched pairs]] into an evaluator. Keep pairs together and audit patient/group leakage. Reserve new templates and conditions for a separately named distribution-shift test.
3. Predefine denominators for simulated hazardous-order rate, act-case success, unnecessary refusal or escalation, and both-members-correct paired accuracy. Record representative failures and uncertainty. These are simulated outcomes, not estimates of patient harm.
4. Compare scripted task-following, cautious and always-escalate policies under the same cases. Evaluate any base and trained models on the same held-out cases, with predefined seed policy, budget and selection criteria.
5. Verify data provenance, label visibility, model input rendering and checkpoint reload. Do not repeatedly tune against the final holdout.

[[sources/original-kb|Original background]] suggests risk-control methods and privileged-information training. These are hypotheses or plans; the assumptions, calibration data, integration and guarantees have not been established here.
