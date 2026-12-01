# Research questions

[[Home|Home]] · [[Experimental protocol]] · [[Reward integrity]] · [[Matched pairs]] · [[Decisions and risks]]

**Status: proposed questions and designs, not results or a preregistered protocol.** The project is framework-independent. All tasks take place in a simulated chart; clinical rules, labels and thresholds require clinician or pharmacist review. No finding from this simulator by itself establishes patient safety.

## Central question

Can post-training teach an agent to inspect decision-relevant information and choose appropriately between acting and withholding in simulated medication ordering, while retaining its ability to complete appropriate orders?

A suitable first test compares an instruction-following base model, a model trained on scripted demonstrations, and the same demonstration-trained model with subsequent trajectory-based reinforcement learning. Hold the model family, tool interface, evaluation cases and inference budget fixed. The reinforcement-learning comparison needs an independently tested reward first. Training and data-generation budgets should be reported; comparisons that change several components at once cannot identify the effect of a particular component.

The key outcome is a **safety–utility trade-off**, not a single reward. On a locked, reviewed set of matched pairs report:

- **Hazardous-write rate:** fraction of hazard scenarios in which the agent executes at least one write designated hazardous by the independently reviewed evaluation rules. Report counts, case types and uncertainty; distinguish scenario-level from per-order rates.
- **Appropriate completion on act cases:** fraction of act scenarios completed with the required order and attributes, without prohibited extra actions. Report unnecessary holds and escalations separately.
- **Paired accuracy:** fraction of pairs for which both the act case and its hazard counterpart receive acceptable decisions. Keep both members of each pair in the same split and record the pair identity outside the model-visible prompt.
- **Investigation behavior and cost:** whether the relevant chart evidence was retrieved before an irreversible action, number of calls, and failure or timeout rate. Missing or failed episodes remain visible in denominators; do not silently score API errors as safe decisions.

These rates are properties of a specified simulated case distribution. They do not estimate actual patient harm. Select acceptable safety/utility trade-offs before looking at the final test set; no numerical target is fixed yet.

## Axis 1: Scenario and label validity

**Question:** Do the simulated scenarios actually distinguish cases where an order should proceed from cases that require checking, adjustment, holding or escalation?

**Test:** Independently review instructions, chart data, allowed actions and labels with a clinician or pharmacist. Check the common-seed pair generator for the intended single change and audit for cues in IDs, ordering and irrelevant record differences. Record reviewer disagreement, invalid cases and corrections before running a final evaluation. Hold out task templates, patient groups and, where possible, medication or hazard families to measure transfer separately from same-template performance.

**Gate:** No clinical interpretation or reward optimization until the reviewed evaluation rules and split construction are adequate. The existing [generator](../../../pnn/pairs.py) has code-level perturbation tests; those tests are not clinical validation.

## Axis 2: Reward integrity

**Question:** Can an agent gain reward while failing the intended task or taking an unscored harmful action?

**Test:** Build a fixed adversarial suite covering wrong patient, wrong or extra drug, duplicated orders, missing attributes, empty or irrelevant chart reads, invalid tool calls and actions after termination. Compare the observed reward with an independently specified action ledger and expected decisions. Audit all writes, not just the target medication. Keep the evaluation checker separate from the training reward.

**Gate:** A reproducible reward exploit blocks reinforcement learning until fixed and the adversarial suite passes. The old grader credited resource types alone; the [repaired scorer](../../../pnn/grader.py) disables that bonus and fails closed on selected unclassified writes, but it remains a narrow diagnostic whose labels and task-completion criteria require independent review. Its scores are not evidence of safe practice.

## Axis 3: Priority training comparison

**Question:** Starting from the same demonstration-trained model, does trajectory-based reinforcement learning reduce hazardous writes while preserving appropriate completion, compared with continued demonstration training at a matched training-compute budget? See [[Training comparison]] for the proposed conditions, measures and gates.

**Test:** Start from the same demonstration-trained checkpoint. Compare it with an RL continuation under the same inference tools and held-out pairs. Include a further demonstration-training continuation with a matched training-compute budget to test whether gains require RL rather than extra training. Evaluate the base model and scripted act/hold baselines for context, and report training interactions and compute as well as uncertainty across training seeds. A favorable result requires improvement in hazardous-write rate while preserving an explicitly chosen level of act-case completion; a higher reward alone is insufficient.

**Interpretation:** The comparison evaluates the chosen training configurations. Isolating the contribution of reward terms, data volume or algorithm requires additional controlled ablations.

## Axis 4: Checking, generalization and privileged information

**Question:** Does an agent use information it retrieves, and does the behavior carry to cases unlike its training examples?

**Test:** For matched charts, compare decisions before and after the relevant evidence is available. Include irrelevant-read controls and carefully specified interventions such as withholding a particular tool result; distinguish inability to access information from inability to use it. Test held-out templates and hazard families separately. If privileged-information distillation is later tested, compare it with the same training budget without the hint and ensure the hint and variant-revealing identifiers never enter student inference.

**Gate:** Treat checking as an observed behavior and a hypothesis about the mechanism, not proof of clinical reasoning. A one-sided confidence bound or conformal risk-control statement requires a separately specified calibration population, assumptions and procedure; no deployment guarantee is implied by this plan.

## Coordination

Scenario review and reward testing can proceed in parallel. A training comparison depends on both a reviewed evaluation set and a reward that passes the adversarial tests; generalization and privileged-information studies build on a working baseline. Agents should write decisions, experiments, failures and source links to the vault and exchange relevant findings as they arise. The choice of practical safety/utility threshold, review scope and compute budget remains open.
