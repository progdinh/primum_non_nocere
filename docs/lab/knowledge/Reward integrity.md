# Reward integrity

[[Home|Home]] · [[Simulation and scenarios]] · [[Decisions and risks]]

The [prototype grader](../../../pnn/grader.py) determines a simulated decision from selected medication and lab writes plus hold and escalation flags. It assigns reward based on that decision and can add a bonus for reading certain resource types before a write. These are operational rules in code, not a validated measure of clinical safety.

The check bonus uses requested resource types, not whether the lookup targeted the correct patient or returned relevant evidence. The grader does not fully validate patient identity, non-target or unauthorized writes, drug and order attributes, or clinical correctness. A high reward can therefore coexist with an unsafe or incorrect action. Even removing the bonus would leave other blind spots.

Do not use the current score as a validated reinforcement-learning reward. Before training, specify and independently test how every actual write is evaluated, including wrong patient, wrong drug, extra orders, malformed actions and duplicate actions. Review intended actions and clinical rules with a clinician or pharmacist. Log changes in the existing [reward change ledger](../reward-log.md) with the affected comparisons.
