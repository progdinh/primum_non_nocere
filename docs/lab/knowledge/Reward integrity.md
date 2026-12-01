# Reward integrity

[[Home|Home]] · [[Simulation and scenarios]] · [[Decisions and risks]]

The [historical reward audit](Reward%20audit.md) found that the old grader credited irrelevant reads and failed to account for several committed writes. The [conservative repair](Reward%20repair.md) disables the unvalidated check bonus and records unclassified or incomplete episodes with no numeric reward. Its `dangerous` field can be unknown, while a known simulated hazard remains visible even after a later failure.

The revised rules are narrow diagnostic checks, not a validated measure of clinical safety. In particular, `decision_correct` does not establish that all task instructions or relevant chart checks were completed, and the evaluation is not independent of the scenario generator. See [[Reward repair]] and [runner migration notes](../../runner-repair.md).

Do not use the current score as a validated reinforcement-learning reward. Review intended actions and clinical rules with a clinician or pharmacist, specify and independently validate full task completion and write classification, and retain the gates in [[Training comparison]]. Log changes in the existing [reward change ledger](../reward-log.md) with the affected comparisons.
