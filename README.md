# Primum non nocere: teaching clinical agents when not to act

This research project studies whether language-model agents can learn to check for relevant information before taking an irreversible action, while still completing appropriate tasks. Its first setting is simulated medication ordering in a mock clinical record.

The prototype provides an in-memory FHIR-like store, synthetic scenarios and scripted policies. A separate matched-pair generator constructs a safe ordering scenario and a hazard variant from the same random seed. The original scenario generator samples variants independently; it does not produce matched pairs. The simulated hazards include stale observations, impaired renal function, interacting or duplicate medications, and a documented allergy.

The current rule-based grader is a prototype. It does not validate all orders or patient identities, and its check bonus can be triggered by an irrelevant query. These gaps must be addressed before the score is used for reinforcement learning or interpreted as evidence of safety. Supervised examples are scripted demonstrations, not clinician-verified labels. See the [research knowledge base](docs/lab/knowledge/Home.md) for methods, experiments and open questions.

Two task families reuse MedAgentBench's potassium and magnesium replacement tasks; source provenance and applicable licensing still need verification. The research design is independent of any particular model-training framework.

⚠️ Research simulation only. The clinical rules are placeholders pending review by a clinician or pharmacist. Not for clinical use.
