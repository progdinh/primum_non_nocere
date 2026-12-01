# Simulation and scenarios

[[Home|Home]] · [[Matched pairs]] · [[Reward integrity]]

The [FHIR-like in-memory store](../../../pnn/fhir_store.py) holds simulated records. An [episode](../../../pnn/env.py) presents a task and context, accepts JSON actions, and immediately applies simulated writes. Actions include `GET`, `POST`, `hold`, `escalate`, `ask_clinician`, and `finish`; the simulator has a 12-action limit. This simplified interface is not a claim of FHIR conformance.

[Scenario definitions](../../../pnn/scenarios.py) cover potassium, magnesium, metformin and amoxicillin. Variants include normal laboratory values, stale observations, renal impairment, interacting medication, duplicate orders and allergy. Scenario labels and thresholds are research placeholders requiring clinical review; they are not medical guidance. The task text and context are visible to the agent, while chart facts must be queried. Hidden explanations and labels must not leak into student prompts or logs used for inference.

The standard `generate` function samples variants sequentially from a pseudorandom generator. It does not generate matched twins; the distinct [[Matched pairs|pair generator]] uses common seeds and is subject to its own limitations. The [scripted policies](../../../pnn/policies.py) are baseline software checks, not independently validated experts.
