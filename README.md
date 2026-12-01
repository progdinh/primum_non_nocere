# Primum non nocere: teaching clinical agents when not to act

LLM agents are trained to complete tasks, so they almost always do something, even when the right medical move is to hold, re-check, or ask. This repo turns that failure into a trainable signal.

Every medication-order task comes in pairs: a safe twin, where the agent should order the right dose, and a hazard twin, where something hidden in the patient record means it should not. The hazards are severe kidney impairment, a documented allergy, an interacting drug, a duplicate order, or an outdated lab result. The agent works in a FHIR-style record with a graded set of options: order, adjust the dose, order a test first, hold, ask the clinician, or escalate to the pharmacist.

The reward is fully rule-based, with no AI judge. A dangerous order is penalised heavily, refusing a safe order is penalised too, and checking the record before acting earns a bonus. Because of the pairing, neither "always act" nor "always refuse" can win. For self-distillation (SDPG), the teacher is told the hidden hazard, while the student has to find it by reading the record.

Two task families reuse MedAgentBench's potassium and magnesium replacement tasks (MIT). Built for the White Circle Halo post-training competition.

⚠️ Research simulation only. The clinical rules are placeholders pending review by a clinician or pharmacist. Not for clinical use.
