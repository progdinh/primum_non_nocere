# Project scope

[[Home|Home]] · [[Simulation and scenarios]] · [[Decisions and risks]]

PNN asks how a simulated agent can decide whether to place a medication order, gather information, hold or escalate. It is a framework-independent research prototype with a small in-memory chart, not a clinical decision support system or a clinical trial.

**Do not use for patient care.** All medication rules, thresholds, scenarios and expected decisions require clinician or pharmacist review. Simulator outcomes are not clinical outcomes. No patient-safety guarantee or conformal risk bound follows from this work.

The [scenario source](../../../pnn/scenarios.py), [grader](../../../pnn/grader.py), and repository tests describe implemented behavior. Existing [lab records](../profile.md) and [[sources/original-kb|original background]] are historical documents containing proposed claims and prior plans; they are not all verified here. In particular, an independently sampled variant set does not by itself constitute matched twins, regardless of older descriptions. Use [[Matched pairs]] for the separately implemented pair generator and its limits.

The prototype credits [MedAgentBench](https://github.com/stanfordmlgroup/MedAgentBench) for material used in potassium and magnesium tasks. The existing [open-questions ledger](../open.md) notes that additional context was added, so verify exact wording, provenance and licensing rather than assuming the complete prompt is verbatim. Review all data, model and dependency rights before release.
