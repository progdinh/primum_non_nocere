# PNN research knowledge base

**Research simulation only. Not for clinical use.** The rules, thresholds and expected decisions require review by a clinician or pharmacist. Scores from this simulator do not establish patient safety.

Primum non nocere (PNN) studies when an agent should act, inspect a record, hold, or seek help on simulated medication-order tasks. This vault is framework-independent and records the distinction between implemented behavior, checks, hypotheses and open questions. The snapshot is dated 2026-12-01; see [[Run log]] for changes and maintenance guidance.

## Notes

- [[Project scope]] explains the research question, boundaries and evidence hierarchy.
- [[Research questions]] proposes testable hypotheses, comparisons, metrics and research gates.
- [[Training comparison]] specifies the prioritized RL versus continued-demonstration experiment.
- [[Simulation and scenarios]] describes the mock chart, tasks and available actions.
- [[Supervised data]] describes scripted demonstrations and their limitations.
- [[Matched pairs]] describes controlled perturbations and splitting requirements.
- [[Scenario audit]] records reproducible pairing, leakage and split checks.
- [[Scenario identity repair]] and [[Split isolation repair]] document targeted fixes and their remaining limits.
- [[Clinical review brief]] collects source-linked questions for clinician or pharmacist review.
- [[Reward integrity]] explains known scoring vulnerabilities and why the reward is not ready for reinforcement learning.
- [[Reward audit]] records adversarial scoring and failure-accounting checks before repair.
- [[Reward repair]] and the [runner guide](../../runner-repair.md) describe the revised diagnostic interfaces and limitations.
- [[A100 feasibility]] and [[A100 scaling]] record bounded inference-format and data-parallel scaling pilots.
- [[Experimental protocol]] separates completed checks from proposed experiments.
- [[Decisions and risks]] records current choices and unresolved gates.
- [[Run log]] provides a dated snapshot and update instructions.
- [[sources/original-kb|Original background]] is an exact, user-approved historical copy containing personal background and inherited claims. Review it before public release. Its contents have not all been verified.

Repository links are relative to each note and assume this `docs/lab/knowledge` directory remains in the repository. Obsidian-style wiki links connect the notes without requiring plugins. The existing [lab records](../experiments.md) remain unchanged and contain historical competition-era plans and results; check their dates and provenance before relying on them.
