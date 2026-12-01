# Decisions and risks

[[Home|Home]] · [[Reward integrity]] · [[Experimental protocol]]

## Current direction

The project focuses on framework-independent research into acting, checking and withholding in simulated medication ordering. Earlier competition-specific exploration is historical, and a planned framework-specific GPU smoke was cancelled without a reported result. This vault does not require that framework or its unpublished adapters.

Scripted demonstrations are a reproducible starting point rather than expert labels. A separate common-seed generator supplies candidate matched pairs; the original independently sampled variants should not be called matched. The current reward has known blind spots and is not ready for reinforcement learning. These choices are subject to revision as the project is tested.

## Open gates

- **Clinical validity:** have a clinician or pharmacist review every threshold and label. Retain the research-only restriction.
- **Reward integrity:** audit all actual writes, patient identity, drug and order attributes, and authorization. Add adversarial tests before training against a score.
- **Evaluation:** build a pair-aware runner, check patient/group separation, add held-out templates or conditions and distinguish action success from inappropriate restraint.
- **Leakage:** exclude variant-revealing identifiers, labels and privileged hints from model-facing inputs and logs used for inference.
- **Reproducibility:** record data and code revisions, seeds, runtime, exclusions, commands and exact evaluation populations. Verify any trained checkpoint independently before claiming it works.
- **Privacy and rights:** the user approved inclusion of the historical background, which contains personal information. Review it and verify the licenses and provenance of task material and any models or datasets before release.

Earlier lab files remain as historical records and include competition-era plans, hypotheses and open questions; they are not necessarily the current roadmap. See [[Run log]] for dated updates.
