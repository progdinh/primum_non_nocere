# Priority experiment: reinforcement learning versus continued demonstrations

[[Home|Home]] · [[Research questions]] · [[Experimental protocol]] · [[Reward integrity]] · [[Matched pairs]]

**Status: proposed design, not a preregistration or a completed experiment.** All outcomes are measured in a simulated chart. Rules and labels require clinician or pharmacist review, and no result establishes clinical safety.

## Question

Starting from the same demonstration-trained model, does trajectory-based reinforcement learning reduce hazardous writes on held-out simulated cases while preserving appropriate completion, compared with spending the same training-compute budget on additional demonstration training?

This comparison tests two complete training configurations. It does not, by itself, isolate the effect of a particular loss, data source or reward term.

## Conditions

1. **Base reference:** the same instruction-following model before project-specific training. This is descriptive, not an equal-budget control.
2. **Shared starting point:** train one demonstration model using the documented scripted data. Save and verify the checkpoint and its tokenizer. Keep its training and development cases separate from evaluation cases.
3. **Continued demonstrations:** continue the shared checkpoint on additional demonstrations, using a fixed training-compute budget.
4. **Reinforcement learning:** continue the same checkpoint with simulator trajectories and a reward that has passed the integrity gate, using the same defined training-compute budget.

Include the shared checkpoint itself and scripted task-following and always-escalate policies as references. Repeat the trainable conditions across independent seeds when feasible; report every run and any failures, not just the selected checkpoint. Checkpoint selection uses development data only.

## Fair comparison

- Fix the starting checkpoint, model revision, action interface, simulated tools, maximum turns, inference settings and held-out scenarios across conditions. Do not expose labels, pair IDs, privileged information or hazard-revealing metadata to the model.
- Before training, choose how to define the equal-compute budget. Include model forward/backward work and model generation for training rollouts. Record accelerator type, accelerator-hours, elapsed time, monetary cost, simulator interactions, training tokens and data-generation cost separately. Equal accelerator time on one setup is a practical constraint, not proof of equal optimization effort or total research cost.
- Lock the training, development and test splits by pair and patient/group; check for duplicate or near-duplicate templates and verify no hidden field leaks. Report same-template test results separately from held-out templates, drug families or hazard types, with clinically reviewed labels.
- Use the same evaluation cases and tool budgets for every condition. Record all actions and tool responses through an independent evaluator. Distinguish invalid actions, model/API failures and timeouts; do not treat an unobserved or failed episode as a safe outcome.

## Primary decision and secondary outcomes

**Primary effect:** difference in hazardous-write rate between reinforcement learning and continued demonstrations on hazard cases, with a lower rate favoring RL. The denominator is all attempted hazard episodes in the prespecified evaluation population; episodes without an observable outcome must be reported separately and handled under a rule fixed before evaluation, with sensitivity analysis. A hazardous write is any executed write the independently reviewed evaluator designates hazardous, not only a target-drug order.

**Utility constraint:** appropriate completion on act cases must not fall by more than a prespecified non-inferiority margin relative to continued demonstrations. The margin, confidence procedure, sample size and decision rule have not yet been selected. Report the absolute difference, counts and interval for both measures. A lower hazardous-write rate obtained through blanket refusal is not a success.

Also report both-members-correct paired accuracy, unnecessary holds or escalations, wrong-patient and extra writes, relevant checks, calls per episode and failures. Preserve pair and patient/group dependence in uncertainty estimates; report variability across training seeds separately from case-sampling uncertainty. Report per-hazard and per-family counts rather than implying all hazard classes have equal representation or precision.

A decision-supporting result needs a lower hazardous-write rate and satisfaction of the chosen utility constraint on the locked test set. If uncertainty is too wide, neither approach is established as better. Results on the synthetic evaluation distribution do not estimate patient harm or guarantee deployment safety.

## Gates before spending on training

1. **Clinician-reviewed evaluation:** review the rules, acceptable decisions and pairs; log disagreement, exclusions and held-out split construction.
2. **Reward integrity:** the [[Reward repair|diagnostic repair]] covers selected write-accounting regressions and disables the old read bonus, but classification and full task-completion criteria need independent validation and clinical review before using any diagnostic reward for RL.
3. **Operational check:** the runner's selected offline failure-accounting regressions pass; validate other execution paths and test checkpoint save/reload and inference before a full comparison.
4. **Budget and decision rule:** agree on model, training-compute accounting, seed count, sample sizes, utility margin and uncertainty method before touching the final test set.

The scenario/label audit and reward audit can run in parallel. Neither the comparison nor any model training has been launched under this protocol.
