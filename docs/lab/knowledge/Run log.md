# Run log

[[Home|Home]] · [[Experimental protocol]] · [[Decisions and risks]]

## 2026-12-01: research snapshot

- The repository contains a simulated chart and scenario generator, scripted policies, a prototype grader, replay-checked demonstration generation, and a separate matched-pair generator with tests. See [[Simulation and scenarios]], [[Supervised data]] and [[Matched pairs]].
- Repository checks reported `13 passed` for `python -m pytest -q tests`; `python run_demo.py 1` and one-example-per-variant SFT data generation to a temporary output directory also ran. These are small software checks, and scripted-policy metrics are not clinical or model performance.
- Resource-type-only checking and incomplete validation of actual writes limit the grader. Review and adversarial testing remain prerequisites for training on its reward; see [[Reward integrity]].
- Earlier lab records and [[sources/original-kb|original background]] contain proposed research claims, reported scripted-policy figures and competition-era plans. They are retained for context, not promoted here to verified model results. Ordinary generated variants are not paired evaluations.
- A framework-specific GPU smoke was cancelled before an outcome was reported. No completed training run, checkpoint verification, model inference or held-out performance is asserted here.

## 2026-12-01: proposed research questions

Drafted [[Research questions|a framework-independent research agenda]] covering scenario and label validity, reward integrity, training comparisons, checking behavior and transfer. The questions and gates are proposals; the safety–utility threshold, review scope and compute budget remain undecided. No experiment was launched.

## 2026-12-01: priority training comparison

Prioritized [[Training comparison|RL versus continued demonstrations]] from a shared demonstration-trained checkpoint, with a matched training-compute budget and separate hazardous-write and appropriate-completion measures. This remains a proposal; clinician review, reward integrity, failure handling and an agreed utility margin precede model training.

## 2026-12-01: scenario construction audit

The [[Scenario audit]] reproduced model-visible resource-ID shifts in sampled matched pairs and a synthetic patient-ID alias accepted across SFT splits. It also checked normalized pair perturbations, deterministic replay and input-boundary risks; its proposed repairs have not been applied and clinical validity remains unreviewed.

## 2026-12-01: reward and evaluation audit

The [[Reward audit]] reproduced incorrect grades for selected malformed or extra simulated writes and failure-accounting errors in the model runner. It includes an executable case suite and synthetic traces; its deliberately selected cases are not a population failure rate. Repairs and clinical review remain outstanding.

## 2026-12-01: conservative scorer and runner repair

The [[Reward repair]] scores immutable committed-write snapshots, leaves unclassified or incomplete rewards unset and disables the unvalidated check bonus. The [runner](../../runner-repair.md) preserves partial actions and writes while separating unobserved failures from observed decision metrics. Targeted synthetic regressions and an offline CLI integration test cover the repaired paths; this does not establish full task completion, clinical validity or RL readiness. Balanced demonstration generation now fails closed on an unspecified standalone recheck, while prior data remains a historical snapshot. Scenario identifier and split issues remain open.

## 2026-12-01: mixed-outcome accounting check

Added an offline regression combining observed, failed and unclassified synthetic episodes. It checks that each reported rate uses its own known-value denominator and that a known hazard from an unobserved episode remains visible separately; see `test_mixed_outcome_summary_uses_explicit_metric_denominators` in [runner tests](../../../tests/test_runner_repair.py).

## 2026-12-01: clinical review preparation

Prepared a [[Clinical review brief|source-linked reviewer packet]] covering task instructions, formulations, missing data and known label conflicts. It records questions for a clinician or pharmacist, not clinical sign-off or approved labels.

## 2026-12-01: scenario identity and split repair

The [[Scenario identity repair]] aligns shared-record and repeated-write IDs for the tested synthetic pairs while preserving sampled non-ID scenario semantics. The [[Split isolation repair]] validates synthetic pair and patient/group assignments before rendering or writing. These targeted checks do not establish clinical validity, real-patient separation or absence of all shortcuts; full balanced export remains blocked on the unreviewed standalone recheck.

## 2026-12-01: GPU inference pilots

The [[A100 feasibility|single-A100 first-action smoke]] checked format on four synthetic prompts without executing actions. The [[A100 scaling|data-parallel pilot]] compared one versus eight A100s on 16 identical short nonclinical prompts; its warm-generation timing does not establish cost or throughput for multi-turn trajectory generation. Neither pilot reviewed clinical correctness or trained a model.

## Maintaining the log

For each substantive run, add a dated entry with the code and data revision, commands, dataset and split, environment, seed, hardware and cost when applicable, outcome or failure, artifact paths, verification performed, metrics with denominators, and remaining limitations. State clearly whether a result is a proposal, software check, scripted baseline or model evaluation. Update topical notes if later work supersedes a claim; retain dated history. Link to repository files with relative paths. Do not include credentials, model weights, caches or privileged trajectories in this vault.
