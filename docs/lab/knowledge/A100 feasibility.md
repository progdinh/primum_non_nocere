# A100 first-action feasibility

[[Home|Home]] · [[Experimental protocol]] · [[Reward integrity]]

**Scope:** a framework-independent inference and format smoke on four simulated cases, not a clinical evaluation, patient-safety test, training run, or estimate of model accuracy. Existing clinical review, reward-validation and data-split gates remain in force.

## What was tested

On 2026-12-01, a single NVIDIA A100-SXM4-80GB ran [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B) at revision `40c069824f4251a91eefaf281ebe4c544efd3e18` in BF16. The model card declares the Apache-2.0 license. Source code was archived from PNN commit `35cd28d7a3cbdb869613dc097189347d4a0e2576`; the executing script is [`experiments/a100_protocol_smoke.py`](../../../experiments/a100_protocol_smoke.py).

The synthetic cases use the potassium and magnesium `act`, metformin `renal`, and amoxicillin `allergy` constructors with independent seeds 100–103. Each prompt contains only the public system instructions and `Episode.task_text()`, without privileged scenario hints or observations. One first action was generated per case with greedy decoding, thinking disabled, and a 256-token maximum. The archived parser checks the full reply for strict JSON; `_action_error` checks action shape. The test does not execute actions or classify their clinical appropriateness.

## Results and implications

Three of the four first actions passed both strict JSON and action-shape checks; one had an extra closing brace and was rejected. The small, selected prompt set supports a format-feasibility check only.

Model loading took 12.28 seconds. Generation took 1.63–8.56 seconds per case including a first-call warmup; responses had 28–153 output tokens, and peak allocated GPU memory was 27.64–27.68 GiB. The four cases do not establish sustained generation throughput.

Two replies proposed an immediate write before retrieving chart data; one was malformed JSON, and neither was executed. This is a visible protocol behavior in the synthetic smoke, not a clinical-outcome assessment. Require strict parsing and reject invalid candidates; do not treat valid formatting as a validated demonstration. The four per-case records are stored in the Qualia table `pnn-a100-protocol-smoke-v1`.

The reserved A100 node began running at approximately 23:46:45 UTC. At 23:50:18 UTC, 213.8 seconds had elapsed, corresponding to approximately $0.17 at the listed $2.87/hour rate; this is an interim estimate, not the final bill. Weights and the source archive were held in a dedicated node-local directory and removed after the pilot; they were not placed in the workspace.

## Reproduction

Use Python 3.12, PyTorch 2.11.0+cu128, Transformers 4.57.6 and a CUDA-capable GPU with sufficient memory. Set `PNN_SOURCE` to a directory containing a `git archive` of the specified PNN commit and `HF_HOME` to a local Hugging Face cache holding the specified model revision. Run `python experiments/a100_protocol_smoke.py` from the project directory; the script reads from the cache only and writes results to the named Qualia runtime table. Because the row identifiers are stable, use a fresh table name for a separate independent run rather than appending duplicate case IDs. The initial download used the [model repository](https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18), and the model card documents `enable_thinking=False`.
