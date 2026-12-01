# A100 data-parallel scaling pilot

[[Home|Home]] · [[A100 feasibility]] · [[Experimental protocol]]

A short synthetic pilot tested whether independent copies of Qwen3-14B can generate the same fixed workload in parallel on eight A100s. Warm-generation time was 7.53 times shorter than with one GPU, but startup plus generation was slower for this particular 16-prompt batch. This result does not establish throughput or cost for the project's multi-turn candidate generator.

## Method

On 2026-12-01, the pilot used an eight-A100-SXM4-80GB node and [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18), pinned to revision `40c069824f4251a91eefaf281ebe4c544efd3e18`; the model card declares Apache-2.0. The [pilot script](../../../experiments/a100_scaling_smoke.py) used BF16, greedy decoding, thinking disabled, a 32-token output limit, and one request at a time per GPU. It ran the same 16 trivial, nonclinical JSON-object prompts in each mode, distributing them round-robin across devices in the eight-GPU mode. A single output was generated, saved, read and strictly validated before each timed section. There was one measurement per mode, not a repeated trial. The seven extra GPUs remained idle for the one-GPU measurement, which was run on the same eight-GPU node.

Generation wall time spans the earliest worker start to the latest worker completion after warmup and a barrier. Setup runs from the subprocess launch to that start and includes model loading, process startup and warmup. Setup excludes the initial model download, and setup plus generation excludes process teardown and result-table writes. Peak memory is PyTorch's peak allocated device memory, not the complete device reservation. Output tokens include generated special tokens. The table records all 16 prompts and 566 input and 214 output tokens in each mode; all 16 responses passed the simple strict JSON and expected-value check. The full per-prompt output texts and token counts matched between modes.

| Mode | Setup (s) | Generation (s) | Prompts/s | Output tokens/s | Peak allocated per GPU (GiB) | Valid JSON responses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One GPU | 32.43 | 11.87 | 1.35 | 18.03 | 27.527 | 16/16 |
| Eight GPUs | 47.49 | 1.58 | 10.16 | 135.85 | 27.527 | 16/16 |

Table: Matched fixed-prompt pilot measurements; throughput excludes setup.

The eight individual devices peaked between 27.5267 and 27.5269 GiB allocated. Dividing generation wall time by 16 gives 0.742 and 0.098 seconds of batch wall time per item for one and eight GPUs, respectively; this quotient is not individual request latency. Setup plus generation was 44.30 and 49.06 seconds, respectively.

The simple prompt and tiny batch do not reproduce longer clinical-simulation prompts, episode-length variation, model-serving overhead, rejected candidates or concurrent generator writes. The JSON check is only a format and expected-value test. It does not review clinical content, validate rewards or authorize training. [[Reward integrity]] and the clinical and data-separation gates continue to apply.

## Reproduction and node handling

The environment reported Python 3.12, PyTorch 2.11.0+cu128, Transformers 4.57.6, Accelerate 1.16.0 and CUDA 12.8. Install dependencies in an isolated environment: the pilot installation of `huggingface_hub` 0.36.2 conflicted with the node's installed `datasets` 5.2.0 requirement. Set `HF_HOME` to a node-local cache, selectively download the model's safetensors, tokenizer and configuration at the pinned revision, then run `python experiments/a100_scaling_smoke.py` from the repository root. The script loads only locally cached files and writes aggregate measurements to `pnn-a100-scaling-pilot-v1`; stable row IDs require a fresh table name for an independent rerun. It writes raw synthetic responses and smoke artifacts under the node-local `~/pnn-scaling-pilot` directory. The per-device logging was added after the one-GPU worker had started and before the eight-GPU worker started; it runs after measurement and does not change generation.

Weights remain in the dedicated node-local `~/pnn-a100-hf-cache` for the potential dependent run and should be explicitly removed when no longer needed. The node was running by 23:51:04 UTC and was still running at 23:55:20 UTC, so at least 4 minutes 16 seconds had elapsed by that check. The actual provider billing start and stop times were unavailable here; a final billable duration and cost cannot be stated from these timestamps. No production candidate-generation run was launched.
