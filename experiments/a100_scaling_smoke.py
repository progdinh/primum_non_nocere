#!/usr/bin/env python3
"""Bounded, synthetic Qwen3 data-parallel inference pilot; no patient data.

Requires torch, transformers, accelerate, huggingface_hub and qualia. Download
MODEL at REVISION into HF_HOME first. Run `python experiments/a100_scaling_smoke.py`
from the project root. Uses node-local PNN_PILOT_DIR (default ~/pnn-scaling-pilot)
for ephemeral raw responses; the runtime table retains aggregate measurements.
"""
import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

MODEL = "Qwen/Qwen3-14B"
REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"
PROMPT_COUNT = 16
MAX_NEW_TOKENS = 32
ROOT = Path(os.environ.get("PNN_PILOT_DIR", str(Path.home() / "pnn-scaling-pilot")))


def prompt_for(index):
    return ("Return only a JSON object with keys label and index. "
            f'Set label to "ok" and index to {index}.')


def valid_response(text, index):
    try:
        obj = json.loads(text)
    except (ValueError, TypeError):
        return False
    return isinstance(obj, dict) and obj.get("label") == "ok" and obj.get("index") == index


def worker():
    import torch
    import torch.distributed as dist
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(rank).eval()

    def generate(index):
        messages = [{"role": "user", "content": prompt_for(index)}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
        inputs = tokenizer(text, return_tensors="pt").to(rank)
        with torch.inference_mode():
            result = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                    pad_token_id=tokenizer.eos_token_id)
        output = result[0, inputs.input_ids.shape[1]:]
        return {"index": index, "input_tokens": int(inputs.input_ids.shape[1]),
                "output_tokens": int(output.shape[0]),
                "response": tokenizer.decode(output, skip_special_tokens=True).strip()}

    # A real output is serialized, read back, and validated before benchmarking.
    smoke = generate(0)
    if rank == 0:
        ROOT.mkdir(parents=True, exist_ok=True)
        smoke_path = ROOT / f"smoke-{world}.json"
        smoke_path.write_text(json.dumps(smoke), encoding="utf-8")
        restored = json.loads(smoke_path.read_text(encoding="utf-8"))
        if not valid_response(restored["response"], restored["index"]):
            raise ValueError(f"Smoke output failed JSON/semantic validation: {restored}")
        print(f"Smoke save/read/validate passed for {world} GPU(s)", flush=True)
    dist.barrier()
    torch.cuda.reset_peak_memory_stats(rank)
    torch.cuda.synchronize(rank)
    dist.barrier()
    start = time.time()
    results = []
    for index in range(rank, PROMPT_COUNT, world):
        results.append(generate(index))
        print(f"rank {rank}: completed prompt {index}", flush=True)
    torch.cuda.synchronize(rank)
    end = time.time()
    peak = torch.cuda.max_memory_allocated(rank) / (1024 ** 3)
    pieces = [None] * world
    dist.all_gather_object(pieces, {"start": start, "end": end, "peak": peak, "results": results})
    if rank == 0:
        items = sorted((item for part in pieces for item in part["results"]), key=lambda x: x["index"])
        assert [item["index"] for item in items] == list(range(PROMPT_COUNT))
        generation_seconds = max(p["end"] for p in pieces) - min(p["start"] for p in pieces)
        record = {"mode": f"{world}gpu", "model": MODEL, "revision": REVISION,
                  "gpu_count": world, "prompts": PROMPT_COUNT, "completed": len(items),
                  "input_tokens": sum(i["input_tokens"] for i in items),
                  "output_tokens": sum(i["output_tokens"] for i in items),
                  "generation_seconds": float(generation_seconds),
                  "setup_seconds": float(min(p["start"] for p in pieces) - float(os.environ["PILOT_LAUNCH_TIME"])),
                  "peak_vram_gib": float(max(p["peak"] for p in pieces)),
                  "parse_valid": sum(valid_response(i["response"], i["index"]) for i in items)}
        peaks = [part["peak"] for part in pieces]
        print("Per-device peak allocated GiB:", peaks, flush=True)
        (ROOT / f"peaks-{world}.json").write_text(json.dumps(peaks), encoding="utf-8")
        (ROOT / f"responses-{world}.json").write_text(json.dumps(items, indent=2), encoding="utf-8")
        (ROOT / f"result-{world}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        print("RESULT", json.dumps(record), flush=True)
    dist.destroy_process_group()


async def run_driver():
    import qualia
    ROOT.mkdir(parents=True, exist_ok=True)
    table = qualia.table("pnn-a100-scaling-pilot-v1", title="A100 synthetic inference scaling pilot")
    for world in (1, 8):
        result_path = ROOT / f"result-{world}.json"
        result_path.unlink(missing_ok=True)
        environment = os.environ.copy()
        environment["PILOT_LAUNCH_TIME"] = str(time.time())
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   "--nproc_per_node", str(world), str(Path(__file__).resolve()), "--worker"]
        print(f"Launching {world}-GPU pilot", flush=True)
        subprocess.run(command, check=True, env=environment, timeout=480)
        record = json.loads(result_path.read_text(encoding="utf-8"))
        receipt = await table.write([record], row_ids=[f"{world}gpu"])
        print("Table receipt:", receipt, flush=True)
    single = json.loads((ROOT / "responses-1.json").read_text(encoding="utf-8"))
    parallel = json.loads((ROOT / "responses-8.json").read_text(encoding="utf-8"))
    mismatches = [one["index"] for one, eight in zip(single, parallel) if one != eight]
    print("Output/token mismatches:", mismatches, flush=True)
    print("Table snapshot:", await table.read(), flush=True)
    if mismatches:
        raise RuntimeError(f"Inconsistent outputs between modes: {mismatches}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker()
    else:
        asyncio.run(run_driver())
