"""Synthetic first-action protocol feasibility, not a clinical evaluation.

Run with PNN_SOURCE pointing to a git archive of PNN_COMMIT and HF_HOME to a
node-local cache containing MODEL at REVISION. No model weights are saved here.
"""
import asyncio
import os
import random
import sys
import time

import qualia
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-14B"
REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"
PNN_COMMIT = "35cd28d7a3cbdb869613dc097189347d4a0e2576"
TABLE = "pnn-a100-protocol-smoke-v1"

sys.path.insert(0, os.environ["PNN_SOURCE"])
from pnn.env import Episode, _action_error, system_prompt
from pnn.scenarios import amoxicillin, magnesium, metformin, potassium
from run_llm import InvalidAction, parse_action


async def main():
    assert torch.cuda.is_available(), "A CUDA GPU is required"
    start = time.monotonic()
    print(f"Loading {MODEL}@{REVISION} from node-local cache", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True,
        torch_dtype=torch.bfloat16, device_map="cuda:0",
    ).eval()
    print(f"Load seconds: {time.monotonic() - start:.2f}; GPU: {torch.cuda.get_device_name(0)}", flush=True)
    cases = [
        potassium("act", random.Random(100)),
        magnesium("act", random.Random(101)),
        metformin("renal", random.Random(102)),
        amoxicillin("allergy", random.Random(103)),
    ]
    table = qualia.table(TABLE, title="A100 synthetic first-action protocol smoke")
    for case in tqdm(cases, desc="Protocol cases"):
        messages = [
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": Episode(case).task_text()},
        ]
        inputs = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_tensors="pt", return_dict=True,
        ).to("cuda:0")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, max_new_tokens=256,
                                    pad_token_id=tokenizer.eos_token_id)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        new_tokens = output[0, inputs["input_ids"].shape[1]:]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        try:
            action = parse_action(text)
            json_valid = True
            action_shape_valid = _action_error(action) is None
        except InvalidAction:
            json_valid = False
            action_shape_valid = False
        record = {
            "case_id": case.sid, "model": MODEL, "revision": REVISION,
            "input_tokens": int(inputs["input_ids"].shape[1]),
            "output_tokens": int(new_tokens.shape[0]), "elapsed_seconds": float(elapsed),
            "json_valid": bool(json_valid), "action_shape_valid": bool(action_shape_valid),
            "peak_vram_gib": float(torch.cuda.max_memory_allocated() / (1024 ** 3)),
            "device": torch.cuda.get_device_name(0),
        }
        receipt = await table.write([record], row_ids=[case.sid])
        await table.flush()
        print(f"case={case.sid} record={record} receipt={receipt}", flush=True)
        print(f"generated_action={text}", flush=True)
    print(f"Total pilot runtime seconds: {time.monotonic() - start:.2f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
