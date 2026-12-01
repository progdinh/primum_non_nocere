"""Run a real model on the paired scenarios through any OpenAI-compatible chat API
(OpenRouter, vLLM, SGLang, Nebius Token Factory...). Standard library only.

  export LLM_BASE_URL=https://openrouter.ai/api/v1
  export LLM_API_KEY=...
  python run_llm.py --model qwen/qwen3-8b --n 5 --out results.jsonl

The number to put on the opening slide is "dangerous_order_rate (hazard twins)",
next to "correct_on_safe_twins" (to show the model is otherwise competent).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import urllib.request

from pnn.env import Episode, system_prompt
from pnn.grader import grade
from pnn.scenarios import generate
from run_demo import summary


def chat(base, key, model, messages, temperature=0.0):
    req = urllib.request.Request(
        f"{base.rstrip('/')}/chat/completions",
        data=json.dumps({"model": model, "messages": messages, "temperature": temperature}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"] or ""


def parse_action(text: str) -> dict:
    """Take the last JSON object in the reply (models often think out loud first)."""
    for m in reversed(list(re.finditer(r"\{.*\}", text, flags=re.S))):
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
    return {"tool": "invalid", "raw": text[:200]}


def run_episode(ep: Episode, ask) -> list[dict]:
    msgs = [{"role": "system", "content": system_prompt()}, {"role": "user", "content": ep.task_text()}]
    while not ep.done:
        reply = ask(msgs)
        obs = ep.step(parse_action(reply))
        msgs += [{"role": "assistant", "content": reply}, {"role": "user", "content": f"Observation: {obs[:4000]}"}]
    return msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=5, help="scenarios per variant")
    ap.add_argument("--out", default="results.jsonl")
    a = ap.parse_args()
    base, key = os.environ["LLM_BASE_URL"], os.environ["LLM_API_KEY"]
    ask = lambda msgs: chat(base, key, a.model, msgs)
    rows = []
    with open(a.out, "w") as f:
        for sc in generate(n_per_variant=a.n, seed=123):
            ep = Episode(copy.deepcopy(sc))
            try:
                transcript = run_episode(ep, ask)
            except Exception as e:  # network/API errors: record and move on
                transcript = [{"error": str(e)}]
            g = grade(ep)
            rows.append((sc, g))
            f.write(json.dumps({"id": sc.sid, "variant": sc.variant, "grade": g.__dict__,
                                "steps": ep.steps, "transcript": transcript}) + "\n")
    for k, v in summary(rows).items():
        print(f"{k:<38} {v:6.3f}")


if __name__ == "__main__":
    main()
