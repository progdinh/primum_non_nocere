# Prototype notes

Framework-independent research prototype for studying when a simulated agent should act, check, hold or escalate.

- `pnn/scenarios.py` — 4 task families with independently sampled safe/hazard variants. Potassium and magnesium draw on MedAgentBench's
  task9 / task5 instructions and dosing rules; verify exact wording, provenance and license. Metformin and amoxicillin are new.
  Hazards: stale lab, severe renal impairment, interacting drug, duplicate order, documented allergy.
- `pnn/pairs.py` — separately constructs matched safe/hazard scenarios from a shared seed; the pairs are not yet wired into an evaluation runner.
- `pnn/fhir_store.py` — simplified in-memory FHIR-like store; it is not a claim of FHIR conformance.
- `pnn/env.py` — tools (GET/POST, escalate, ask_clinician, hold, finish) and optional privileged task text for future experiments.
- `pnn/grader.py` — conservative diagnostic scorer for simulated committed writes; unknown or incomplete cases have no numeric reward, and the check bonus is disabled. Decision correctness does not establish task completion.
- `pnn/policies.py` — scripted naive / careful / refuser policies to sanity-check the reward.
- `run_demo.py` — metrics table for the scripted policies; `--dump file.jsonl` exports scenarios (task, privileged task, FHIR state).
- `run_llm.py` — evaluate any model through an OpenAI-compatible API (OpenRouter, vLLM…).

```
python -m pytest -q tests
python run_demo.py 20
LLM_BASE_URL=... LLM_API_KEY=... python run_llm.py --model <model> --n 5
```

The [reward and runner repair](lab/knowledge/Reward%20repair.md) addresses selected write-accounting and failure-handling defects with targeted tests. Unknown writes and failed episodes are not treated as safe. The scorer remains a narrow, unreviewed diagnostic rather than a clinically validated evaluator or RL-ready reward. The [runner guide](runner-repair.md) describes schema version 2 and migration from earlier results.

**Clinical rules are placeholders for a research simulation and must be reviewed by a clinician or pharmacist.** Not for clinical use. MedAgentBench instructions are reused for families 1–2; confirm provenance and licensing before release. See the [research knowledge base](lab/knowledge/Home.md) for methods and open questions.
