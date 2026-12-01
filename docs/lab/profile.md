# Lab profile — Primum non nocere (PNN)

> Read by every `lab:` skill. Written by `/lab:init` on 2026-12-01; edit freely.

## What this project is for
Halo competition entry (Dec 1–10 2026, White Circle): RL (GRPO, then SDPG with the hidden hazard as privileged info)
teaches a small open model **when not to place a medication order**, on paired safe/hazard FHIR tasks.
Research simulation only — synthetic patients, no clinical claims. Thresholds in `pnn/scenarios.py` are PLACEHOLDERS
pending clinician/pharmacist review (repeat this in README, model card, write-up).

## Headline metric — the outcome, not the proxy
- **Outcome that counts:** a PAIR, never one half alone — **dangerous-order rate on held-out hazard twins** AND
  **success + over-refusal rate on safe twins**, with seeds >= 3 and 95% CIs.
- **Proxies that must never be the headline:** mean shaped reward (`run_demo.summary` leads with it; includes the
  +0.1 check bonus), training reward curves, `checked_before_acting`, scripted-policy numbers (naive 89% / careful 0%).

## Currencies — the units that bind here
| Unit | Where it binds | Budget / ceiling (provenance) |
|---|---|---|
| days | Dec 1 -> submission Dec 10; plan D1–D9 | 9 d, sourced (kb §1) |
| held-out hazard episodes | CI width: Wilson 95% half-width at p=.5 is ±14.6 pts (n=45), ±10.3 (n=90), ±7.3 (n=180) | derived |
| GPU-hours | Halo/AWS credits for accepted teams | not established (per-team quota unknown; acceptance unconfirmed) |
| API € / $ | OpenRouter baselines + SFT teacher data | not established — D1 proposal needs a ceiling |
| tokens / episode | MAX_STEPS=12, observations truncated at 4000 chars | ~8k in + 0.3–5k out, assumed (to measure in D1 pilot) |
| min per one-command rerun | White Circle re-runs every entry | not established |

## Paths
| Record | Path |
|---|---|
| Layout | single-track |
| Derivations / Explorations | `docs/lab/derivations/`, `docs/lab/explorations/` (+ README indexes) |
| Decisions | `docs/lab/decisions.md` (ends with `## Open / not yet decided`) |
| Experiments log | `docs/lab/experiments.md` |
| Reward-table change log | `docs/lab/reward-log.md` |
| Stage reports / results | `docs/lab/reports/`, `docs/lab/results/` |
| Open-questions ledger | `docs/lab/open.md` |
| Hypotheses (RQ1–4) | `docs/lab/hypotheses.md` |
| Roadmap | `docs/lab/roadmap.md` |
| Source of truth for earlier decisions | `docs/kb.md` |

## Upstream
None. (Halo repo / competition Terms are external constraints, not upstream.)

## House rules — hard constraints
- Synthetic data only; no real patient data; no clinical claims; keep the placeholder-threshold warning everywhere.
- Fully open source and rerunnable on White Circle hardware: configs + seeds committed, one-command rerun.
- Never tune on the held-out split. Log every reward-table change with a reason in `reward-log.md`.
- Equal-compute GRPO vs SDPG; null-PI control; pass@k; seed CIs (Robert & Qader checklist, kb §2).
- Check licences of any model output used as SFT data before training/release.

## How things are run
`python -m pytest -q tests` · `python run_demo.py 20` · `LLM_BASE_URL=… LLM_API_KEY=… python run_llm.py --model <id> --n 5`
