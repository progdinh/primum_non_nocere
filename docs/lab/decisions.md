# Decisions
Each entry: date · decision · why · what would reverse it. Newest at the bottom, above the open list.

## 2026-11-28 — Focus: clinical "primum non nocere" agent (from kb §4c-ter)
Narrowed from the general "learn when not to act" idea to medication orders. Why: need evidenced (MedQAbstain, NOHARM), judge-aligned (White Circle = AI control), reward fully rule-checkable. Reverse if: Halo cannot run multi-turn envs on the chosen family by D2.

## 2026-12-01 — Lab initialised; prototype copied from ~/Downloads/pnn.zip into the repo
Repo was empty on init; code and docs/kb.md were copied in, not git-initialised.

## Open / not yet decided
- Base model + Halo track (Nemotron vs Gemma) — decide end of D1.
- Held-out split: which hazard type and which family (see open.md).
- Whether SDPG privileged text may contain the action ("escalate") or facts only.
