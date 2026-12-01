# Historical demonstration snapshot

The JSONL files and manifest in this directory were generated before the conservative scoring repair. They use the earlier order representation, have not been clinically reviewed, and do not establish patient- or group-level separation. They are retained for audit and should not be used for training as though validated.

The current balanced `prepare_sft.py` generator intentionally stops on the standalone potassium stale-lab recheck because its timing is unspecified. The script fails before writing output, so pre-existing files at a requested output path remain unchanged and must not be mistaken for newly generated data. Do not silently drop the case; review the task and resolve the split-leakage issues described in [Supervised data](../../docs/lab/knowledge/Supervised%20data.md) and [Scenario audit](../../docs/lab/knowledge/Scenario%20audit.md) first.
