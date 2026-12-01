"""Run scorer regressions and optionally capture individual test outcomes in Qualia.

From repository root: PYTHONPATH=. python audits/verify_reward_repair.py
Pass --capture only in an environment with the Qualia client available.
"""
from __future__ import annotations

import argparse
import asyncio

import pytest


class TestCollector:
    def __init__(self):
        self.records = []

    def pytest_runtest_logreport(self, report):
        if report.when == "call" or (report.when in {"setup", "teardown"} and report.failed):
            self.records.append({"test": report.nodeid, "phase": report.when, "outcome": report.outcome})


async def capture(records):
    import qualia
    table = qualia.table("pnn-reward-repair-release-20261201", title="Reward repair release regression outcomes")
    row_ids = [f"{row['test']}:{row['phase']}" for row in records]
    receipt = await table.write(records, row_ids=row_ids)
    print("Evidence receipt:", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--test", help="One pytest node ID; useful for adding a new evidence row")
    args = parser.parse_args()
    collector = TestCollector()
    tests = [args.test] if args.test else ["tests/test_reward_integrity.py", "tests/test_pnn.py",
                                           "tests/test_prepare_sft.py", "tests/test_pairs.py"]
    code = pytest.main(["-q", *tests], plugins=[collector])
    if args.capture and collector.records:
        asyncio.run(capture(collector.records))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
