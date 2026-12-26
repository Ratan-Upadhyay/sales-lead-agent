"""Compare the agent with human labels. Run: python -m agent.evaluate [--claude]"""

import csv
import sys

from agent.extract import with_claude, with_patterns
from agent.graph import build

FILES = {"Development leads": "data/sales_leads.csv", "New leads": "data/new_leads.csv"}


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return [r | {"employees": int(r["employees"])} for r in csv.DictReader(f)]


def run(rows: list[dict], agent) -> list[dict]:
    return [r | agent.invoke({k: r[k] for k in ("message", "company", "employees")}) for r in rows]


def main():
    agent = build(with_claude if "--claude" in sys.argv[1:] else with_patterns)
    for name, path in FILES.items():
        out = run(load(path), agent)
        same = sum(r["label"] == r["human_label"] for r in out)
        print(f"{name}: {same} of {len(out)} labels match the human")
        for r in out:
            if r["label"] != r["human_label"]:
                print(
                    f"  {r['lead_id']} human {r['human_label']}, agent {r['label']}: "
                    f"{r['message'][:70]}"
                )
        print()


if __name__ == "__main__":
    main()
