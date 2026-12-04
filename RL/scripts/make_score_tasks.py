"""Dump every rollout response to a file and write one `score` task per response.

    python scripts/make_score_tasks.py work/rollouts/NAME work/tasks/score_NAME.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    rollouts, task_file = Path(sys.argv[1]), Path(sys.argv[2])
    name = rollouts.name
    resp_dir = rollouts.parent / f"{name}_resp"
    resp_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    for path in sorted(rollouts.glob("*.json")):
        record = json.loads(path.read_text())
        sid = record["site_id"]
        for k, choice in enumerate(record["responses"]):
            dest = resp_dir / f"{sid}_{k}.txt"
            dest.write_text(choice["text"] or "")
            tasks.append(["score", sid, f"work/contracts/{sid}", str(dest), f"work/scores/{name}/{sid}_{k}"])
    task_file.write_text("".join(json.dumps(t) + "\n" for t in tasks))
    print(len(tasks))


if __name__ == "__main__":
    main()
