"""Acceptance statistics of verified self-repair.

Accept a repair if r' >= r + delta and r' >= group mean (the plan's rule).

    python scripts/analyze_repair.py work/repairs/NAME/repairs.jsonl work/score_repair_NAME.jsonl work/score_NAME.jsonl
"""
from __future__ import annotations

import json
import statistics as st
import sys
from collections import Counter, defaultdict

DELTA = 0.1


def main() -> None:
    repairs = [json.loads(l) for l in open(sys.argv[1])]
    rescored = {}
    for line in open(sys.argv[2]):
        row = json.loads(line)
        if "error" not in row:
            rescored[row["task"][3].rsplit("/", 1)[1][:-4]] = row
    base = defaultdict(list)
    for line in open(sys.argv[3]):
        row = json.loads(line)
        if "error" not in row:
            base[row["task"][1]].append(row)

    by_cand = defaultdict(list)
    for r in repairs:
        r["new"] = rescored.get(r["name"], {}).get("reward")
        r["new_gate"] = rescored.get(r["name"], {}).get("gate")
        by_cand[(r["site_id"], r["k"])].append(r)

    n = len(repairs)
    print(f"repair samples {n}; candidates {len(by_cand)}")
    print(f"  has edit blocks {sum(r['stats']['edits'] > 0 for r in repairs) / n:.3f}  "
          f"applied>=1 {sum(r['stats']['applied'] > 0 for r in repairs) / n:.3f}  "
          f"all blocks applied {sum(r['stats']['edits'] > 0 and r['stats']['missing'] == 0 for r in repairs) / n:.3f}  "
          f"hit max_tokens {sum(r['finish'] == 'length' for r in repairs) / n:.3f}")
    applied = [r for r in repairs if r["stats"]["applied"] > 0]
    print(f"  lines removed per applied repair: median {st.median(r['stats']['lines_removed'] for r in applied)}")

    def accepted(r):
        return r["new"] is not None and r["new"] >= r["reward"] + DELTA and r["new"] >= r["group_mean"]

    def improved(r):
        return r["new"] is not None and r["new"] >= r["reward"] + DELTA

    kinds = Counter()
    acc_kind = Counter()
    gains = []
    for key, rs in by_cand.items():
        kind = "gate_fail" if rs[0]["reward"] == 0 or rs[0]["feedback"].startswith("The page did not") else "functional"
        kinds[kind] += 1
        best = max(rs, key=lambda r: r["new"] if r["new"] is not None else -1)
        if any(accepted(r) for r in rs):
            acc_kind[kind] += 1
            gains.append(best["new"] - best["reward"])
    print(f"sample-level: improved(+{DELTA}) {sum(improved(r) for r in repairs) / n:.3f}  "
          f"accepted {sum(accepted(r) for r in repairs) / n:.3f}  "
          f"made worse {sum(r['new'] is not None and r['new'] < r['reward'] - 0.02 for r in repairs) / n:.3f}")
    total_acc = sum(acc_kind.values())
    print(f"candidate-level (best of {max(len(v) for v in by_cand.values())}): accepted {total_acc}/{len(by_cand)} "
          f"= {total_acc / len(by_cand):.3f}; mean gain of accepted {st.mean(gains) if gains else 0:.3f}")
    for kind in kinds:
        print(f"   {kind:10s} {acc_kind[kind]}/{kinds[kind]} = {acc_kind[kind] / kinds[kind]:.3f}")

    zero_groups = [s for s, g in base.items() if max(r["F"] for r in g) < 0.999]
    rescued = {s for (s, k), rs in by_cand.items() if s in zero_groups and any(
        accepted(r) and (rescored.get(r["name"], {}).get("F") or 0) >= 0.999 for r in rs)}
    lifted = {s for (s, k), rs in by_cand.items() if any(
        accepted(r) and r["new"] > max(x["reward"] for x in base[s]) for r in rs)}
    print(f"groups with no F=1 sample: {len(zero_groups)}; of these rescued to F=1 by a repair: {len(rescued)}")
    print(f"groups whose best reward is raised by an accepted repair: {len(lifted)}/{len(base)}")


if __name__ == "__main__":
    main()
