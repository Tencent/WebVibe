"""Group-level statistics of a scored rollout set (the GRPO view of the data).

    python scripts/analyze_scores.py work/score_calib.jsonl [--contracts work/contracts]
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scores", type=Path)
    ap.add_argument("--contracts", type=Path, default=Path("work/contracts"))
    ap.add_argument("--pass-threshold", type=float, default=0.999)
    args = ap.parse_args()

    groups: dict[str, list[dict]] = defaultdict(list)
    errors = Counter()
    for line in args.scores.read_text().splitlines():
        row = json.loads(line)
        sid = row["task"][1]
        if "error" in row:
            errors[row["error"][:60]] += 1
            row = {"reward": 0.0, "F": 0.0, "V": 0.0, "gate": 0, "steps": [], "gate_reasons": ["scorer error"]}
        groups[sid].append(row)

    rows = [r for g in groups.values() for r in g]
    print(f"sites {len(groups)}  responses {len(rows)}  scorer errors {sum(errors.values())} {dict(errors)}")
    print(f"gate pass {st.mean(r['gate'] for r in rows):.3f}")
    gate_fail = Counter((r.get("gate_reasons") or ["?"])[0][:70] for r in rows if not r["gate"])
    for reason, n in gate_fail.most_common(6):
        print(f"   gate fail x{n}: {reason}")
    for key in ("reward", "F", "V"):
        vals = [r[key] for r in rows]
        print(f"{key:6s} mean {st.mean(vals):.3f} median {st.median(vals):.3f} "
              f"p10 {sorted(vals)[len(vals) // 10]:.3f} p90 {sorted(vals)[len(vals) * 9 // 10]:.3f}")

    full = args.pass_threshold
    per_site_full = {s: sum(r["F"] >= full for r in g) for s, g in groups.items()}
    print(f"response F=1 rate {st.mean(r['F'] >= full for r in rows):.3f}; "
          f"pass@1 {st.mean(v / len(groups[s]) for s, v in per_site_full.items()):.3f}; "
          f"pass@8 {st.mean(v > 0 for v in per_site_full.values()):.3f}")
    hist = Counter(per_site_full.values())
    print("sites by #F=1 responses out of 8:", dict(sorted(hist.items())))

    stds = [st.pstdev([r["reward"] for r in g]) for g in groups.values()]
    zero = sum(s < 1e-3 for s in stds)
    print(f"group reward std mean {st.mean(stds):.3f}; zero-variance groups {zero}/{len(groups)}")
    spreads = [max(r["reward"] for r in g) - min(r["reward"] for r in g) for g in groups.values()]
    print(f"group reward max-min mean {st.mean(spreads):.3f}")

    cap_total, cap_pass = Counter(), Counter()
    kind_fail = Counter()
    for sid, group in groups.items():
        path = args.contracts / sid / "semantic_contract.json"
        if not path.exists():
            continue
        caps = {s["id"]: s.get("capability") or "?" for s in json.loads(path.read_text())["steps"]}
        for r in group:
            if not r["gate"]:
                continue
            for s in r["steps"]:
                cap = caps.get(s["id"], "?")
                cap_total[cap] += 1
                cap_pass[cap] += s["passed"]
                if not s["passed"]:
                    kind_fail["action" if any(f.startswith("action failed") for f in s["failures"])
                              else "check"] += 1
    print("per-capability step pass rate (gated responses):")
    for cap, n in cap_total.most_common():
        print(f"   {cap:14s} {cap_pass[cap] / n:.3f}  (n={n})")
    print("failing steps by cause:", dict(kind_fail))


if __name__ == "__main__":
    main()
