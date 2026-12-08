#!/usr/bin/env python3
"""Compare cascade bench results: median generation speed per prompt, side by side, plus an output check.

usage: compare_results.py results-A.json results-B.json [...]

The first file is the reference: every other column also shows its change against it. At temperature 0 every
config should write the same text; prompts where the text differs from the reference are flagged, because a
speed-up that changes the output is a bug, not a win.
"""
import json, statistics, sys

files = sys.argv[1:]
if not files:
    sys.exit(__doc__)
res = [json.load(open(f)) for f in files]
prompts = [p for p in res[0]["prompts"]]

def med(r, p):
    rows = r["prompts"].get(p, [])
    return statistics.median(x["gen_tps"] for x in rows) if rows else None

def spread(r, p):
    g = [x["gen_tps"] for x in r["prompts"].get(p, [])]
    return (max(g) - min(g)) / statistics.median(g) * 100 if len(g) > 1 else 0.0

w = max(len(r["label"]) for r in res) + 2
print(f"{'config':{w}s}" + "".join(f"{p:>20s}" for p in prompts) + "   load avg")
for i, r in enumerate(res):
    cells = []
    for p in prompts:
        m, ref = med(r, p), med(res[0], p)
        if m is None:
            cells.append(f"{'-':>20s}")
            continue
        delta = "" if i == 0 or not ref else f" {100 * (m / ref - 1):+4.0f}%"
        cells.append(f"{m:8.1f} ±{spread(r, p):3.0f}%{delta:>6s}")
    print(f"{r['label']:{w}s}" + "".join(cells) + f"   {r['host_before'].get('load1', '?')}")

if res[0].get("temp", 1) == 0:
    bad = []
    for r in res[1:]:
        for p in prompts:
            a = {x["hash"] for x in res[0]["prompts"].get(p, [])}
            b = {x["hash"] for x in r["prompts"].get(p, [])}
            if a and b and a != b:
                bad.append(f"{r['label']}/{p}")
    print("\noutput check (temperature 0): " + ("all configs wrote the same text" if not bad else "DIFFERENT TEXT in " + ", ".join(bad)))
print("\n± is the run-to-run spread (max - min) as a share of the median.")
