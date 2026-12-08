#!/usr/bin/env python3
"""Summarize an nsys cuda_gpu_trace CSV: per card, kernel time and count per token, top ops by time, gaps.

usage: prof_summary.py TRACE_cuda_gpu_trace.csv N_TOKENS [--top 15]

Only the decode part is counted: the last N_TOKENS*... is not known from the trace, so the window starts after the
last long kernel burst of the prompt (the largest gap in the first half of the trace) and runs to the end.
"Busy" is kernel time / wall time of the window on that card; "gap" is wall time with no kernel on that card.
"""
import csv, re, sys
from collections import defaultdict

path, n_tok = sys.argv[1], int(sys.argv[2])
top = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 15

rows = []
with open(path) as f:
    for r in csv.DictReader(f):
        name = r.get("Name", "")
        if not name or "memcpy" in name.lower() or "memset" in name.lower():
            continue
        try:
            rows.append((int(r["Start (ns)"]), int(r["Duration (ns)"]), r.get("Device", "?"), name))
        except (KeyError, ValueError):
            continue
rows.sort()
if not rows:
    sys.exit("no kernels")

# decode window: after the largest gap in the trace (model warmup/prompt -> generation), to the end
# --last-ms X: the window is the last X ms of the trace instead (when a long prompt leaves no clear gap)
if "--last-ms" in sys.argv:
    t_end = max(st + d for st, d, _, _ in rows)
    t_from = t_end - float(sys.argv[sys.argv.index("--last-ms") + 1]) * 1e6
    win = [r for r in rows if r[0] >= t_from]
else:
    gaps = [(rows[i + 1][0] - (rows[i][0] + rows[i][1]), i) for i in range(len(rows) - 1)]
    cut = max(gaps[: len(gaps) // 2] or gaps)[1] + 1
    win = rows[cut:]
t0, t1 = win[0][0], max(s + d for s, d, _, _ in win)
wall = (t1 - t0) / 1e6
print(f"decode window: {wall:.1f} ms, {len(win)} kernels, {wall / n_tok:.2f} ms per token (counting {n_tok} tokens)")

def short(n):
    n = re.sub(r"<.*", "", n)
    n = re.sub(r"\(.*", "", n)
    return n[:60]

by_dev = defaultdict(list)
for k in win:
    by_dev[k[2]].append(k)
for dev in sorted(by_dev):
    ks = by_dev[dev]
    busy = sum(d for _, d, _, _ in ks) / 1e6
    print(f"\n== card {dev}: {len(ks) / n_tok:.0f} kernels/token, kernel time {busy / n_tok:.2f} ms/token "
          f"(busy {100 * busy / wall:.0f}% of the window), mean kernel {1000 * busy / len(ks):.1f} us")
    agg = defaultdict(lambda: [0, 0])
    for _, d, _, n in ks:
        a = agg[short(n)]
        a[0] += d
        a[1] += 1
    tot = sum(v[0] for v in agg.values())
    print(f"   {'op':60s} {'ms/tok':>7s} {'share':>6s} {'n/tok':>6s} {'us each':>8s}")
    for n, (d, c) in sorted(agg.items(), key=lambda x: -x[1][0])[:top]:
        print(f"   {n:60s} {d / 1e6 / n_tok:7.3f} {100 * d / tot:5.1f}% {c / n_tok:6.1f} {d / c / 1000:8.1f}")
    small = sum(1 for _, d, _, _ in ks if d < 5000)
    print(f"   kernels under 5 us: {100 * small / len(ks):.0f}% of the count, "
          f"{100 * sum(d for _, d, _, _ in ks if d < 5000) / max(1, sum(d for _, d, _, _ in ks)):.0f}% of the time")
