#!/usr/bin/env python3
"""Summarize a gpumon.sh CSV: how busy each GPU was while the run was doing work.

usage: gpumon_summary.py GPU.csv [--from-sec S]

nvidia-smi "utilization.gpu" is the share of the sample period in which any kernel ran on that GPU. It is coarse
(a GPU running one small kernel at a time still counts as busy), but it is independent of our own timers.
The active window starts at the first sample where any GPU is above 5% after loading (memory stops growing).
"""
import csv, sys
from collections import defaultdict
from datetime import datetime

path = sys.argv[1]
rows = []
for r in csv.reader(open(path)):
    if len(r) < 6:
        continue
    try:
        t = datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
        rows.append((t, int(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])))
    except ValueError:
        continue
if not rows:
    sys.exit("no samples")
t0 = rows[0][0]
# loading ends when total memory stops growing
mem = defaultdict(float)
peak_t = t0
last_total = 0
for t, g, u, m, p, c in rows:
    mem[g] = m
    total = sum(mem.values())
    if total > last_total + 50:
        peak_t = t
        last_total = total
start = next((t for t, g, u, m, p, c in rows if t > peak_t and u > 5), None)
if start is None:
    sys.exit("no activity after loading")
act = [r for r in rows if r[0] >= start]
end = max(r[0] for r in act if r[2] > 5)
act = [r for r in act if r[0] <= end]
print(f"active window: {end - start:.1f} s (from {start - t0:.0f} s after start)")
print(f"{'gpu':>3} {'busy avg':>9} {'samples >50%':>13} {'mem MiB':>8} {'power W':>8} {'SM MHz':>7}")
for g in sorted({r[1] for r in act}):
    s = [r for r in act if r[1] == g]
    busy = sum(r[2] for r in s) / len(s)
    hi = 100 * sum(r[2] > 50 for r in s) / len(s)
    print(f"{g:>3} {busy:8.1f}% {hi:12.1f}% {max(r[3] for r in s):8.0f} {sum(r[4] for r in s)/len(s):8.1f} {sum(r[5] for r in s)/len(s):7.0f}")
