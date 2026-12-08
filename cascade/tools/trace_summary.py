#!/usr/bin/env python3
"""Summarize a CASCADE_TRACE file: where each graph's time goes, per device.

usage: trace_summary.py TRACE.jsonl [--skip N] [--min-splits N]

Graphs are grouped by their split layout (the sequence of devices), because prompt-reading graphs, decode
graphs, check windows and MTP draft graphs all have different layouts. For each group it prints how many
graphs ran, the mean total time, and per split: device, layer range, copy time and compute time, with the
share of the graph each split takes. The slowest split in each group is marked: that is the stage a jam
would form in front of.
"""
import json, sys, statistics, argparse, re
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("trace")
ap.add_argument("--skip", type=int, default=5, help="ignore the first N graphs (warm-up, CUDA graph capture)")
ap.add_argument("--top", type=int, default=6, help="show the N most common layouts")
args = ap.parse_args()

graphs, pending, bad = [], [], 0
with open(args.trace, errors="replace") as f:
    for ln, line in enumerate(f, 1):
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            bad += 1
            print(f"warning: line {ln} is not JSON, skipped: {line[:80]!r}", file=sys.stderr)
            continue
        if ev.get("ev") == "split":
            pending.append(ev)
        elif ev.get("ev") == "graph":
            splits = [s for s in pending if s["g"] == ev["g"]]
            if len(splits) != ev["splits"]:
                print(f"warning: graph {ev['g']} lists {ev['splits']} splits but {len(splits)} were logged", file=sys.stderr)
            graphs.append((ev, splits))
            pending = []

graphs = graphs[args.skip:]
if not graphs:
    sys.exit("no complete graphs in the trace (is CASCADE_TRACE set and did the server run requests?)")

def layer(name):
    m = re.search(r"-(\d+)$", name or "")
    return int(m.group(1)) if m else None

groups = defaultdict(list)
for ev, splits in graphs:
    # the first node's shape tells prompt chunks, check windows and single-token steps apart
    shape = tuple(splits[0].get("ne", [])) if splits else ()
    groups[(tuple(s["dev"] for s in splits), shape)].append((ev, splits))

print(f"{len(graphs)} graphs after skipping {args.skip}; {len(groups)} split layouts; {bad} bad lines\n")
for (layout, shape), items in sorted(groups.items(), key=lambda kv: -len(kv[1]))[: args.top]:
    totals = [ev["total_us"] for ev, _ in items]
    mean_total = statistics.mean(totals)
    print(f"== {len(layout)} splits, first node shape {list(shape)}, {len(items)} graphs, total median {statistics.median(totals)/1000:.2f} ms "
          f"(p90 {sorted(totals)[int(len(totals)*0.9)]/1000:.2f} ms)")
    rows = []
    for i, dev in enumerate(layout):
        cp = statistics.mean(s[i]["copy_us"] for _, s in items)
        co = statistics.mean(s[i]["compute_us"] for _, s in items)
        first, last = items[0][1][i]["first"], items[0][1][i]["last"]
        lf, ll = layer(first), layer(last)
        rng = f"layers {lf}-{ll}" if lf is not None and ll is not None else f"{first[:18]} .. {last[:18]}"
        rows.append((i, dev, items[0][1][i]["nodes"], rng, cp, co))
    worst = max(rows, key=lambda r: r[4] + r[5])
    for i, dev, nodes, rng, cp, co in rows:
        mark = "  <- slowest" if (i, dev) == (worst[0], worst[1]) else ""
        print(f"  split {i:2d} {dev:10s} {nodes:5d} nodes  {rng:24s} copy {cp/1000:7.3f} ms  compute {co/1000:7.3f} ms"
              f"  {100*(cp+co)/mean_total:5.1f}%{mark}")
    by_dev = defaultdict(float)
    for _, dev, _, _, cp, co in rows:
        by_dev[dev] += cp + co
    print("  per device: " + ", ".join(f"{d} {t/1000:.2f} ms ({100*t/mean_total:.0f}%)" for d, t in by_dev.items()) + "\n")
