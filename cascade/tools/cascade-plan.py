#!/usr/bin/env python3
"""Cascade layout planner: reads the --cascade-probe report of each machine and prints the fastest layout that fits.

usage: cascade-plan.py main.json [remote.json=HOST:PORT ...]  (any number of stage machines) [--at TOKENS] [--draft N] [--reserve-gb G] [--net-ms MS]

The first report is the main machine (it holds layer 0, the output head and the MTP head); every other report is a
machine that can run a middle range of layers as a stage server. Each card holds one contiguous range of layers
and that range's cache, so --cascade-gpu-layers both places the weights and the cache on the same card.

A decode step runs the layers one after another, so its time is the sum of each layer's time on the card that
runs it, plus a network round trip per remote stage. The planner tries every order of the cards and every split
between machines, and for each it finds the cheapest contiguous assignment that fits in memory.
"""

import argparse
import itertools
import json
import sys
import copy

GB = 1024 ** 3


def load(path):
    with open(path) as f:
        return json.load(f)


def layer_cost(rep, dev, kind, at, ms_key):
    """ms of one layer of this kind on this card at a cache fill of `at` tokens (linear between probe points)"""
    for c in rep["costs"]:
        if c["dev"] == dev and c["kind"] == kind:
            pts = sorted(c["points"], key=lambda p: p["pos"])
            if len(pts) == 1 or at <= pts[0]["pos"]:
                return pts[0][ms_key]
            for a, b in zip(pts, pts[1:]):
                if at <= b["pos"]:
                    t = (at - a["pos"]) / (b["pos"] - a["pos"])
                    return a[ms_key] + t * (b[ms_key] - a[ms_key])
            a, b = pts[-2], pts[-1]
            return b[ms_key] + (at - b["pos"]) * (b[ms_key] - a[ms_key]) / max(1, b["pos"] - a["pos"])
    return None  # this card was never probed for this kind


MEASURED = {}  # (n_ctx, kind) -> memory of that kind measured on any machine: the model's, not the hardware's
CTX = None  # --ctx-size: the context the server will run with, when not the probe's


def kind_bytes(rep, dev, kind):
    """kind_at_probe, with the cache scaled to the context the server will run with. The compute buffer grows with the
    context too, so above the probe's it scales as well; below it the probe's is kept as an upper bound"""
    kv, comp = kind_at_probe(rep, dev, kind)
    if CTX:
        kv = kv * CTX // rep["n_ctx"]
        if CTX > rep["n_ctx"]:
            comp = comp * CTX // rep["n_ctx"]
    return kv, comp


def kind_at_probe(rep, dev, kind):
    """cache and compute bytes of one layer of `kind`. An estimated cost (the layer did not run alone on that card)
    copies its memory from another kind, so memory comes from the same kind measured on any card of this machine:
    the cache size is the kind's own, the compute buffer close to it"""
    measured = [c for c in rep["costs"] if c["kind"] == kind and not c.get("estimated")]
    for c in sorted(measured, key=lambda c: c["dev"] != dev):
        return c["kv_bytes"], c["compute_bytes"]
    if (rep["n_ctx"], kind) in MEASURED:
        return MEASURED[(rep["n_ctx"], kind)]
    for c in rep["costs"]:
        if c["kind"] == kind:
            return c["kv_bytes"], c["compute_bytes"]
    return 0, 0


def head_weights(rep):
    """head weights on the output card; a head tied to the token embeddings is a copy of them"""
    b = rep.get("head_weight_bytes", rep["other_weight_bytes"])
    v = rep.get("vocab")
    if v and b < v["n_vocab"]:  # under a byte per token: no output matrix, only norms
        b += rep["other_weight_bytes"]
    return b


def head_cost(rep, with_mtp=True):
    """device memory the output end takes on its card: the head weights, the MTP block's one-layer cache and the f32
    logits of a full prompt batch"""
    b = head_weights(rep)
    v = rep.get("vocab")
    if with_mtp and rep.get("n_mtp_layers", 0):
        b += max(c["kv_bytes"] for c in rep["costs"]) * rep["n_mtp_layers"]
    if v:
        b += rep["n_ubatch"] * v["n_vocab"] * 4
    return b


def capacity(rep, dev):
    """device memory the layers may use: free memory with the probe's model loaded, plus what the probe held there:
    its layer weights and, on the card of the last layer, the head weights (the probe reads free memory before any
    context, so no cache or logits buffer is in it)"""
    d = next(x for x in rep["devices"] if x["dev"] == dev)
    held = sum(l["weight_bytes"] for l in rep["layers"] if l["dev"] == dev)
    if rep["layers"] and max(rep["layers"], key=lambda l: l["il"])["dev"] == dev:
        held += head_weights(rep)
    return d["free_with_model"] + held


def shared_main_card(card):
    """a main machine with one card holds both the first and the last layers there: the card's memory split between
    the two parts, at several ratios"""
    out = []
    for f in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        a, b = copy.copy(card), copy.copy(card)
        a.cap, b.cap = card.cap * f, card.cap * (1 - f)
        out.append((a, b))
    return out


class Card:
    def __init__(self, machine, rep, dev):
        self.machine, self.rep, self.dev = machine, rep, dev
        d = next(x for x in rep["devices"] if x["dev"] == dev)
        self.name = d["name"]
        self.desc = d["desc"]
        self.cap = capacity(rep, dev)

    def __repr__(self):
        return f"m{self.machine}:{self.name}"


def assign(cards, layers, kinds, wbytes, args, head_bytes, must=()):
    """cheapest contiguous assignment of `layers` (in order) to `cards` (in order, each may hold none, except the
    card indices in `must`, which hold at least one layer).
    returns (ms, [(card, first, last), ...]) or None if it does not fit"""
    n = len(layers)
    INF = float("inf")
    # best[i][j]: cost of placing layers[:j] on cards[:i]
    best = [[INF] * (n + 1) for _ in range(len(cards) + 1)]
    back: list = [[None] * (n + 1) for _ in range(len(cards) + 1)]
    best[0][0] = 0.0
    for i, card in enumerate(cards):
        for j in range(n + 1):
            if best[i][j] == INF:
                continue
            # card i holds layers[j:k]
            mem = args.reserve_gb * GB
            ms = 0.0
            compute = 0
            if i not in must and best[i][j] < best[i + 1][j]:
                best[i + 1][j], back[i + 1][j] = best[i][j], (j, None)
            for k in range(j + 1, n + 1):
                il = layers[k - 1]
                c = layer_cost(card.rep, card.dev, kinds[il], args.at, args.ms_key)
                if c is None:
                    break
                kv, comp = kind_bytes(card.rep, card.dev, kinds[il])
                compute = max(compute, comp)
                mem += wbytes[il] + kv
                extra = head_bytes if k == n else 0  # the head sits with the last layer, whichever card holds it
                if mem + compute + extra > card.cap:
                    break
                ms += c
                if best[i][j] + ms < best[i + 1][k]:
                    best[i + 1][k], back[i + 1][k] = best[i][j] + ms, (j, k)
    if best[len(cards)][n] == INF:
        return None
    out, j = [], n
    for i in range(len(cards), 0, -1):
        prev, k = back[i][j]
        if k is not None:
            out.append((cards[i - 1], layers[prev], layers[k - 1]))
        j = prev
    return best[len(cards)][n], list(reversed(out))


DRAFT_MARGIN = 1.03  # a cut draft vocabulary must beat the full one by this much: a wrong cut costs more than a right one gains


def pick_draft_vocab(rep, step_ms, n_draft, accept):
    """draft vocabulary cutoff with the most tokens per ms: a cutoff K makes each draft pass cost head_ms * K / n_vocab
    instead of head_ms. How often a draft is kept at each K comes from the probe, which ran the model's draft head on
    its sample text (vocab.draft); a report without it falls back to accept * coverage(K), a guess that misses how a
    cut reshapes the draft's distribution. Returns (K or 0 for the full vocabulary, rows (K, chance kept, t/s),
    whether the chances were measured)."""
    v = rep.get("vocab")
    if not v or v["head_ms"] <= 0 or n_draft <= 0:
        return None, [], False

    def rate(k, p):
        tokens = 1 + sum(p ** i for i in range(1, n_draft + 1))
        ms = step_ms + n_draft * v["head_ms"] * (k or v["n_vocab"]) / v["n_vocab"]
        return tokens / ms * 1000.0

    measured = bool(v.get("draft"))
    if measured:
        rows = [(d["k"], d["accept"], rate(d["k"], d["accept"])) for d in v["draft"]]
    else:
        rows = [(0, accept, rate(0, accept))] + [(c["k"], accept * c["frac"], rate(c["k"], accept * c["frac"]))
                                                 for c in v["coverage"]]
    full = next(r for r in rows if r[0] == 0)
    best = max(rows, key=lambda r: r[2])
    if best[0] != 0 and best[2] < full[2] * DRAFT_MARGIN:
        best = full
    return best[0], rows, measured


# flags and environment the plan sets itself: dropped from a machine's recorded ones before the plan's are added
LAYOUT_FLAGS = {"-ts", "--tensor-split", "--cascade-gpu-layers", "--cascade-split", "--cascade-remote", "--cascade-skip-tensors",
                "--cascade-stage-layers", "--cascade-stage-listen", "--cascade-draft-vocab", "--cascade-ts"}
LAYOUT_ENV = {"CASCADE_SPLIT", "CASCADE_REMOTE", "CASCADE_SKIP_TENSORS", "CASCADE_STAGE_LAYERS", "CASCADE_STAGE_LISTEN",
              "CASCADE_GPU_LAYERS", "CASCADE_DRAFT_VOCAB", "CASCADE_TS"}


def is_windows(rep):
    return rep.get("os") == "windows" or str(rep.get("bin", "")).lower().endswith(".exe")


def cmd_quote(a):
    """One argument for a .cmd file: double quotes around anything cmd or the C runtime would split or read."""
    a = a.replace("%", "%%")
    if a and not any(ch in a for ch in ' \t"&|<>^(),;=!'):
        return a
    out, bs = [], 0
    for ch in a:
        if ch == "\\":
            bs += 1
            continue
        if ch == '"':
            out.append("\\" * (2 * bs + 1) + '"')
        else:
            out.append("\\" * bs + ch)
        bs = 0
    out.append("\\" * (2 * bs))
    return '"' + "".join(out) + '"'


def machine_args(rep, fallback):
    """the flags this machine was probed with, minus layer placement (the plan places the layers)"""
    if "args" not in rep:
        return fallback
    a, out, i = rep["args"], [], 0
    while i < len(a):
        x = a[i]
        if x in LAYOUT_FLAGS:
            i += 2
            continue
        if "=" in x and x.split("=", 1)[0] in LAYOUT_FLAGS:
            i += 1
            continue
        if CTX and x in ("-c", "--ctx-size") and i + 1 < len(a):
            out += [x, str(CTX)]
            i += 2
            continue
        if x in ("-ot", "--override-tensor") and i + 1 < len(a) and a[i + 1].lstrip("^").startswith("blk"):
            i += 2  # a layer placement rule: --cascade-gpu-layers writes the new ones
            continue
        out.append(x)
        i += 1
    return out


def machine_env(rep):
    return {k: v for k, v in rep.get("env", {}).items() if k not in LAYOUT_ENV}


def ranges_re(idx):
    """regex alternation for a set of layer numbers"""
    return "|".join(str(i) for i in sorted(idx))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reports", nargs="+", help="main.json first, then remote.json=HOST:PORT for each stage machine")
    ap.add_argument("--at", type=int, default=None, help="cache fill to plan for (default: the probe's n_ctx)")
    ap.add_argument("--ctx-size", type=int, default=None,
                    help="context the server will run with (default: the probe's); the cache is scaled to it")
    ap.add_argument("--draft", type=int, default=2, help="MTP draft tokens per step (0: plan for 1-token steps)")
    ap.add_argument("--reserve-gb", type=float, default=0.5, help="memory left free on every card")
    ap.add_argument("--net-ms", type=float, default=2.1, help="network round trip per remote stage, ms per step")
    ap.add_argument("--accept", type=float, default=0.75,
                    help="chance a draft token is right with the full vocabulary (for choosing the draft vocabulary)")
    ap.add_argument("--json", action="store_true", help="print the plan as JSON")
    ap.add_argument("--scripts", metavar="DIR", help="also write main.sh and stage-HOST-PORT.sh launch scripts into DIR")
    ap.add_argument("--cards", default=None,
                    help="only these cards: M=DEV[+DEV],... with M 0 for the main machine, 1.. for the others in order")
    ap.add_argument("--use-all", action="store_true", help="only layouts that give layers to every listed machine")
    ap.add_argument("--bin", default=None, help="engine binary the scripts run (default: the one each machine was probed with)")
    args = ap.parse_args()
    out = sys.stdout
    if args.json:
        sys.stdout = sys.stderr  # --json: stdout carries only the JSON plan
    args.ms_key = "ms3" if args.draft > 0 else "ms1"

    main_rep = load(args.reports[0])
    if args.draft > 0 and not main_rep.get("n_mtp_layers", 0):
        args.draft = 0  # no draft head: every step is one token
        args.ms_key = "ms1"
    remotes = []
    for r in args.reports[1:]:
        path, _, host = r.partition("=")
        remotes.append((load(path), host or "HOST:47500"))
    global CTX
    CTX = args.ctx_size
    args.at = min(args.at or main_rep["n_ctx"], CTX or main_rep["n_ctx"])
    if not main_rep["costs"]:
        sys.exit("the probe could not time any layer of this model alone: run it whole with its normal flags")
    dropped = [host for rep, host in remotes if not rep["costs"]]
    for host in dropped:
        print(f"{host}: the probe could not time any layer there: leaving that machine out")
    remotes = [(rep, host) for rep, host in remotes if rep["costs"]]
    for rep in [main_rep] + [rep for rep, _ in remotes]:
        for c in rep["costs"]:
            if not c.get("estimated"):
                MEASURED.setdefault((rep["n_ctx"], c["kind"]), (c["kv_bytes"], c["compute_bytes"]))
    for rep, host in [(main_rep, "main")] + remotes:
        for c in rep["costs"]:
            if c.get("estimated"):
                print(f"{host}: card {c['dev']} layer kind {c['kind']}: no layer ran alone, cost estimated from layer {c['layer']}")
        if rep.get("skipped"):
            print(f"{host}: the probe skipped {', '.join(rep['skipped'])} (it stopped there)")

    n_layer = main_rep["n_layer"]
    kinds = {l["il"]: l["kind"] for l in main_rep["layers"]}
    wbytes = {l["il"]: l["weight_bytes"] for l in main_rep["layers"]}
    # output head and MTP block sit with the last layers on the main machine; the MTP block also keeps a one-layer
    # cache at n_ctx. Embeddings are left out: llama.cpp keeps the token embeddings on the host.
    head_bytes = head_cost(main_rep, args.draft > 0)
    for rep, _ in remotes:
        if rep["n_layer"] != n_layer or rep["arch"] != main_rep["arch"]:
            sys.exit("the reports are for different models")

    # layer boundaries the probe checked can be machine boundaries (older reports: any)
    split_ok = set(main_rep["split_ok"]) if "split_ok" in main_rep else None
    if split_ok is not None and remotes and not split_ok:
        print("the probe found no layer boundary this model can be split at: planning one machine only\n")
    main_cards = [Card(0, main_rep, d["dev"]) for d in main_rep["devices"]]
    remote_cards = [[Card(m + 1, rep, d["dev"]) for d in rep["devices"]] for m, (rep, _) in enumerate(remotes)]
    if args.cards:
        keep = {}
        for item in args.cards.split(","):
            m, _, devs = item.partition("=")
            keep[int(m)] = set(devs.split("+"))
        main_cards = [c for c in main_cards if 0 not in keep or c.name in keep[0]]
        remote_cards = [[c for c in rc if m + 1 not in keep or c.name in keep[m + 1]] for m, rc in enumerate(remote_cards)]
        if not main_cards:
            sys.exit("--cards leaves the main machine no card")

    plans = []
    all_layers = list(range(n_layer))
    # one machine: every order of the main cards
    for order in itertools.permutations(main_cards):
        r = assign(list(order), all_layers, kinds, wbytes, args, head_bytes)
        if r:
            plans.append((r[0], r[1], []))
    # main machine around one or more remote machines (each a middle stage): every subset and order of the remote
    # machines, every order of each machine's cards, every cut of the main cards into a first and a last part.
    # All cards go end to end and one assignment covers them; a remote machine that gets layers costs a round trip.
    if args.use_all:
        # every machine takes layers: each non-empty group of its cards, in every order, each card at least one layer
        remote_orders = [[p for k in range(1, len(rc) + 1) for p in itertools.permutations(rc, k)] for rc in remote_cards]
    else:
        remote_orders = [list(itertools.permutations(rc)) for rc in remote_cards]
    for nm in range(1, len(remote_cards) + 1):
        for machines in itertools.permutations(range(len(remote_cards)), nm):
            for card_orders in itertools.product(*(remote_orders[m] for m in machines)):
                middle = [c for co in card_orders for c in co]
                for order, cut in [(o, c) for o in itertools.permutations(main_cards) for c in range(1, len(o))] or \
                        [(halves, 1) for halves in shared_main_card(main_cards[0])]:
                    if True:
                        cards = list(order[:cut]) + middle + list(order[cut:])
                        # the first and last cards are main-machine cards and must hold layers: the main machine
                        # takes the tokens and makes the logits (every order and cut is tried, so nothing is lost)
                        must = {0, len(cards) - 1} | (set(range(cut, cut + len(middle))) if args.use_all else set())
                        r = assign(cards, all_layers, kinds, wbytes, args, head_bytes, must)
                        if not r:
                            continue
                        ms, layout = r
                        if layout[0][0].machine != 0 or layout[-1][0].machine != 0:
                            continue  # the first and last stages take the tokens and make the logits: main machine only
                        used = [m for m in machines if any(c.machine == m + 1 for c, _, _ in layout)]
                        if len(used) != nm:
                            continue  # a machine left empty is the smaller subset, planned on its own
                        spans = []
                        for m in used:
                            own = [(a, b) for c, a, b in layout if c.machine == m + 1]
                            spans.append((m, own[0][0], own[-1][1] + 1))
                        if split_ok is not None and any(x not in split_ok for _, a, b in spans for x in (a, b)):
                            continue  # the probe found the model cannot be split at one of these boundaries
                        plans.append((ms + args.net_ms * nm, layout, spans))
    if args.use_all:
        plans = [p for p in plans if len(p[2]) == len(remote_cards)]
    if not plans:
        sys.exit("no layout fits: lower --ctx-size, use a smaller cache type, or add a machine")
    plans.sort(key=lambda p: p[0])
    # identical cards make identical layouts: keep the first of each (by card model and layer ranges)
    seen, uniq = set(), []
    for p in plans:
        key = tuple((c.machine, c.desc, a, b) for c, a, b in p[1])
        if key not in seen:
            seen.add(key)
            uniq.append(p)
    plans = uniq
    ms, layout, split = plans[0]

    print(f"model {main_rep['arch']}, {n_layer} layers, planned at a cache fill of {args.at} tokens, "
          f"{args.draft + 1 if args.draft else 1}-token steps")
    print(f"predicted layer time per decode step: {ms:.2f} ms (best of {len(plans)} distinct layouts)\n")
    for card, a, b in layout:
        print(f"  layers {a:3d}-{b:<3d} on machine {card.machine} {card.name:8s} {card.desc}")

    def gpu_layers(m):
        return ",".join(f"{c.name}={a}-{b}" for c, a, b in layout if c.machine == m)

    scripts = {}  # name -> (environment, command as a list)

    def fallback(r):
        return ["-m", r["model"], "-ngl", "99", "--ctx-size", str(CTX or r["n_ctx"]), "-ctk", r["cache_type_k"], "-ctv", r["cache_type_v"]]

    def binary(r):
        return args.bin or r.get("bin") or "llama-cascade-server"

    main_cmd = [binary(main_rep)] + machine_args(main_rep, fallback(main_rep))
    main_names = {c.name for c, _, _ in layout if c.machine == 0}
    if len(main_names) == 1 and sum(1 for c, _, _ in layout if c.machine == 0) > 1:
        # one card holds the first and the last layers: --device puts every main layer there
        args_wo = []
        i = 1
        while i < len(main_cmd):
            if main_cmd[i] in ("--device", "-dev"):
                i += 2
                continue
            args_wo.append(main_cmd[i])
            i += 1
        main_cmd = [main_cmd[0]] + args_wo + ["--device", next(iter(main_names))]

    def gpu_layers_main():
        return [] if "--device" in main_cmd[-2:] else ["--cascade-gpu-layers", gpu_layers(0)]
    print("\nflags:")
    stage_base = {}
    main_name = "main.cmd" if is_windows(main_rep) else "main.sh"
    if not split:
        print(f"  main:   --cascade-gpu-layers {gpu_layers(0)}")
        scripts[main_name] = (machine_env(main_rep), main_cmd + gpu_layers_main())
    else:
        bounds = sorted({x for _, a, b in split for x in (a, b)})
        stage_of = {}  # remote machine -> stage index in the engine's split
        for m, a, b in split:
            stage_of[m] = bounds.index(a) + 1
        remote_set = set(il for _, a, b in split for il in range(a, b))
        print(f"  main:   --cascade-split {','.join(map(str, bounds))} "
              f"--cascade-remote {','.join(f'{stage_of[m]}={remotes[m][1]}' for m, _, _ in split)} \\")
        print(f"          --cascade-gpu-layers {gpu_layers(0)} \\")
        print(f"          --cascade-skip-tensors '^blk\\.({ranges_re(remote_set)})\\.' -ot 'blk\\.({ranges_re(remote_set)})\\.=CPU'")
        scripts[main_name] = (machine_env(main_rep), main_cmd + [
            "--cascade-split", ",".join(map(str, bounds)),
            "--cascade-remote", ",".join(f"{stage_of[m]}={remotes[m][1]}" for m, _, _ in split)] + gpu_layers_main() + [
            "--cascade-skip-tensors", f"^blk\\.({ranges_re(remote_set)})\\.",
            "-ot", f"blk\\.({ranges_re(remote_set)})\\.=CPU"])
        for m, a, b in split:
            host = remotes[m][1]
            rest = set(range(n_layer + 1)) - set(range(a, b))  # +1: the MTP block sits past the last layer
            print(f"  stage on {host}: --cascade-stage-layers {a},{b} --cascade-stage-listen 0.0.0.0:{host.rpartition(':')[2]} "
                  f"--cascade-gpu-layers {gpu_layers(m + 1)} \\")
            print(f"          --cascade-skip-tensors '^blk\\.({ranges_re(rest)})\\.|^output\\.' "
                  f"-ot 'blk\\.({ranges_re(rest)})\\.=CPU' -ot 'output\\.=CPU'")
            r = remotes[m][0]
            ext = ".cmd" if is_windows(r) else ".sh"
            stage_base[host] = 2 + len(machine_args(r, fallback(r)))
            scripts[f"stage-{host.replace(':', '-')}{ext}"] = (machine_env(r), [binary(r), "--cascade-stage"] + machine_args(r, fallback(r)) + [
                "--cascade-stage-layers", f"{a},{b}",
                "--cascade-stage-listen", f"0.0.0.0:{host.rpartition(':')[2]}",
                "--cascade-gpu-layers", gpu_layers(m + 1),
                "--cascade-skip-tensors", f"^blk\\.({ranges_re(rest)})\\.|^output\\.",
                "-ot", f"blk\\.({ranges_re(rest)})\\.=CPU", "-ot", "output\\.=CPU"])
    k, rows, measured = pick_draft_vocab(main_rep, ms, args.draft, args.accept)
    if rows:
        v = main_rep["vocab"]
        how = (f"draft kept as measured by the probe at {v.get('draft_positions', 0)} positions" if measured else
               f"coverage from {v['sample_tokens']} sample tokens, {args.accept:.2f} draft acceptance assumed")
        print(f"\ndraft vocabulary ({v['n_vocab']} tokens, head {v['head_ms']:.3f} ms per pass, {how}; "
              f"a cut must win by {(DRAFT_MARGIN - 1) * 100:.0f}%):")
        for kk, p, r in rows:
            print(f"  {'full' if kk == 0 else kk:>7}  kept {p * 100:5.1f}%  ~{r:6.1f} t/s{'   <- chosen' if kk == k else ''}")
        print(f"  flag:  --cascade-draft-vocab {k}")
        if main_name in scripts:
            scripts[main_name][1].extend(["--cascade-draft-vocab", str(k)])
    if len(plans) > 1:
        print("\nnext best:")
        for p in plans[1:4]:
            desc = "one machine" if not p[2] else ", ".join(f"remote {remotes[m][1]} layers {a}-{b - 1}" for m, a, b in p[2])
            print(f"  {p[0]:.2f} ms  {desc}: " + ", ".join(f"m{c.machine}:{c.name}={a}-{b}" for c, a, b in p[1]))
    if args.scripts:
        import os
        import shlex
        os.makedirs(args.scripts, exist_ok=True)
        for name, (env, cmd) in scripts.items():
            path = os.path.join(args.scripts, name)
            note = (f"written by cascade-plan.py: {ms:.2f} ms per step at {args.at} tokens; the flags and environment\n"
                    f"this machine was probed with, with the planned layout. Extra flags pass through.")
            if name.endswith(".cmd"):
                with open(path, "w", newline="\r\n") as f:
                    f.write("@echo off\n" + "".join(f"rem {line}\n" for line in note.split("\n")) + "setlocal\n")
                    for k_env, v_env in sorted(env.items()):
                        f.write(f'set "{k_env}={v_env.replace("%", "%%")}"\n')
                    f.write(" ".join(cmd_quote(a) for a in cmd) + " %*\n")
            else:
                with open(path, "w") as f:
                    f.write("#!/bin/sh\n" + "".join(f"# {line}\n" for line in note.split("\n")))
                    for k_env, v_env in sorted(env.items()):
                        f.write(f"export {k_env}={shlex.quote(v_env)}\n")
                    f.write(f"exec {shlex.join(cmd)} \"$@\"\n")
                os.chmod(path, 0o755)
        print(f"\nwrote {', '.join(sorted(scripts))} into {args.scripts} (start the stage scripts first)")
    if args.json:
        # args: what the plan adds to the flags each machine was probed with
        stages = []
        for m, a, b in split:
            host = remotes[m][1]
            ext = ".cmd" if is_windows(remotes[m][0]) else ".sh"
            cmd = scripts[f"stage-{host.replace(':', '-')}{ext}"][1]
            stages.append({"host": host, "layers": [a, b], "args": cmd[stage_base[host]:]})
        out.write(json.dumps({"ms": ms, "at": args.at, "split": split,
                              "layout": [[c.machine, c.name, a, b] for c, a, b in layout],
                              "main": {"args": scripts[main_name][1][len(main_cmd):]}, "stages": stages}) + "\n")


if __name__ == "__main__":
    main()
