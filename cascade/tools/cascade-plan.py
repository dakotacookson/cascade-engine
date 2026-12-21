#!/usr/bin/env python3
"""Cascade layout planner: reads the --cascade-probe report of each machine and prints the fastest layout that fits.

usage: cascade-plan.py main.json [remote.json=HOST:PORT ...]  (any number of stage machines) [--at TOKENS] [--draft N] [--reserve-gb G]
       [--net-ms MS | --measure-net [--net-gbps G]] [--max-orders N]

The first report is the main machine (it holds layer 0, the output head and the MTP head); every other report is a
machine that can run a middle range of layers as a stage server. Each card holds one contiguous range of layers
and that range's cache, so --cascade-gpu-layers both places the weights and the cache on the same card.

A decode step runs the layers one after another, so its time is the sum of each layer's time on the card that
runs it, plus a network round trip per remote stage. The planner tries every order of the cards (identical cards
count once) and every split between machines, and for each it finds the cheapest contiguous assignment that fits in
memory. When there are more orders than --max-orders, it runs a local search from the fastest-first order instead.
"""

import argparse
import copy
import itertools
import json
import math
import re
import os
import shlex
import socket
import statistics
import sys
import time
from fractions import Fraction

GB = 1024 ** 3


class PlanError(Exception):
    pass


def load(path):
    try:
        with open(path, encoding="utf-8") as f:
            rep = json.load(f)
    except OSError as e:
        raise PlanError(f"{path}: cannot read: {e.strerror or e}")
    except ValueError as e:
        raise PlanError(f"{path}: not a probe report (bad JSON: {e})")
    validate(rep, path)
    return rep


OLD_PROBE = "made by an older or different probe: run --cascade-probe again with this build"


def validate(rep, path):
    """the fields the planner reads; a report missing one gets a clear message instead of a traceback"""
    def need(obj, keys, where):
        miss = [k for k in keys if not isinstance(obj, dict) or k not in obj]
        if miss:
            raise PlanError(f"{path}: {where} has no {', '.join(miss)}: {OLD_PROBE}")

    need(rep, ["arch", "n_layer", "n_ctx", "costs", "devices", "layers", "other_weight_bytes", "model",
               "cache_type_k", "cache_type_v"], "the report")
    for c in rep["costs"]:
        need(c, ["dev", "kind", "points", "kv_bytes", "compute_bytes"], "a layer cost")
        if not c["points"]:
            raise PlanError(f"{path}: card {c['dev']} layer kind {c['kind']} has no timing points: {OLD_PROBE}")
        for pt in c["points"]:
            need(pt, ["pos", "ms1"], "a timing point")
    for d in rep["devices"]:
        need(d, ["dev", "name", "desc", "free_with_model"], "a card")
    for l in rep["layers"]:
        need(l, ["il", "kind", "weight_bytes", "dev"], "a layer")
    devs = {d["dev"] for d in rep["devices"]}
    # layers the probe kept in RAM were timed on the CPU as dev -1: a place to plan on when the report says how much RAM
    # is free, else left out
    if not rep.get("host", {}).get("ram_free"):
        rep["costs"] = [c for c in rep["costs"] if c["dev"] >= 0 and not c.get("hybrid")]
    bad = sorted({c["dev"] for c in rep["costs"]} - devs - {-1})
    if bad:
        raise PlanError(f"{path}: costs for card(s) {bad} that the report does not list: {OLD_PROBE}")
    if rep.get("vocab"):
        need(rep["vocab"], ["n_vocab", "head_ms"], "the vocabulary entry")
        if not rep["vocab"].get("draft"):
            need(rep["vocab"], ["coverage", "sample_tokens"], "the vocabulary entry")
        need(rep, ["n_ubatch"], "the report")


def layer_cost(rep, dev, kind, at, ms_key, hybrid=False):
    """ms of one layer of this kind on this card at a cache fill of `at` tokens (linear between probe points); hybrid:
    the layer with its experts in RAM"""
    for c in rep["costs"]:
        if c["dev"] == dev and c["kind"] == kind and bool(c.get("hybrid")) == hybrid:
            pts = sorted((p for p in c["points"] if ms_key in p), key=lambda p: p["pos"])
            if not pts:
                return None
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
    measured = [c for c in rep["costs"] if c["kind"] == kind and not c.get("estimated") and not c.get("hybrid")]
    for c in sorted(measured, key=lambda c: c["dev"] != dev):
        return c["kv_bytes"], c["compute_bytes"]
    if (rep["n_ctx"], kind) in MEASURED:
        return MEASURED[(rep["n_ctx"], kind)]
    for c in rep["costs"]:
        if c["kind"] == kind and not c.get("hybrid"):
            return c["kv_bytes"], c["compute_bytes"]
    return 0, 0


CACHE_BPE = {"f32": 4.0, "f16": 2.0, "bf16": 2.0, "q8_0": 1.0625, "q5_1": 0.75, "q5_0": 0.6875, "q4_1": 0.625,
             "q4_0": 0.5625, "iq4_nl": 0.5625}  # bytes per cache element


def head_weights(rep):
    """head weights on the output card; a head tied to the token embeddings is a copy of them"""
    b = rep.get("head_weight_bytes", rep["other_weight_bytes"])
    v = rep.get("vocab")
    if v and b < v["n_vocab"]:  # under a byte per token: no output matrix, only norms
        b += rep["other_weight_bytes"]
    return b


def head_cost(rep, with_mtp=True, out_rows=None, mtp_f16=False):
    """device memory the output end takes on its card: the head weights, the MTP block's one-layer cache and the f32
    logits of the rows the server keeps (slots x (drafts + 1), as it sizes them; a full prompt batch when unknown)"""
    b = head_weights(rep)
    v = rep.get("vocab")
    if with_mtp and rep.get("n_mtp_layers", 0):
        # its cache at the server's context, and its own compute buffer: with a quantized cache, flash attention works
        # from an f16 copy of the whole cache, so the buffer grows with the context whatever the (small) MTP batch
        kv = max(c["kv_bytes"] for c in rep["costs"]) * rep["n_mtp_layers"]
        if CTX:
            kv = kv * CTX // rep["n_ctx"]
        bpe = CACHE_BPE.get(rep.get("cache_type_k", "f16"), 2.0)
        if mtp_f16 and bpe < 2.0:
            b += int(kv * 2.0 / bpe) + 128 * 2**20  # --cascade-mtp-cache f16: the f16 cache, no copy
        else:
            b += kv + (int(kv * 2.0 / bpe) if bpe < 2.0 else 0) + 128 * 2**20
    if v:
        b += (out_rows or rep["n_ubatch"]) * v["n_vocab"] * 4
    return b


def capacity(rep, dev):
    """device memory the layers may use: free memory with the probe's model loaded, plus what the probe held there:
    its layer weights and, on the card of the last layer, the head weights (the probe reads free memory before any
    context, so no cache or logits buffer is in it)"""
    d = next(x for x in rep["devices"] if x["dev"] == dev)
    held = sum(l["weight_bytes"] - (l.get("expert_bytes", 0) if l.get("hybrid") else 0) for l in rep["layers"] if l["dev"] == dev)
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


RAM_SPARE = 2 * GB  # RAM left free on every machine: the system, the server's own buffers, the network stream
EXPS_RE = r"\.ffn_(up|down|gate|gate_up)_(ch|)exps"  # llama.cpp's expert tensors (LLM_FFN_EXPS_REGEX)


def ram_budget(rep, args, m):
    """bytes of RAM the plan may fill on machine m: what was free when it was probed, less RAM_SPARE, or --ram's
    limit for it; 0 when the report does not say (an older probe)"""
    free = rep.get("host", {}).get("ram_free", 0)
    if not free:
        return 0
    b = max(0, free - RAM_SPARE)
    lim = (args.ram_limits or {}).get(rep.get("_label"))
    return b if lim is None else min(b, lim)


class Card:
    def __init__(self, machine, rep, dev, args=None):
        self.machine, self.rep, self.dev = machine, rep, dev
        self.cache = {}
        self.sig = None
        self.ebytes = {l["il"]: l.get("expert_bytes", 0) for l in rep["layers"]}
        # --ram off: no layer weights in RAM (the tables the main machine keeps there still count)
        self.ram_cap = ram_budget(rep, args, machine) if args and args.ram_limits is not False else 0
        if dev < 0:  # the machine's CPU, its layers in RAM
            self.name, self.desc, self.cap = "CPU", "CPU (layers in RAM)", self.ram_cap
            return
        d = next(x for x in rep["devices"] if x["dev"] == dev)
        self.name = d["name"]
        self.desc = d["desc"]
        self.cap = capacity(rep, dev)

    def hyb_delta(self, kind, args, ms_key=None):
        """ms one layer of `kind` costs more with its experts in RAM, as the probe measured it on this machine (on one
        card: the experts' share runs on the CPU, the same for every card); None when not measured"""
        ms_key = ms_key or args.ms_key
        key = ("hyb", kind, args.at, ms_key)
        if key not in self.cache:
            v = None
            if self.dev >= 0 and self.ram_cap > 0:
                for c in self.rep["costs"]:
                    if c.get("hybrid") and c["kind"] == kind:
                        h = layer_cost(self.rep, c["dev"], kind, args.at, ms_key, hybrid=True)
                        n = layer_cost(self.rep, c["dev"], kind, args.at, ms_key)
                        if h is not None and n is not None:
                            v = max(0.0, h - n)
                        break
            self.cache[key] = v
        return self.cache[key]

    def reserve(self, args):
        """memory left free on this card: --reserve-gb, plus half of what the card held before the probe loaded the
        model (a desktop, other programs), up to 1.5 GB more, since that use changes while a server runs"""
        if self.dev < 0:
            return 0
        d = next((x for x in self.rep["devices"] if x["dev"] == self.dev), {})
        return args.reserve_gb * GB + min(0.5 * d.get("idle_used", 0), 1.5 * GB)

    def stage_ms(self, args):
        """fixed cost of one stage step on this card, paid once when it holds any layer (0 for older reports)"""
        for o in self.rep.get("stage_overhead", []):
            if o["dev"] == self.dev:
                return o.get(args.ms_key, o["ms1"])
        return 0.0

    def cost(self, kind, args):
        """(ms, (cache bytes, compute bytes)) of one layer of `kind`, or (None, None) when never probed"""
        key = (kind, args.at, args.ms_key)
        v = self.cache.get(key)
        if v is None:
            c = layer_cost(self.rep, self.dev, kind, args.at, args.ms_key)
            v = (c, None if c is None else kind_bytes(self.rep, self.dev, kind))
            self.cache[key] = v
        return v

    def signature(self):
        """cards with the same signature give the same plans: same machine, model, memory and measured costs"""
        if self.sig is None:
            own = [{k: v for k, v in c.items() if k not in ("dev", "layer")} for c in self.rep["costs"] if c["dev"] == self.dev]
            own += [{k: v for k, v in o.items() if k != "dev"} for o in self.rep.get("stage_overhead", []) if o["dev"] == self.dev]
            self.sig = (self.machine, self.desc, self.cap, json.dumps(own, sort_keys=True))
        return self.sig

    def __repr__(self):
        return f"m{self.machine}:{self.name}"


def gguf_files(path):
    """the shards of a GGUF (NAME-00001-of-0000N.gguf) or the file itself"""
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", path)
    if not m:
        return [path]
    return [f"{m.group(1)}-{i:05d}-of-{m.group(3)}.gguf" for i in range(1, int(m.group(3)) + 1)]


def gguf_meta(path, want):
    """the GGUF metadata keys in want (ints and strings), read from the header only"""
    import struct
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    out = {}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise PlanError(f"{path}: not a GGUF file")
        struct.unpack("<I", f.read(4))
        _, n_kv = struct.unpack("<QQ", f.read(16))

        def rd_str():
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", "replace")

        def rd_val(t):
            if t == 8:
                return rd_str()
            if t == 9:
                (et,) = struct.unpack("<I", f.read(4))
                (n,) = struct.unpack("<Q", f.read(8))
                if et == 8:
                    for _ in range(n):
                        rd_str()
                else:
                    f.seek(sizes[et] * n, 1)
                return None
            return struct.unpack(fmt[t], f.read(sizes[t]))[0]

        for _ in range(n_kv):
            key = rd_str()
            (t,) = struct.unpack("<I", f.read(4))
            v = rd_val(t)
            if key in want or any(key.endswith("." + w) for w in want):
                out[key.split(".", 1)[1] if "." in key and key not in want else key] = v
    return out


def extra_main_bytes(args):
    """what the main machine's last card holds besides the model: a draft model (-md: its weights and a cache at
    --draft-ctx) and an mmproj (its weights and the encoder's compute buffer). 0 without them."""
    total = 0
    if args.draft_model:
        files = gguf_files(args.draft_model)
        total += sum(os.path.getsize(f) for f in files)
        m = gguf_meta(files[0], ("block_count", "embedding_length", "attention.head_count", "attention.head_count_kv",
                                 "attention.key_length", "attention.value_length"))
        n_layer = int(m.get("block_count", 0))
        n_head = int(m.get("attention.head_count", 1) or 1)
        n_kv = int(m.get("attention.head_count_kv", n_head) or n_head)
        d_k = int(m.get("attention.key_length", 0) or m.get("embedding_length", 0) // n_head)
        d_v = int(m.get("attention.value_length", 0) or d_k)
        total += n_layer * n_kv * (d_k + d_v) * args.draft_ctx * 2  # f16 cache
        total += 256 * 2**20  # compute buffer
    if args.mmproj:
        total += os.path.getsize(args.mmproj) + 2**30  # the encoder's compute buffer for a large image
    return total


def assign(cards, layers, kinds, wbytes, args, head_bytes, must=()):
    """cheapest contiguous assignment of `layers` (in order) to `cards` (in order, each may hold none, except the
    card indices in `must`, which hold at least one layer). A card short of memory keeps the experts of some of its MoE
    layers in its machine's RAM, the kinds that cost the least time per byte first, when the probe measured that.
    returns (ms, [(card, first, last), ...], [{"hyb": {kind: count}, "ram": bytes, "ms": ms}, ...]) or None"""
    n = len(layers)
    INF = (float("inf"), float("inf"))
    balance = getattr(args, "objective", "time") == "balance"

    def add(cost, ms):
        # time: the stages run one after another, their sum. balance: pipelined, the slowest stage sets the pace
        return (max(cost[0], ms), cost[1] + ms) if balance else (cost[0] + ms, cost[1] + ms)

    # best[i][j]: cost of placing layers[:j] on cards[:i], as (objective, sum of stage times)
    best = [[INF] * (n + 1) for _ in range(len(cards) + 1)]
    back: list = [[None] * (n + 1) for _ in range(len(cards) + 1)]
    best[0][0] = (0.0, 0.0)
    for i, card in enumerate(cards):
        for j in range(n + 1):
            if best[i][j] == INF:
                continue
            # card i holds layers[j:k]
            mem = card.reserve(args)
            base = card.stage_ms(args)  # a card that holds layers runs one stage step per decode step
            compute = 0
            conv = {}  # kind -> [layers, expert bytes] that could keep their experts in RAM
            if i not in must and best[i][j] < best[i + 1][j]:
                best[i + 1][j], back[i + 1][j] = best[i][j], (j, None, None)
            for k in range(j + 1, n + 1):
                il = layers[k - 1]
                c, kb = card.cost(kinds[il], args)
                if c is None:
                    break
                kv, comp = kb
                compute = max(compute, comp)
                mem += wbytes[il] + kv
                base += c
                eb = card.ebytes.get(il, 0)
                if eb and card.hyb_delta(kinds[il], args) is not None:
                    e = conv.setdefault(kinds[il], [0, 0])
                    e[0] += 1
                    e[1] += eb
                extra = head_bytes if k == n else 0  # the head sits with the last layer, whichever card holds it
                need = mem + compute + extra - card.cap
                ms, ram, hyb = base, 0, {}
                if need > 0:
                    for kd, (cnt, tot) in sorted(conv.items(), key=lambda kv: card.hyb_delta(kv[0], args) * kv[1][0] / kv[1][1]):
                        per = tot / cnt
                        x = min(cnt, math.ceil(need / per))
                        need -= x * per
                        ram += x * per
                        ms += x * card.hyb_delta(kd, args)
                        hyb[kd] = x
                        if need <= 0:
                            break
                    if need > 0 or ram > card.ram_cap:
                        break
                cand = add(best[i][j], ms)
                if cand < best[i + 1][k]:
                    best[i + 1][k], back[i + 1][k] = cand, (j, k, {"hyb": hyb, "ram": int(ram), "ms": ms})
    if best[len(cards)][n] == INF:
        return None
    out, info, j = [], [], n
    for i in range(len(cards), 0, -1):
        prev, k, inf = back[i][j]
        if k is not None:
            out.append((cards[i - 1], layers[prev], layers[k - 1]))
            info.append(inf)
        j = prev
    return best[len(cards)][n][1], list(reversed(out)), list(reversed(info))


def hybrid_layers(layout, info, kinds):
    """the layers that keep their experts in RAM: of each card's range, the first ones of each kind the plan moved"""
    out = {}
    for (c, a, b), inf in zip(layout, info):
        for kd, x in inf["hyb"].items():
            ls = [il for il in range(a, b + 1) if kinds[il] == kd][:x]
            out.setdefault(c.machine, []).extend(ls)
    return {m: sorted(v) for m, v in out.items()}


def ram_free_budget(rep):
    """bytes of RAM free on the machine when probed, less RAM_SPARE, whatever --ram says"""
    return max(0, rep.get("host", {}).get("ram_free", 0) - RAM_SPARE)


def host_tables(layout, rep_of):
    """bytes of the tables (embeddings) each machine keeps in RAM for the layers it holds"""
    span, out = {}, {}
    for c, a, b in layout:
        span.setdefault(c.machine, set()).update(range(a, b + 1))
    for m, ls in span.items():
        out[m] = sum(t["bytes"] for t in rep_of[m].get("inputs", [])
                     if t.get("host") and (not t["used_by"] or ls & set(t["used_by"])))
    return out


def ram_use(layout, info, rep_of, kinds, wbytes, args):
    """RAM each machine fills: experts kept in RAM, layers on its CPU (weights, cache, compute) and the tables its
    layers read (embeddings: on the machine with the layers that use them, everywhere when the report does not say)"""
    use = {}
    span = {}
    for (c, a, b), inf in zip(layout, info):
        use[c.machine] = use.get(c.machine, 0) + inf["ram"]
        span.setdefault(c.machine, set()).update(range(a, b + 1))
        if c.dev < 0:
            comp = 0
            for il in range(a, b + 1):
                kv, cp = c.cost(kinds[il], args)[1]
                use[c.machine] += wbytes[il] + kv
                comp = max(comp, cp)
            use[c.machine] += comp
    for m, ls in span.items():
        for t in rep_of[m].get("inputs", []):
            if t.get("host") and (not t["used_by"] or ls & set(t["used_by"])):
                use[m] += t["bytes"]
    return use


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
LAYOUT_FLAGS = {"--cascade-mtp", "-ts", "--tensor-split", "--cascade-gpu-layers", "--cascade-split", "--cascade-remote", "--cascade-skip-tensors",
                "--cascade-stage-layers", "--cascade-stage-listen", "--cascade-draft-vocab", "--cascade-ts"}
LAYOUT_ENV = {"CASCADE_SPLIT", "CASCADE_REMOTE", "CASCADE_SKIP_TENSORS", "CASCADE_STAGE_LAYERS", "CASCADE_STAGE_LISTEN",
              "CASCADE_GPU_LAYERS", "CASCADE_DRAFT_VOCAB", "CASCADE_TS", "CASCADE_MTP"}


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


def gemm_cards(rep):
    """the CUDA indices of this machine's cards where the probe measured GEMM attention faster for prompt chunks (at the
    largest fill it timed both ways), or None when no card was timed both ways"""
    names = {d["dev"]: d["name"] for d in rep.get("devices", [])}
    best, timed = {}, False
    for c in rep.get("costs", []):
        pts = [p for p in c.get("points", []) if p.get("ms_pp_gemm", -1) >= 0 and p.get("ms_pp", 0) > 0]
        if not pts:
            continue
        timed = True
        p = max(pts, key=lambda q: q["pos"])
        best[c["dev"]] = best.get(c["dev"], True) and p["ms_pp_gemm"] < p["ms_pp"]
    if not timed:
        return None
    out = []
    for dev, on in sorted(best.items()):
        m = re.match(r"CUDA(\d+)$", names.get(dev, ""))
        if on and m:
            out.append(m.group(1))
    return out


def machine_env(rep):
    env = {k: v for k, v in rep.get("env", {}).items() if k not in LAYOUT_ENV}
    g = gemm_cards(rep)
    if g is not None:
        env["GGML_CUDA_FA_GEMM_DEVICES"] = ",".join(g) if g else "none"  # measured per card by the probe
    return env


def ranges_re(idx):
    """regex alternation for a set of layer numbers"""
    return "|".join(str(i) for i in sorted(idx))


def same_model(a, pa, b, pb):
    """two reports describe the same model file: same architecture, layers, layer kinds and layer sizes"""
    why = None
    if a["arch"] != b["arch"]:
        why = f"architecture {a['arch']} and {b['arch']}"
    elif a["n_layer"] != b["n_layer"]:
        why = f"{a['n_layer']} and {b['n_layer']} layers"
    else:
        la = sorted((l["il"], l["kind"], l["weight_bytes"]) for l in a["layers"])
        lb = sorted((l["il"], l["kind"], l["weight_bytes"]) for l in b["layers"])
        if la != lb:
            why = "different layer sizes (another quantization or file?)"
    if why:
        raise PlanError(f"the reports are for different models: {pa} and {pb} have {why}")


def parse_ram(spec):
    """--ram: None (free RAM), False (off) or {machine: bytes}"""
    if spec is None:
        return None
    if spec.strip().lower() in ("off", "0", "none", "no"):
        return False
    out = {}
    for item in spec.split(","):
        m, eq, gb = item.rpartition("=")
        try:
            out[m] = float(gb) * GB
        except ValueError:
            m = ""
        if not eq or not m:
            raise PlanError(f"--ram: '{item}' is not HOST:PORT=GB")
    return out


def parse_cards(spec, machines, labels):
    """--cards M=DEV[+DEV],... -> {M: {DEV, ...}}; an unknown machine or card is an error naming the ones there are"""
    keep = {}
    for item in spec.split(","):
        m, eq, devs = item.partition("=")
        if not eq or not m.strip().isdigit() or not devs:
            raise PlanError(f"--cards: '{item}' is not M=DEV[+DEV] (M: 0 for the main machine, 1.. for the others in order)")
        m = int(m)
        if m >= len(machines):
            raise PlanError(f"--cards: machine {m} is not listed: there are machines 0-{len(machines) - 1}")
        names = [c.name for c in machines[m]]
        bad = [d for d in devs.split("+") if d not in names]
        if bad:
            raise PlanError(f"--cards: machine {m} ({labels[m]}) has no card {', '.join(bad)}: it has {', '.join(names)}")
        keep.setdefault(m, set()).update(devs.split("+"))
    return keep


def card_types(cards):
    """indices of the cards grouped by signature, each group in card order"""
    groups = {}
    for i, c in enumerate(cards):
        groups.setdefault(c.signature(), []).append(i)
    return list(groups.values())


def n_orders(cards, k=None):
    """distinct orders of k of the cards (all when k is None), identical cards counted once"""
    k = len(cards) if k is None else k
    dp = {0: Fraction(1)}  # cards placed -> sum over type counts of 1 / prod(count!)
    for g in card_types(cards):
        nd = {}
        for t, v in dp.items():
            f = Fraction(1)
            for j in range(0, min(len(g), k - t) + 1):
                if j:
                    f /= j
                nd[t + j] = nd.get(t + j, 0) + v * f
        dp = nd
    return int(dp.get(k, 0) * math.factorial(k))


def orders(cards, k=None):
    """itertools.permutations(cards, k) without the orders that only swap identical cards: of each such set it keeps
    the first, so what is left comes in the same order and names the same cards"""
    k = len(cards) if k is None else k
    groups = card_types(cards)
    ptr = [0] * len(groups)
    out, prefix = [], []

    def rec():
        if len(prefix) == k:
            out.append(tuple(cards[i] for i in prefix))
            return
        for i, gi in sorted((g[ptr[gi]], gi) for gi, g in enumerate(groups) if ptr[gi] < len(g)):
            ptr[gi] += 1
            prefix.append(i)
            rec()
            prefix.pop()
            ptr[gi] -= 1
    rec()
    return out


def n_machine_orders(counts):
    """sum over every non-empty ordered subset of the remote machines of the product of their card order counts"""
    e = [1] + [0] * len(counts)  # elementary symmetric sums
    for c in counts:
        for k in range(len(counts), 0, -1):
            e[k] += e[k - 1] * c
    return sum(math.factorial(k) * e[k] for k in range(1, len(counts) + 1))


def exhaustive(evaluate, main_cards, remote_cards, halves, args):
    """every distinct order: the same plans, in the same order, as trying every permutation of the cards"""
    plans = []
    main_orders = orders(main_cards)
    for order in main_orders:
        r = evaluate((), None, order, 0)
        if r:
            plans.append(r)
    if args.use_all:
        # every machine takes layers: each non-empty group of its cards, in every order, each card at least one layer
        remote_orders = [[p for k in range(1, len(rc) + 1) for p in orders(rc, k)] for rc in remote_cards]
    else:
        remote_orders = [orders(rc) for rc in remote_cards]
    cuts = [(o, c) for o in main_orders for c in range(1, len(o))] or [(h, 1) for h in halves]
    for nm in range(1, len(remote_cards) + 1):
        for machines in itertools.permutations(range(len(remote_cards)), nm):
            for card_orders in itertools.product(*(remote_orders[m] for m in machines)):
                for order, cut in cuts:
                    r = evaluate(machines, card_orders, order, cut)
                    if r:
                        plans.append(r)
    return plans


def local_search(evaluate, main_cards, remote_cards, halves, args):
    """hill climbing over card orders, cuts and machine orders, from fastest-first starts; at most --max-orders tries.
    A state is (machines, each machine's card indices in order, main card indices in order, cut); with one main card
    the cut picks how its memory is shared between the first and the last layers."""
    def speed(card):
        t = [card.cost(k, args)[0] for k in {l["kind"] for l in card.rep["layers"]}]
        return float("inf") if any(x is None for x in t) else sum(t) / max(1, len(t))

    def fastest(cards):
        return tuple(sorted(range(len(cards)), key=lambda i: (speed(cards[i]), i)))

    n_main = len(main_cards)
    seen, plans = {}, []

    def score(state):
        if state in seen:
            return seen[state]
        if len(seen) >= args.max_orders:
            return None
        machines, rords, main, cut = state
        if n_main > 1 or not machines:
            order = tuple(main_cards[i] for i in main)
        else:
            order, cut = halves[cut], 1
        card_orders = [tuple(remote_cards[m][i] for i in ro) for m, ro in zip(machines, rords)]
        r = evaluate(machines, card_orders, order, cut)
        seen[state] = r[0] if r else float("inf")
        if r:
            plans.append(r)
        return seen[state]

    def swaps(t, cards):
        for i in range(len(t)):
            for j in range(i + 1, len(t)):
                if cards[t[i]].signature() != cards[t[j]].signature():
                    s = list(t)
                    s[i], s[j] = s[j], s[i]
                    yield tuple(s)

    def neighbours(state):
        machines, rords, main, cut = state
        for s in swaps(main, main_cards):
            yield (machines, rords, s, cut)
        if machines:
            hi = n_main - 1 if n_main > 1 else len(halves) - 1
            lo = 1 if n_main > 1 else 0
            for c in (cut - 1, cut + 1):
                if lo <= c <= hi:
                    yield (machines, rords, main, c)
        for p, (m, ro) in enumerate(zip(machines, rords)):
            rc = remote_cards[m]
            alts = list(swaps(ro, rc))
            if args.use_all:
                out_of = [i for i in range(len(rc)) if i not in ro]
                alts += [ro + (i,) for i in out_of]
                if len(ro) > 1:
                    alts += [ro[:q] + ro[q + 1:] for q in range(len(ro))]
                alts += [ro[:q] + (i,) + ro[q + 1:] for q in range(len(ro)) for i in out_of]
            for a in alts:
                yield (machines, rords[:p] + (a,) + rords[p + 1:], main, cut)
        for p in range(len(machines) - 1):
            ms, rs = list(machines), list(rords)
            ms[p], ms[p + 1], rs[p], rs[p + 1] = ms[p + 1], ms[p], rs[p + 1], rs[p]
            yield (tuple(ms), tuple(rs), main, cut)
        if not args.use_all:
            for p in range(len(machines)):
                ms, rs = machines[:p] + machines[p + 1:], rords[:p] + rords[p + 1:]
                yield (ms, rs, main, cut if ms else 0)
            for u in range(len(remote_cards)):
                if u not in machines:
                    for p in range(len(machines) + 1):
                        yield (machines[:p] + (u,) + machines[p:], rords[:p] + (fastest(remote_cards[u]),) + rords[p:], main,
                               cut if machines else (n_main // 2 if n_main > 1 else len(halves) // 2))

    main0 = fastest(main_cards)
    mid = n_main // 2 if n_main > 1 else len(halves) // 2
    by_speed = sorted(range(len(remote_cards)), key=lambda m: min([speed(c) for c in remote_cards[m]] or [float("inf")]))
    every = tuple(m for m in by_speed if remote_cards[m])
    starts = [] if args.use_all else [((), (), main0, 0)]
    if every:
        starts.append((every, tuple(fastest(remote_cards[m]) for m in every), main0, mid))
    if not args.use_all:
        starts += [((m,), (fastest(remote_cards[m]),), main0, mid) for m in every]
    for state in starts:
        cur = score(state)
        while cur is not None:
            best, best_state = cur, None
            for nb in neighbours(state):
                s = score(nb)
                if s is None:
                    break
                if s < best:
                    best, best_state = s, nb
            if best_state is None:
                break
            state, cur = best_state, best
    return plans, len(seen)


def measure_rtt(hostport, n=5, timeout=2.0):
    """TCP connect time to HOST:PORT, n times: a connect takes one round trip (SYN, SYN-ACK). A bare connect and close
    sends no message, so a stage server sees a client that leaves at once; a closed port answers with a reset, also
    one round trip. Returns (fastest ms, median ms, note)"""
    host, _, port = hostport.rpartition(":")
    try:
        addr = socket.getaddrinfo(host.strip("[]"), int(port), type=socket.SOCK_STREAM)[0]
    except (OSError, ValueError) as e:
        raise PlanError(f"--measure-net: cannot resolve {hostport}: {e}")
    times, refused = [], False
    for _ in range(n):
        with socket.socket(addr[0], addr[1], addr[2]) as s:
            s.settimeout(timeout)
            t = time.perf_counter()
            try:
                s.connect(addr[4])
            except ConnectionRefusedError:
                refused = True
            except OSError as e:
                raise PlanError(f"--measure-net: {hostport} did not answer ({e}): check the address, or give --net-ms")
            times.append((time.perf_counter() - t) * 1000.0)
        time.sleep(0.02)
    note = "port closed, timed the reset" if refused else "port open"
    if statistics.median(times) > 5 * min(times) + 1.0:
        note += "; some connects were slow (a busy stage server?): the fastest is used"
    return min(times), statistics.median(times), note


def link_gbps(host):
    """nominal speed of the local network card that reaches `host` (Linux only; None when unknown, as on most VMs)"""
    try:
        import fcntl
        import struct
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((host, 9))  # sends nothing: only picks the route
            local = s.getsockname()[0]
            for name in os.listdir("/sys/class/net"):
                try:
                    req = struct.pack("256s", name.encode()[:15])
                    if socket.inet_ntoa(fcntl.ioctl(s.fileno(), 0x8915, req)[20:24]) != local:  # SIOCGIFADDR
                        continue
                    with open(f"/sys/class/net/{name}/speed") as f:
                        mbps = int(f.read().strip())
                except (OSError, ValueError):
                    continue
                return mbps / 1000.0 if mbps > 0 else None
    except (OSError, ValueError, ImportError):
        pass
    return None


NET_EFFICIENCY = 0.8  # TCP payload over nominal link speed (1 GbE gave 102 MB/s)


def row_bytes(rep):
    """bytes of one hidden-state row on the wire: f16 (the default), or f32 with --cascade-net-f16 off"""
    a = [str(x) for x in rep.get("args", [])]
    no = ("off", "0", "false", "no")
    f32 = any(x == "--cascade-net-f16" and i + 1 < len(a) and a[i + 1] in no for i, x in enumerate(a))
    f32 = f32 or any(x.startswith("--cascade-net-f16=") and x.split("=", 1)[1] in no for x in a)
    f32 = f32 or str(rep.get("env", {}).get("CASCADE_NET_F16", "")).lower() in no
    return (rep.get("n_hc") or 0) * (4 if f32 else 2)


def measure_net(remotes, main_rep, rows, gbps_arg):
    """per remote machine: ms per decode step for the round trip plus the rows sent there and back"""
    out = []
    for rep, host in remotes:
        lo, med, note = measure_rtt(host)
        gbps, src = gbps_arg, "--net-gbps"
        if gbps is None:
            gbps, src = link_gbps(host.rpartition(":")[0].strip("[]")), "this machine's network card"
        nb = 2 * rows * row_bytes(main_rep)
        xfer = 0.0
        if gbps and nb:
            xfer = nb / (gbps * NET_EFFICIENCY * 1e9 / 8) * 1000.0
            how = f"+ {xfer:.2f} ms for {nb / 1024:.0f} KB there and back at {gbps:g} Gb/s ({src}, {NET_EFFICIENCY:.0%} of it)"
        elif not nb:
            how = "+ rows not counted (the report has no n_hc)"
        else:
            how = "+ rows not counted (link speed unknown: give --net-gbps)"
        print(f"{host}: TCP round trip {lo:.2f} ms (median {med:.2f}, {note}) {how} = {lo + xfer:.2f} ms per step")
        out.append(lo + xfer)
    print()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reports", nargs="+", help="main.json first, then remote.json=HOST:PORT for each stage machine")
    ap.add_argument("--at", type=int, default=None, help="cache fill to plan for (default: the probe's n_ctx)")
    ap.add_argument("--ctx-size", type=int, default=None,
                    help="context the server will run with (default: the probe's); the cache is scaled to it")
    ap.add_argument("--draft", type=int, default=2, help="MTP draft tokens per step (0: plan for 1-token steps)")
    ap.add_argument("--reserve-gb", type=float, default=0.5, help="memory left free on every card")
    ap.add_argument("--draft-model", default=None, metavar="GGUF",
                    help="the server's -md draft model: its weights and cache are budgeted on the main machine's last card")
    ap.add_argument("--draft-ctx", type=int, default=32768, help="the draft model's context (the server's CASCADE_DRAFT_CTX)")
    ap.add_argument("--mmproj", default=None, metavar="GGUF",
                    help="the server's --mmproj: its weights and encoder buffer are budgeted on the main machine's last card")
    ap.add_argument("--net-ms", type=float, default=2.1, help="network round trip per remote stage, ms per step")
    ap.add_argument("--measure-net", action="store_true",
                    help="time TCP connects to each remote HOST:PORT and use that plus the rows' transfer time instead of --net-ms")
    ap.add_argument("--net-gbps", type=float, default=None,
                    help="with --measure-net: link speed in Gb/s for the rows' transfer time (default: this machine's network card, if known)")
    ap.add_argument("--max-orders", type=int, default=2000,
                    help="card orders to try one by one; above this the planner runs a local search instead")
    ap.add_argument("--accept", type=float, default=0.75,
                    help="chance a draft token is right with the full vocabulary (for choosing the draft vocabulary)")
    ap.add_argument("--json", action="store_true", help="print the plan as JSON")
    ap.add_argument("--scripts", metavar="DIR", help="also write main.sh and stage-HOST-PORT.sh launch scripts into DIR")
    ap.add_argument("--cards", default=None,
                    help="only these cards: M=DEV[+DEV],... with M 0 for the main machine, 1.. for the others in order")
    ap.add_argument("--use-all", action="store_true", help="only layouts that give layers to every listed machine")
    ap.add_argument("--ram", default=None, metavar="off|HOST:PORT=GB,...",
                    help="RAM the plan may fill: by default each machine's free RAM as probed, less 2 GiB. off: cards only; "
                         "HOST:PORT=GB,...: at most GB GiB on that machine (as its report is labelled; main for an unlabelled first report)")
    ap.add_argument("--objective", choices=("time", "balance"), default="time",
                    help="time: the least total time per decode step (cards take turns; the default). balance: the "
                         "least time on the busiest card, for pipelined drafts (--cascade-spec-pipe), where every card "
                         "works at once and the slowest one sets the pace")
    ap.add_argument("--bin", default=None, help="engine binary the scripts run (default: the one each machine was probed with)")
    ap.add_argument("--main", choices=("first", "auto"), default="auto",
                    help="auto (the default): try each machine as the main one (it holds the first and last layers, the "
                         "output head and the MTP head) and keep the fastest layout that fits; needs every report as "
                         "report.json=HOST:PORT, else the first report is the main machine. first: always the first")
    args = ap.parse_args()
    try:
        args.ram_limits = parse_ram(args.ram)
        if args.main == "auto" and len(args.reports) > 1 and all("=" in r for r in args.reports):
            import contextlib, copy, io
            best = None
            for i in range(len(args.reports)):
                a = copy.deepcopy(args)
                a.reports = [args.reports[i]] + [r for k, r in enumerate(args.reports) if k != i]
                a.trial, a.scripts, a.json = True, None, False
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        run(a)
                    ms = a.best_ms
                except PlanError:
                    ms = None
                host = args.reports[i].partition("=")[2]
                print(f"main machine {host}: " + (f"{ms:.2f} ms per step" if ms is not None else "no layout fits"))
                if ms is not None and (best is None or ms < best[0]):
                    best = (ms, [args.reports[i]] + [r for k, r in enumerate(args.reports) if k != i])
            if best is None:
                raise PlanError("no layout fits with any machine as the main one: lower --ctx-size, use a smaller "
                                "cache type, or add a machine")
            print(f"main machine: {best[1][0].partition('=')[2]}\n")
            args.reports = best[1]
        run(args)
    except PlanError as e:
        sys.exit(str(e))


def run(args):
    out = sys.stdout
    if args.json:
        sys.stdout = sys.stderr  # --json: stdout carries only the JSON plan
    args.ms_key = "ms3" if args.draft > 0 else "ms1"

    main_rep = load(args.reports[0].partition("=")[0])
    if args.draft > 0 and not main_rep.get("n_mtp_layers", 0):
        args.draft = 0  # no draft head: every step is one token
        args.ms_key = "ms1"
    remotes, paths = [], [args.reports[0]]
    main_rep_path = args.reports[0].partition("=")[0]
    main_label = args.reports[0].partition("=")[2] or "main"
    if main_rep_path != args.reports[0]:
        main_rep = load(main_rep_path)
        args.reports[0] = main_rep_path
    for r in args.reports[1:]:
        path, _, host = r.partition("=")
        remotes.append((load(path), host or "HOST:47500"))
        paths.append(path)
        same_model(main_rep, paths[0], remotes[-1][0], path)
    for rep, path in zip([main_rep] + [rep for rep, _ in remotes], paths):
        if any(args.ms_key not in pt for c in rep["costs"] for pt in c["points"]):
            raise PlanError(f"{path}: no {args.ms_key} timings ({args.draft + 1}-token steps): {OLD_PROBE}, or plan with --draft 0")
    global CTX
    CTX = args.ctx_size
    args.at = min(args.at or main_rep["n_ctx"], CTX or main_rep["n_ctx"])
    if not main_rep["costs"]:
        raise PlanError("the probe could not time any layer of this model alone: run it whole with its normal flags")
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
                print(f"{host}: card {c['dev']} layer kind {c['kind']}: no layer ran alone, cost estimated from layer {c.get('layer', '?')}")
        if rep.get("skipped"):
            print(f"{host}: the probe skipped {', '.join(rep['skipped'])} (it stopped there)")
    net = None  # ms per step for each remote machine; None: --net-ms for each
    if args.measure_net and remotes:
        net = measure_net(remotes, main_rep, args.draft + 1, args.net_gbps)

    n_layer = main_rep["n_layer"]
    kinds = {l["il"]: l["kind"] for l in main_rep["layers"]}
    wbytes = {l["il"]: l["weight_bytes"] for l in main_rep["layers"]}
    if any(il not in kinds for il in range(n_layer)):
        raise PlanError(f"{paths[0]}: the report does not list every layer: {OLD_PROBE}")
    # output head and MTP block sit with the last layers on the main machine; the MTP block also keeps a one-layer
    # cache at n_ctx. Embeddings are left out: llama.cpp keeps the token embeddings on the host.
    # the server keeps slots x (drafts + 1) output rows, drafts being MTP or prompt lookup (up to 16 by default)
    head_bytes = head_cost(main_rep, args.draft > 0, out_rows=max(args.draft, 16) + 1)
    # a draft model and an mmproj load on the card of the last layer too
    head_bytes += extra_main_bytes(args)

    # layer boundaries the probe checked can be machine boundaries (older reports: any)
    split_ok = set(main_rep["split_ok"]) if "split_ok" in main_rep else None
    if split_ok is not None and remotes and not split_ok:
        print("the probe found no layer boundary this model can be split at: planning one machine only\n")
    # label the reports first: a card reads its machine's --ram limit by that label
    main_rep["_label"] = main_label
    for rep, host in remotes:
        rep["_label"] = host
    main_cards = [Card(0, main_rep, d["dev"], args) for d in main_rep["devices"]]
    remote_cards = [[Card(m + 1, rep, d["dev"], args) for d in rep["devices"]] for m, (rep, _) in enumerate(remotes)]
    rep_of = [main_rep] + [rep for rep, _ in remotes]
    if args.ram_limits:
        bad = set(args.ram_limits) - {r["_label"] for r in rep_of}
        if bad:
            raise PlanError(f"--ram: no machine {', '.join(sorted(bad))}: the machines are {', '.join(r['_label'] for r in rep_of)}")

    def cpu_card(m):
        """machine m's CPU as a place for whole layers, when the probe timed layers there and there is RAM to plan on"""
        c = Card(m, rep_of[m], -1, args)
        return c if c.cap > 0 and any(x["dev"] < 0 and not x.get("hybrid") for x in rep_of[m]["costs"]) else None
    cpus = [cpu_card(m) for m in range(len(rep_of))]
    if args.cards:
        keep = parse_cards(args.cards, [main_cards] + remote_cards, [paths[0]] + [h for _, h in remotes])
        main_cards = [c for c in main_cards if 0 not in keep or c.name in keep[0]]
        remote_cards = [[c for c in rc if m + 1 not in keep or c.name in keep[m + 1]] for m, rc in enumerate(remote_cards)]
    if not main_cards:
        raise PlanError("the main machine has no card to plan on" + (" (--cards leaves it none)" if args.cards else ""))

    all_layers = list(range(n_layer))
    halves = shared_main_card(main_cards[0]) if len(main_cards) == 1 else None

    def card_loads(layout, nets, info):
        """ms per decode step on each physical card: its stages add up, a remote machine's round trip counts on it"""
        loads = {}
        for (c, a, b), inf in zip(layout, info):
            key = (c.machine, c.name)
            loads[key] = loads.get(key, 0.0) + inf["ms"]
        for m, ms in nets.items():
            for key in loads:
                if key[0] == m:
                    loads[key] += ms / max(1, sum(1 for k in loads if k[0] == m))
        return loads

    def score(total, layout, nets, info):
        return max(card_loads(layout, nets, info).values()) if args.objective == "balance" else total

    def prompt_read(layout, info):
        """predicted prompt reading (tokens/s, slowest card) for a prompt that fills the cache to --at: prompt chunks
        go through every card at once, so the card with the most chunk time sets the pace, taken at half the fill (the
        attention part grows with it). The MTP layer reads the prompt too, on the last card. None: no chunk timings"""
        per, n_pp = {}, None
        at0 = args.at
        args.at = at0 // 2
        try:
            for i, ((c, a, b), inf) in enumerate(zip(layout, info)):
                t = sum(x * (c.hyb_delta(kd, args, "ms_pp") or 0.0) for kd, x in inf["hyb"].items())
                r = chunk_time(i, c, a, b, layout)
                if r is None:
                    return None
                t += r
                key = (c.machine, c.name, c.dev)
                per[key] = per.get(key, 0.0) + t
                for cc in c.rep["costs"]:
                    for pt in cc["points"]:
                        n_pp = n_pp or pt.get("pp_n")
        finally:
            args.at = at0
        if not per or not n_pp:
            return None
        key, ms = max(per.items(), key=lambda kv: kv[1])
        return 1000.0 * n_pp / ms, key

    def chunk_time(i, c, a, b, layout):
        """ms of one prompt chunk through layers a..b on card c, the faster attention path where both were timed"""
        t = 0.0
        for il in all_layers[all_layers.index(a):all_layers.index(b) + 1]:
            ms = layer_cost(c.rep, c.dev, kinds[il], args.at, "ms_pp")
            mg = layer_cost(c.rep, c.dev, kinds[il], args.at, "ms_pp_gemm")
            if ms is not None and mg is not None and mg >= 0:
                ms = min(ms, mg)  # the faster of the two attention paths the probe timed
            if ms is None:
                return None
            t += ms
        if i == len(layout) - 1 and args.draft > 0:
            full = [k for k in set(kinds.values()) if not k & 1]
            t += layer_cost(c.rep, c.dev, full[0], args.at, "ms_pp") or 0.0 if full else 0.0
        return t

    def evaluate(machines, card_orders, order, cut):
        """the plan for one order of the cards, or None; no machines: the main machine alone. Each machine's CPU, when
        it can hold layers, goes before its cards: llama.cpp keeps a machine's CPU layers first"""
        def with_cpu(m, cs):
            return ([cpus[m]] if cpus[m] else []) + list(cs)
        if not machines:
            r = assign(with_cpu(0, order), all_layers, kinds, wbytes, args, head_bytes)
            return finish(r, {}, [])
        nm = len(machines)
        first = with_cpu(0, order[:cut])
        groups = [with_cpu(m + 1, co) for m, co in zip(machines, card_orders)]
        cards = first + [c for g in groups for c in g] + list(order[cut:])
        # the last card is a main-machine card and must hold layers: the main machine makes the logits (the first
        # stage must be the main machine's too, checked below; every order and cut is tried, so nothing is lost)
        must = {len(cards) - 1}
        if args.use_all:
            must |= {i for i, c in enumerate(cards) if c.machine > 0 and c.dev >= 0}
        r = assign(cards, all_layers, kinds, wbytes, args, head_bytes, must)
        if not r:
            return None
        ms, layout, info = r
        if layout[0][0].machine != 0 or layout[-1][0].machine != 0:
            return None  # the first and last stages take the tokens and make the logits: main machine only
        used = [m for m in machines if any(c.machine == m + 1 for c, _, _ in layout)]
        if len(used) != nm:
            return None  # a machine left empty is the smaller subset, planned on its own
        spans = []
        for m in used:
            own = [(a, b) for c, a, b in layout if c.machine == m + 1]
            spans.append((m, own[0][0], own[-1][1] + 1))
        if split_ok is not None and any(x not in split_ok for _, a, b in spans for x in (a, b)):
            return None  # the probe found the model cannot be split at one of these boundaries
        nets = {m + 1: (args.net_ms if net is None else net[m]) for m in machines}
        return finish(r, nets, spans)

    def finish(r, nets, spans):
        """score a layout; None when a machine's RAM cannot hold its share (unless --allow-storage is in force: then
        that machine maps the model and reads those weights from storage)"""
        if not r:
            return None
        ms, layout, info = r
        use = ram_use(layout, info, rep_of, kinds, wbytes, args)
        tables = host_tables(layout, rep_of)
        # --ram limits the layer weights a machine keeps in RAM; the tables it must keep there (embeddings) only need
        # its free RAM, so a machine with RAM off still holds them without reading anything from storage
        over = {m: u for m, u in use.items() if rep_of[m].get("host", {}).get("ram_free")
                and (u > ram_free_budget(rep_of[m]) or u - tables.get(m, 0) > ram_budget(rep_of[m], args, m))}
        if over and not args.storage:
            return None
        return (score(ms + sum(nets.values()), layout, nets, info), layout, spans, info, use, over)

    # one machine: every order of the main cards. Then the main machine around one or more remote machines (each a
    # middle stage): every subset and order of the remote machines, every order of each machine's cards, every cut of
    # the main cards into a first and a last part. All cards go end to end and one assignment covers them; a remote
    # machine that gets layers costs a round trip. Orders that only swap identical cards are tried once.
    n_main = n_orders(main_cards)
    n_cuts = n_main * (len(main_cards) - 1) if len(main_cards) > 1 else len(halves)
    if args.use_all:
        r_counts = [sum(n_orders(rc, k) for k in range(1, len(rc) + 1)) for rc in remote_cards]
    else:
        r_counts = [n_orders(rc) for rc in remote_cards]
    total = n_main + n_cuts * n_machine_orders(r_counts)
    def search(note=False):
        if total <= args.max_orders:
            found = exhaustive(evaluate, main_cards, remote_cards, halves, args)
        else:
            found, tried = local_search(evaluate, main_cards, remote_cards, halves, args)
            if note:
                print(f"{total} card orders is more than --max-orders {args.max_orders}: tried {tried} with a local search from "
                      f"the fastest-first order, so a better layout may exist (raise --max-orders to try them all)\n")
        if args.use_all:
            found = [p for p in found if len(p[2]) == len(remote_cards)]
        return found

    args.storage = False
    plans = search(note=True)
    bpe = CACHE_BPE.get(main_rep.get("cache_type_k", "f16"), 2.0)
    if not plans and args.draft > 0 and bpe < 2.0 and not getattr(args, "mtp_f16", False):
        # nothing fits: the MTP draft layer's cache in f16 takes less on the last card at its peak (no f16 copy)
        args.mtp_f16 = True
        head_bytes = head_cost(main_rep, True, out_rows=max(args.draft, 16) + 1, mtp_f16=True) + extra_main_bytes(args)
        plans = search()
        if plans:
            print("the layouts fit only with the MTP draft layer's cache in f16: --cascade-mtp-cache f16\n")
    if not plans and any(r.get("host", {}).get("ram_free") for r in rep_of):
        # the last resort: a machine whose share does not fit its RAM maps the model and reads those weights from
        # storage as they are used. The planner has no timing for that: it can be many times slower
        args.storage = True
        plans = search()
    if not plans:
        raise PlanError("no layout fits: lower --ctx-size, use a smaller cache type, or add a machine")
    plans.sort(key=lambda p: p[0])
    # identical cards make identical layouts: keep the first of each (by card model and layer ranges)
    seen, uniq = set(), []
    for p in plans:
        key = tuple((c.machine, c.desc, a, b) for c, a, b in p[1])
        if key not in seen:
            seen.add(key)
            uniq.append(p)
    plans = uniq
    # among layouts within DRAFT_MARGIN of the fastest decode, the one that reads prompts fastest (a card weak at
    # attention, like a P100, holding the last layers can make a long prompt read many times slower for a few % decode)
    reads = [prompt_read(p[1], p[3]) for p in plans]
    if reads[0] is not None:
        near = [i for i, p in enumerate(plans) if p[0] <= plans[0][0] * DRAFT_MARGIN and reads[i] is not None]
        best = max(near, key=lambda i: reads[i][0])
        if best != 0:
            print(f"picked a layout {100 * (plans[best][0] / plans[0][0] - 1):.1f}% slower to decode that reads prompts "
                  f"{reads[best][0] / reads[0][0]:.1f}x faster\n")
            plans.insert(0, plans.pop(best))
            reads.insert(0, reads.pop(best))
    ms, layout, split, info, use, over = plans[0]
    args.best_ms = ms
    if getattr(args, "trial", False):
        return

    print(f"model {main_rep['arch']}, {n_layer} layers, planned at a cache fill of {args.at} tokens, "
          f"{args.draft + 1 if args.draft else 1}-token steps")
    if args.objective == "balance":
        loads = card_loads(layout, {m + 1: (args.net_ms if net is None else net[m]) for m in range(len(remote_cards))
                                    if any(c.machine == m + 1 for c, _, _ in layout)}, info)
        print(f"predicted busiest card per decode step, pipelined: {ms:.2f} ms; one step after another: "
              f"{sum(loads.values()):.2f} ms (best of {len(plans)} distinct layouts)\n")
    else:
        print(f"predicted layer time per decode step: {ms:.2f} ms (best of {len(plans)} distinct layouts)\n")
    if reads[0] is not None:
        r, key = reads[0]
        print(f"predicted prompt reading: ~{r:.0f} t/s averaged over a prompt filling {args.at} tokens; slowest card: "
              f"machine {key[0]} {key[1]}\n")
    hyb = hybrid_layers(layout, info, kinds)
    for (card, a, b), inf in zip(layout, info):
        nh = sum(inf["hyb"].values())
        print(f"  layers {a:3d}-{b:<3d} on machine {card.machine} {card.name:8s} {card.desc}" +
              (f", {nh} of them with their experts in RAM ({inf['ram'] / GB:.1f} GiB)" if nh else ""))
    labels = ["main"] + [h for _, h in remotes]
    tables = host_tables(layout, rep_of)
    for m in sorted(use):
        bud = ram_budget(rep_of[m], args, m)
        if rep_of[m].get("host", {}).get("ram_free"):
            t = tables.get(m, 0)
            print(f"  RAM on machine {m} ({labels[m]}): {use[m] / GB:.1f} GiB of {ram_free_budget(rep_of[m]) / GB:.1f} GiB free"
                  + (f" ({t / GB:.1f} GiB tables, {(use[m] - t) / GB:.1f} GiB layer weights of the {bud / GB:.1f} GiB --ram allows)"
                     if bud < ram_free_budget(rep_of[m]) else "")
                  + (": does not fit, so it maps the model and reads the rest from storage as it runs (slow)" if m in over else ""))
    if over:
        print("\n  nothing fits in the cards and RAM of these machines: the layout above reads weights from storage while it "
              "runs, which the planner cannot time. Add a machine or lower --ctx-size for a faster one.")

    def ram_flags(m, own):
        """machine m's flags for RAM: the experts it keeps there, and the tables its layers do not read left unread"""
        out = []
        if hyb.get(m):
            out += ["-ot", f"^blk\\.({ranges_re(hyb[m])}){EXPS_RE}=CPU"]
        skip = [re.escape(t["name"]) for t in rep_of[m].get("inputs", [])
                if t.get("host") and t["used_by"] and not (own & set(t["used_by"]))]
        return out, skip

    def gpu_layers(m):
        return ",".join(f"{c.name}={a}-{b}" for c, a, b in layout if c.machine == m)

    scripts = {}  # name -> (environment, command as a list)

    def fallback(r):
        return ["-m", r["model"], "-ngl", "99", "--ctx-size", str(CTX or r["n_ctx"]), "-ctk", r["cache_type_k"], "-ctv", r["cache_type_v"]]

    def binary(r):
        # a report from a probe that ran while its binary was rebuilt names it with " (deleted)"
        return args.bin or str(r.get("bin") or "llama-cascade-server").removesuffix(" (deleted)")

    main_cmd = [binary(main_rep)] + machine_args(main_rep, fallback(main_rep))
    main_names = {c.name for c, _, _ in layout if c.machine == 0 and c.dev >= 0}
    main_layers = gpu_layers(0)
    if len(main_names) == 1 and sum(1 for c, _, _ in layout if c.machine == 0 and c.dev >= 0) > 1:
        # one card holds the first and the last layers: a card is listed once, so it gets the whole range; the
        # --cascade-skip-tensors and -ot CPU rules below come first and keep the remote layers off it
        cpu = [f"CPU={a}-{b}" for c, a, b in layout if c.machine == 0 and c.dev < 0]
        first = max([b + 1 for c, a, b in layout if c.machine == 0 and c.dev < 0] or [0])
        main_layers = ",".join(cpu + [f"{next(iter(main_names))}={first}-{n_layer - 1}"])

    def gpu_layers_main():
        return ["--cascade-gpu-layers", main_layers]
    print("\nflags:")
    stage_base = {}
    main_name = "main.cmd" if is_windows(main_rep) else "main.sh"
    if not split:
        ram_ot, _ = ram_flags(0, set(all_layers))
        print(f"  main:   --cascade-gpu-layers {main_layers} {' '.join(shlex.quote(x) for x in ram_ot)}")
        scripts[main_name] = (machine_env(main_rep), main_cmd + gpu_layers_main() + ram_ot)
    else:
        bounds = sorted({x for _, a, b in split for x in (a, b)})
        stage_of = {}  # remote machine -> stage index in the engine's split
        for m, a, b in split:
            stage_of[m] = bounds.index(a) + 1
        remote_set = set(il for _, a, b in split for il in range(a, b))
        ram_ot, ram_skip = ram_flags(0, set(all_layers) - remote_set)
        main_skip = "|".join([f"^blk\\.({ranges_re(remote_set)})\\."] + [f"^{x}" for x in ram_skip])
        print(f"  main:   --cascade-split {','.join(map(str, bounds))} "
              f"--cascade-remote {','.join(f'{stage_of[m]}={remotes[m][1]}' for m, _, _ in split)} \\")
        print(f"          --cascade-gpu-layers {main_layers} \\")
        print(f"          --cascade-skip-tensors '{main_skip}' -ot '^blk\\.({ranges_re(remote_set)})\\.=CPU' {' '.join(shlex.quote(x) for x in ram_ot)}")
        scripts[main_name] = (machine_env(main_rep), main_cmd + [
            "--cascade-split", ",".join(map(str, bounds)),
            "--cascade-remote", ",".join(f"{stage_of[m]}={remotes[m][1]}" for m, _, _ in split)] + gpu_layers_main() + [
            "--cascade-skip-tensors", main_skip,
            "-ot", f"^blk\\.({ranges_re(remote_set)})\\.=CPU"] + ram_ot)
        for m, a, b in split:
            host = remotes[m][1]
            rest = set(range(n_layer + 1)) - set(range(a, b))  # +1: the MTP block sits past the last layer
            s_ot, s_skip = ram_flags(m + 1, set(range(a, b)))
            st_skip = "|".join([f"^blk\\.({ranges_re(rest)})\\.", "^output\\."] + [f"^{x}" for x in s_skip])
            print(f"  stage on {host}: --cascade-stage-layers {a},{b} --cascade-stage-listen 0.0.0.0:{host.rpartition(':')[2]} "
                  f"--cascade-gpu-layers {gpu_layers(m + 1)} \\")
            print(f"          --cascade-skip-tensors '{st_skip}' "
                  f"-ot '^blk\\.({ranges_re(rest)})\\.=CPU' -ot '^output\\.=CPU' {' '.join(shlex.quote(x) for x in s_ot)}")
            r = remotes[m][0]
            ext = ".cmd" if is_windows(r) else ".sh"
            stage_base[host] = 2 + len(machine_args(r, fallback(r)))
            scripts[f"stage-{host.replace(':', '-')}{ext}"] = (machine_env(r), [binary(r), "--cascade-stage"] + machine_args(r, fallback(r)) + [
                "--cascade-stage-layers", f"{a},{b}",
                "--cascade-stage-listen", f"0.0.0.0:{host.rpartition(':')[2]}",
                "--cascade-gpu-layers", gpu_layers(m + 1),
                "--cascade-skip-tensors", st_skip,
                "-ot", f"^blk\\.({ranges_re(rest)})\\.=CPU", "-ot", "^output\\.=CPU"] + s_ot)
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
    if args.draft > 0 and main_name in scripts:
        # the plan counts on MTP drafts: the server drafts only when asked to
        scripts[main_name][1].extend(["--cascade-mtp", str(args.draft)])
        print(f"  MTP drafts: --cascade-mtp {args.draft}")
    if getattr(args, "mtp_f16", False) and main_name in scripts:
        scripts[main_name][1].extend(["--cascade-mtp-cache", "f16"])
    if len(plans) > 1:
        print("\nnext best:")
        for p in plans[1:4]:
            desc = "one machine" if not p[2] else ", ".join(f"remote {remotes[m][1]} layers {a}-{b - 1}" for m, a, b in p[2])
            print(f"  {p[0]:.2f} ms  {desc}: " + ", ".join(f"m{c.machine}:{c.name}={a}-{b}" for c, a, b in p[1]))
    if args.scripts:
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
                              "experts_in_ram": {str(m): v for m, v in hyb.items()},
                              "ram_bytes": {str(m): int(u) for m, u in use.items()}, "reads_from_storage": sorted(over),
                              "main": {"args": scripts[main_name][1][len(main_cmd):]}, "stages": stages}) + "\n")




if __name__ == "__main__":
    main()
