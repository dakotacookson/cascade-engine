#!/usr/bin/env python3
"""Checks for cascade-plan.py.

usage: cascade-plan-selftest.py                         synthetic checks (no probe reports needed)
       cascade-plan-selftest.py --compare OLD.py REPORT.json ...
                                                        run OLD.py and this cascade-plan.py on every combination of the
                                                        reports (each model: each report as main, up to two others as
                                                        remote machines, with and without --use-all) and diff the output
       cascade-plan-selftest.py --timing REPORT.json [--old OLD.py]
                                                        time plans for 4, 6 and 8 identical and mixed cards with two
                                                        remote machines, made from copies of a real report

The synthetic checks cover the distinct card orders (against itertools.permutations), the local search fallback and
the error messages for bad input.
"""

import argparse
import concurrent.futures
import copy
import importlib.util
import itertools
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PLAN = os.path.join(HERE, "cascade-plan.py")


def load_plan_module():
    spec = importlib.util.spec_from_file_location("cascade_plan", PLAN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(script, argv, timeout=3600):
    t = time.perf_counter()
    p = subprocess.run([sys.executable, script] + argv, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr, time.perf_counter() - t


def synth_report(n_layer=12, cards=(("CUDA0", "Card A", 1.0, 8),), n_ctx=4096, arch="test", mtp=0):
    """a small report: cards are (name, desc, ms per layer, free GB)"""
    GB = 1024 ** 3
    rep = {"arch": arch, "n_layer": n_layer, "n_ctx": n_ctx, "model": "m.gguf", "cache_type_k": "f16", "cache_type_v": "f16",
           "other_weight_bytes": 100 << 20, "n_ubatch": 512, "n_hc": 1024, "n_mtp_layers": mtp, "split_ok": list(range(1, n_layer)),
           "devices": [], "costs": [], "layers": []}
    for d, (name, desc, ms, free) in enumerate(cards):
        rep["devices"].append({"dev": d, "name": name, "desc": desc, "free_with_model": int(free * GB), "total": int(free * GB) + GB})
        rep["costs"].append({"dev": d, "kind": 0, "layer": 0, "estimated": False, "kv_bytes": 20 << 20, "compute_bytes": 50 << 20,
                             "points": [{"pos": 1024, "ms1": ms, "ms3": ms * 1.2}, {"pos": 4096, "ms1": ms * 1.1, "ms3": ms * 1.3}]})
    rep["layers"] = [{"il": i, "kind": 0, "weight_bytes": 200 << 20, "dev": 0} for i in range(n_layer)]
    return rep


def write(dirname, name, rep):
    path = os.path.join(dirname, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rep, f)
    return path


def check(cond, what, failures):
    print(("ok    " if cond else "FAIL  ") + what)
    if not cond:
        failures.append(what)


def synthetic():
    failures = []
    mod = load_plan_module()

    class C:
        def __init__(self, sig, name):
            self.sig, self.name = sig, name

        def signature(self):
            return self.sig

    for sigs in ("aab", "aaaa", "abcab", "aabbc", "abc"):
        cards = [C(s, f"c{i}") for i, s in enumerate(sigs)]
        for k in range(1, len(cards) + 1):
            want, keys = [], set()
            for p in itertools.permutations(cards, k):
                key = tuple(c.sig for c in p)
                if key not in keys:
                    keys.add(key)
                    want.append(p)
            got = mod.orders(cards, k)
            check([tuple(c.name for c in p) for p in got] == [tuple(c.name for c in p) for p in want],
                  f"orders({sigs}, {k}) = first of each set of permutations, same order", failures)
            check(mod.n_orders(cards, k) == len(want), f"n_orders({sigs}, {k}) = {len(want)}", failures)

    with tempfile.TemporaryDirectory() as tmp:
        a = write(tmp, "a.json", synth_report(cards=[("CUDA0", "Fast", 0.5, 2), ("CUDA1", "Slow", 1.0, 2), ("CUDA2", "Slow", 1.0, 2)]))
        b = write(tmp, "b.json", synth_report(cards=[("CUDA0", "Mid", 0.7, 2), ("CUDA1", "Mid", 0.7, 2)]))
        c = write(tmp, "c.json", synth_report(cards=[("CUDA0", "Mid", 0.7, 2), ("CUDA1", "Mid", 0.7, 2)]))
        code, out, err, _ = run(PLAN, [a, b + "=h1:1", c + "=h2:2", "--json"])
        full = json.loads(out) if code == 0 else None
        check(code == 0, "plans three synthetic machines", failures)
        code, out2, err2, _ = run(PLAN, [a, b + "=h1:1", c + "=h2:2", "--json", "--max-orders", "1"])
        local = json.loads(out2) if code == 0 else None
        check(code == 0 and "local search" in err2, "--max-orders 1 runs the local search and says so", failures)
        check(full is not None and local is not None and abs(local["ms"] - full["ms"]) < 1e-9,
              f"local search finds the same best time here ({full and full['ms']:.3f} / {local and local['ms']:.3f} ms)", failures)

        other = write(tmp, "other.json", synth_report(n_layer=14, cards=[("CUDA0", "Fast", 0.5, 8)]))
        code, out, err, _ = run(PLAN, [a, other + "=h:1"])
        check(code != 0 and "different models" in err and "Traceback" not in err, "different models: " + err.strip()[:100], failures)

        quant = synth_report(cards=[("CUDA0", "Fast", 0.5, 8)])
        for l in quant["layers"]:
            l["weight_bytes"] //= 2
        q = write(tmp, "q.json", quant)
        code, out, err, _ = run(PLAN, [a, q + "=h:1"])
        check(code != 0 and "different models" in err and "Traceback" not in err, "same model, other quantization: " + err.strip()[:100], failures)

        old = synth_report()
        del old["costs"][0]["compute_bytes"]
        o = write(tmp, "old.json", old)
        code, out, err, _ = run(PLAN, [o])
        check(code != 0 and "older" in err and "Traceback" not in err, "older probe report: " + err.strip()[:100], failures)

        nomt = synth_report(mtp=1)
        for c_ in nomt["costs"]:
            for pt in c_["points"]:
                del pt["ms3"]
        n3 = write(tmp, "noms3.json", nomt)
        code, out, err, _ = run(PLAN, [n3])
        check(code != 0 and "ms3" in err and "Traceback" not in err, "report without ms3 timings: " + err.strip()[:100], failures)

        bad = write(tmp, "bad.json", {"hello": 1})
        code, out, err, _ = run(PLAN, [bad])
        check(code != 0 and "Traceback" not in err, "not a probe report: " + err.strip()[:100], failures)
        with open(os.path.join(tmp, "junk.json"), "w") as f:
            f.write("{")
        code, out, err, _ = run(PLAN, [os.path.join(tmp, "junk.json")])
        check(code != 0 and "Traceback" not in err, "bad JSON: " + err.strip()[:100], failures)
        code, out, err, _ = run(PLAN, [os.path.join(tmp, "missing.json")])
        check(code != 0 and "Traceback" not in err, "missing file: " + err.strip()[:100], failures)

        tiny = write(tmp, "tiny.json", synth_report(cards=[("CUDA0", "Small", 0.5, 0.5)]))
        code, out, err, _ = run(PLAN, [tiny])
        check(code != 0 and "no layout fits" in err and "Traceback" not in err, "no card fits: " + err.strip()[:100], failures)

        for spec, what in (("0=CUDA9", "unknown card"), ("3=CUDA0", "unknown machine"), ("x=CUDA0", "bad syntax"), ("0", "no cards")):
            code, out, err, _ = run(PLAN, [a, b + "=h1:1", "--cards", spec])
            check(code != 0 and "--cards" in err and "Traceback" not in err, f"--cards {spec} ({what}): " + err.strip()[:100], failures)

        one = write(tmp, "one.json", synth_report(cards=[("CUDA0", "Fast", 0.5, 8)]))
        sd = os.path.join(tmp, "s1")
        code, out, err, _ = run(PLAN, [one, "--scripts", sd])
        txt = open(os.path.join(sd, "main.sh")).read() if code == 0 else ""
        check("--cascade-gpu-layers CUDA0=0-11" in txt, "one-machine, one-card script has an explicit --cascade-gpu-layers", failures)
        sd = os.path.join(tmp, "s2")
        code, out, err, _ = run(PLAN, [one, b + "=h1:1", "--use-all", "--scripts", sd])
        txt = open(os.path.join(sd, "main.sh")).read() if code == 0 else ""
        check("--cascade-gpu-layers CUDA0=0-11" in txt and "--cascade-split" in txt,
              "shared main card with a remote machine: script has an explicit --cascade-gpu-layers", failures)

        # RAM off on a machine that must keep its embedding tables in RAM: the tables need only its free RAM, so the
        # plan keeps every layer weight on the cards and reads nothing from storage
        GBy = 1024 ** 3
        tab = synth_report(cards=[("CUDA0", "Fast", 0.5, 8)])
        tab["host"] = {"ram_free": 8 * GBy, "threads": 8}
        tab["inputs"] = [{"name": "token_embd.weight", "bytes": 3 * GBy, "host": True, "used_by": []}]
        tb = write(tmp, "tables.json", tab)
        for extra, what in (([], "RAM on"), (["--ram", "main=0"], "RAM off")):
            code, out, err, _ = run(PLAN, [tb, "--json"] + extra)
            res = json.loads(out.strip().splitlines()[-1]) if code == 0 else {}
            check(code == 0 and res.get("reads_from_storage") == [] and not res.get("experts_in_ram"),
                  f"{what}: embedding tables in free RAM do not make the plan read from storage", failures)
    print(f"\n{len(failures)} failed" if failures else "\nall passed")
    return 1 if failures else 0


def model_key(path):
    with open(path, encoding="utf-8") as f:
        r = json.load(f)
    return (r["arch"], r["n_layer"], tuple(sorted((l["il"], l["kind"], l["weight_bytes"]) for l in r["layers"])))


def compare(old, reports, jobs):
    groups = {}
    for r in reports:
        try:
            groups.setdefault(model_key(r), []).append(r)
        except (OSError, ValueError, KeyError) as e:
            print(f"skip {r}: {e}")
    cases = []
    for g in groups.values():
        for main in g:
            rest = [r for r in g if r != main]
            for n in range(0, min(2, len(rest)) + 1):
                for rem in itertools.permutations(rest, n):
                    argv = [main] + [f"{r}=10.0.0.{i + 1}:4750{i}" for i, r in enumerate(rem)]
                    cases.append(argv)
                    if rem:
                        cases.append(argv + ["--use-all"])
    print(f"{len(cases)} cases from {len(reports)} reports in {len(groups)} model groups")
    diffs, t_old, t_new = 0, 0.0, 0.0

    def one(argv):
        res = []
        for script in (old, PLAN):
            with tempfile.TemporaryDirectory() as tmp:
                code, out, err, dt = run(script, argv + ["--json", "--scripts", tmp])
                files = {}
                for name in sorted(os.listdir(tmp)):
                    with open(os.path.join(tmp, name), encoding="utf-8") as f:
                        files[name] = f.read().replace(tmp, "DIR")
                res.append((code, out, err.replace(tmp, "DIR"), files, dt))
        return argv, res

    with concurrent.futures.ThreadPoolExecutor(jobs) as ex:
        for argv, (o, n) in ex.map(one, cases):
            t_old += o[4]
            t_new += n[4]
            if o[:4] != n[:4]:
                diffs += 1
                print("DIFF", " ".join(os.path.basename(a) for a in argv), flush=True)
                for what, i in (("exit code", 0), ("json", 1), ("text", 2), ("scripts", 3)):
                    if o[i] != n[i]:
                        print(f"  {what} differs:\n    old: {str(o[i])[:600]}\n    new: {str(n[i])[:600]}")
    print(f"{diffs} of {len(cases)} cases differ; total time old {t_old:.1f} s, new {t_new:.1f} s")
    return 1 if diffs else 0


def timing(report, old, limit=120):
    with open(report, encoding="utf-8") as f:
        base = json.load(f)

    def machine(n, mixed):
        rep = copy.deepcopy(base)
        devs = rep["devices"]
        costs = {}
        for c in rep["costs"]:
            costs.setdefault(c["dev"], []).append(c)
        src = [devs[i % len(devs)] for i in range(n)] if mixed else [devs[0]] * n
        rep["devices"], rep["costs"] = [], []
        for d, s in enumerate(src):
            nd = dict(s, dev=d, name=f"CUDA{d}", free_with_model=s["total"] - (1 << 30))
            rep["devices"].append(nd)
            for c in costs.get(s["dev"], []):
                rep["costs"].append(dict(c, dev=d))
        for l in rep["layers"]:
            l["dev"] = -1  # no card holds probe weights: free memory is the card's own
        rep.pop("vocab", None)
        return rep

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for mixed in (False, True):
            for n in (4, 6, 8):
                m = write(tmp, f"main-{n}-{mixed}.json", machine(n, mixed))
                r1 = write(tmp, f"r1-{n}-{mixed}.json", machine(3, mixed))
                r2 = write(tmp, f"r2-{n}-{mixed}.json", machine(2, mixed))
                argv = [m, r1 + "=10.0.0.2:47500", r2 + "=10.0.0.3:47500", "--json"]
                line = [f"{n} main cards, {'mixed' if mixed else 'identical'}"]
                for script in ([old] if old else []) + [PLAN]:
                    try:
                        code, out, err, dt = run(script, argv, timeout=limit)
                        ms = json.loads(out)["ms"] if code == 0 else None
                        note = " (local search)" if "local search" in err else ""
                        line.append(f"{os.path.basename(script)}: {dt:.1f} s, {ms if ms is None else round(ms, 3)} ms{note}")
                    except subprocess.TimeoutExpired:
                        line.append(f"{os.path.basename(script)}: over {limit} s, stopped")
                print("  " + "; ".join(line), flush=True)
                rows.append(line)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compare", metavar="OLD", help="older cascade-plan.py to compare against")
    ap.add_argument("--timing", metavar="REPORT", help="probe report to build the timing machines from")
    ap.add_argument("--old", help="with --timing: also time this older cascade-plan.py")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("reports", nargs="*")
    a = ap.parse_args()
    if a.compare:
        return compare(a.compare, a.reports, a.jobs)
    if a.timing:
        return timing(a.timing, a.old)
    return synthetic()


if __name__ == "__main__":
    sys.exit(main())
