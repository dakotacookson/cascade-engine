#!/usr/bin/env python3
# long-context reasoning test: thousands of small word problems fill the context, the model solves a few picked from
# anywhere in it; answers checked against the key. Turn 2 asks for three more (served from the cache).
# usage: long-reason.py gen N_PROBLEMS OUT_PREFIX            -> OUT_PREFIX.txt (problems) and OUT_PREFIX.json (key)
#        long-reason.py run PORT LABEL OUT_PREFIX [temps]     -> speed and correctness, default temps 0,1
import json, os, random, re, sys, time, urllib.request

LOG_DIR = os.environ.get("CASCADE_LOG_DIR", "cascade-logs")
os.makedirs(LOG_DIR, exist_ok=True)

NAMES = ["Ana", "Ben", "Cara", "Dev", "Eli", "Fay", "Gus", "Hana", "Ivo", "Jun", "Kai", "Lena", "Milo", "Nia", "Omar",
         "Pia", "Quin", "Rosa", "Sam", "Tia", "Uma", "Vic", "Wes", "Xia", "Yuri", "Zoe"]
THINGS = ["a restaurant bill", "a taxi fare", "a concert ticket order", "a grocery run", "a hotel booking",
          "a birthday gift", "a camping trip", "a board game order", "a pizza order", "a museum visit"]


def gen(n, prefix):
    rnd = random.Random(1234)
    key = {}
    lines = ["Below are numbered word problems. Each has exactly one answer in whole dollars. You will be asked to "
             "solve some of them.\n"]
    for i in range(1, n + 1):
        a, b, c = rnd.sample(NAMES, 3)
        base = rnd.randint(5, 60)
        k = rnd.randint(2, 4)
        d = rnd.randint(1, 25)
        pa, pb, pc = k*base, base, base + d
        total = pa + pb + pc
        thing = rnd.choice(THINGS)
        lines.append(f"Problem #{i}: {a}, {b} and {c} shared {thing} costing ${total}. {a} paid {k} times what {b} "
                     f"paid, and {c} paid ${d} more than {b}. How much did each pay?")
        key[i] = {a: pa, b: pb, c: pc}
    open(prefix + ".txt", "w").write("\n".join(lines) + "\n")
    json.dump(key, open(prefix + ".json", "w"))
    print(f"{n} problems, {sum(len(x) for x in lines)} chars -> {prefix}.txt")


def post(url, body):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=7200).read())


def check(content, key, picks):
    ok = 0
    for p in picks:
        want = key[str(p)]
        # the last mention of "#p" is the final answer line (worked lines come first, often without $ amounts)
        ms = list(re.finditer(rf"#\s*{p}\b(.*?)(?=#\s*\d+\b|\Z)", content, re.S))
        seg = ms[-1].group(1) if ms else ""
        got = {}
        for name in want:
            mm = re.findall(rf"{name}\D{{0,25}}?\$\s*(\d+)", seg)
            got[name] = int(mm[-1]) if mm else None
        good = got == want
        ok += good
        print(f"    #{p}: {'right' if good else 'WRONG'} got {got} want {want}")
    return ok


def run(port, label, prefix, temps):
    url = f"http://127.0.0.1:{port}"
    t0 = time.time()
    while time.time() - t0 < 1800:
        try:
            if urllib.request.urlopen(url + "/health", timeout=5).status == 200:
                break
        except Exception:
            pass
        time.sleep(3)
    problems = open(prefix + ".txt").read()
    key = json.load(open(prefix + ".json"))
    n = len(key)
    rnd = random.Random(99)
    for temp in temps:
        picks1 = sorted(rnd.sample(range(1, n + 1), 3))
        picks2 = sorted(rnd.sample(range(1, n + 1), 3))
        ask = lambda ps: (f"Solve problems #{ps[0]}, #{ps[1]} and #{ps[2]}. For each, find it above, reason briefly, then "
                          f"give one line in the form '#N: Name $X, Name $Y, Name $Z'.")
        msgs = [{"role": "user", "content": problems + "\n" + ask(picks1)}]
        body = {"messages": msgs, "temperature": temp, "top_p": 0.95, "top_k": 20, "max_tokens": 2048, "seed": 5}
        total_ok = 0
        for turn, picks in ((1, picks1), (2, picks2)):
            t1 = time.time()
            r = post(url, body)
            wall = time.time() - t1
            t = r["timings"]
            m = r["choices"][0]["message"]
            content = m.get("content") or ""
            print(f"===== {label} temp {temp} turn {turn}: prompt {t['prompt_n'] + t.get('cache_n', 0)} "
                  f"(cached {t.get('cache_n', 0)}) prefill {t['prompt_per_second']:.1f} t/s {t['prompt_ms']/1000:.1f} s | "
                  f"decode {t['predicted_n']} tok {t['predicted_per_second']:.1f} t/s | "
                  f"drafts {t.get('draft_n_accepted', 0)}/{t.get('draft_n', 0)} | wall {wall:.1f} s")
            total_ok += check(content, key, picks)
            with open(f"{LOG_DIR}/longreason-{label}-t{temp}-turn{turn}.txt", "w") as f:
                f.write((m.get("reasoning_content") or "") + "\n=====\n" + content + "\n")
            msgs = msgs + [{"role": "assistant", "content": content, "reasoning_content": m.get("reasoning_content") or ""},
                           {"role": "user", "content": ask(picks2)}]
            body = dict(body, messages=msgs)
        print(f"  {label} temp {temp}: {total_ok} of 6 right")


def regrade(label, prefix, temps):
    # re-score saved replies ($CASCADE_LOG_DIR/longreason-LABEL-tT-turnN.txt) with the same picks as run()
    key = json.load(open(prefix + ".json"))
    rnd = random.Random(99)
    for temp in temps:
        picks = [sorted(rnd.sample(range(1, len(key) + 1), 3)), sorted(rnd.sample(range(1, len(key) + 1), 3))]
        ok = 0
        for turn in (1, 2):
            txt = open(f"{LOG_DIR}/longreason-{label}-t{temp}-turn{turn}.txt").read()
            content = txt.split("\n=====\n", 1)[1] if "\n=====\n" in txt else txt
            print(f"  {label} temp {temp} turn {turn}:")
            ok += check(content, key, picks[turn - 1])
        print(f"  {label} temp {temp}: {ok} of 6 right")


if __name__ == "__main__":
    if sys.argv[1] == "regrade":
        regrade(sys.argv[2], sys.argv[3], [float(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "0,1").split(",")])
    elif sys.argv[1] == "gen":
        gen(int(sys.argv[2]), sys.argv[3])
    else:
        temps = [float(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "0,1").split(",")]
        run(int(sys.argv[2]), sys.argv[3], sys.argv[4], temps)
