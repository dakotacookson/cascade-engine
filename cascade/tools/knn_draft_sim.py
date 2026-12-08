#!/usr/bin/env python3
"""Replay MTP guesses (llama-cascade-run ddump=FILE) and measure a memory-adapted guesser.

Each record: int32 pos, int32 truth, int32 top8[8], float logit8[8], float h[n_hc].
The kNN guesser keeps, per draft position, the hidden rows and true tokens of the guesses already resolved in this
conversation (causal: a record only sees earlier ones), finds the most similar rows and mixes their token votes into
the MTP head's top-8 distribution. Reports top-1/top-3 hit rates of plain MTP vs MTP+kNN, overall and per quarter of
the conversation, so a guesser that learns as the topic goes on shows a rising curve.

usage: knn_draft_sim.py DUMP N_HC [DUMP N_HC ...]
"""
import sys
import numpy as np


def load(path, n_hc):
    rec = 2 + 8 + 8 + n_hc
    raw = np.fromfile(path, dtype=np.int32)
    raw = raw[: len(raw) // rec * rec].reshape(-1, rec)
    pos = raw[:, 0]
    truth = raw[:, 1]
    top = raw[:, 2:10]
    lg = raw[:, 10:18].view(np.float32)
    h = raw[:, 18:].view(np.float32).astype(np.float32)
    h = h / (np.linalg.norm(h, axis=1, keepdims=True) + 1e-6)
    return pos, truth, top, lg, h


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def run(pos, truth, top, lg, h, k_nn, lam, tau):
    n = len(truth)
    hit1 = np.zeros(n, bool)
    hit3 = np.zeros(n, bool)
    base1 = top[:, 0] == truth
    base3 = (top[:, :3] == truth[:, None]).any(1)
    for i in range(n):
        p = softmax(lg[i])
        score = {int(t): (1 - lam) * float(pi) for t, pi in zip(top[i], p)}
        prev = np.nonzero(pos[:i] == pos[i])[0]
        if lam > 0 and len(prev) > 0:
            sims = h[prev] @ h[i]
            kk = min(k_nn, len(prev))
            sel = np.argpartition(-sims, kk - 1)[:kk]
            w = np.exp((sims[sel] - sims[sel].max()) / tau)
            w /= w.sum()
            for j, wj in zip(prev[sel], w):
                t = int(truth[j])
                score[t] = score.get(t, 0.0) + lam * float(wj)
        ranked = sorted(score, key=lambda t: score[t], reverse=True)
        hit1[i] = ranked[0] == truth[i]
        hit3[i] = truth[i] in ranked[:3]
    return base1, base3, hit1, hit3


def report(name, pos, truth, top, lg, h):
    print(f"== {name}: {len(truth)} guesses ({(pos == 0).sum()} at 1 ahead, {(pos == 1).sum()} at 2 ahead)")
    for p_ahead in (0, 1):
        m = pos == p_ahead
        if m.sum() < 20:
            continue
        args = (pos[m], truth[m], top[m], lg[m], h[m])
        b1, b3, _, _ = run(*args, k_nn=8, lam=0.0, tau=0.05)
        q = np.array_split(np.arange(m.sum()), 4)
        print(f"  {p_ahead + 1} ahead, plain MTP: top1 {b1.mean():.1%} top3 {b3.mean():.1%} | by quarter top3: " +
              " ".join(f"{b3[ix].mean():.0%}" for ix in q))
        for lam in (0.3, 0.5, 0.7):
            for tau in (0.02, 0.05):
                _, _, h1, h3 = run(*args, k_nn=8, lam=lam, tau=tau)
                print(f"  {p_ahead + 1} ahead, MTP+kNN lam {lam} tau {tau}: top1 {h1.mean():.1%} top3 {h3.mean():.1%} | by quarter top3: " +
                      " ".join(f"{h3[ix].mean():.0%}" for ix in q))


if __name__ == "__main__":
    a = sys.argv[1:]
    for path, n_hc in zip(a[0::2], a[1::2]):
        report(path, *load(path, int(n_hc)))
