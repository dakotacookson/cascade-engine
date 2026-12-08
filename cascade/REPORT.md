# Cascade engine: report, 2026-12-08

Model Qwen4-35B-A3B-abliterated-Mix-33G on aibox1: RTX 3080 Ti plus two RTX 3060s, 262K context, q8_0 KV cache,
one request at a time. Speed tests use temp 1, top-p 0.95, top-k 20, min-p 0. Greedy decoding (temp 0) is only
used for the exactness checks. Raw logs are in `~/cascade-logs/queue15.out`, plus `queue13b/14/14b/16/17.out`.

## 1. Head to head with the farm's own flags

Both servers got the same command line, the farm's Mix-33G script with MTP 2. They ran the same benchmark
(`cascade/bench/bench-server.py`, temp 1, seed 42) back to back. Stock is the farm binary
(`llama.cpp-33682/build2/bin/llama-server`). Cascade is `llama-cascade-server` with `CASCADE_SPEC_SAMPLE=1`.

| prompt | stock prefill | cascade prefill | stock decode | cascade decode | decode change |
|---|---|---|---|---|---|
| code, 46 tok | 1.5 s | 8.8 s (first request, cold) | 85.6 t/s | **100.0 t/s** | +17% |
| prose, 48 tok | 0.5 s | 0.4 s | 68.2 t/s | **81.8 t/s** | +20% |
| 30K | 1299 t/s, 23.1 s | **2432 t/s, 12.3 s** | 72.5 t/s | **80.1 t/s** | +10% |
| 120K | 1170 t/s, 102.5 s | **2210 t/s, 54.3 s** | **66.6 t/s** | 63.1 t/s | -5% |
| 240K | 865 t/s (119K reused), 150.5 s | **1797 t/s, 138.7 s (nothing reused)** | 49.2 t/s | **55.6 t/s** | +13% |
| 240K, 2nd turn (cached) | 0.7 s | **0.4 s** | 52.3 t/s | **57.7 t/s** | +10% |

- **Prefill is about 1.9x stock** (2432 vs 1299 t/s at 30K, 2210 vs 1170 at 120K). At 240K cascade prefilled all
  249K tokens from scratch and still finished before stock. Stock reused 119K tokens from the 120K request, because
  it saves state checkpoints during the prefill, which cascade does not do yet (section 5).
- **Decode is 10–20% faster than stock**, except at 120K, where it is 5% slower (see section 5).
- The 8.8 s on the very first request is one-time warm-up after loading. The same prompt took 0.38 s later.

## 2. Exactness (does the output change?)

| check | result |
|---|---|
| plain decode, greedy, code and prose, vs stock one-token decode | **PASS**, 0 tokens differ, max logit diff 0.00000 |
| plain decode, temp 1 seeded, vs stock | **PASS**, 0 tokens differ |
| pipelined prefill vs one stage after the other, 30K / 120K / 240K | **PASS**, max logit diff 0.00000 |
| pipelined generation (pgen), greedy code and prose and temp 1 seeded | **PASS**, all tokens identical to stock |
| MTP 2 and adaptive MTP, greedy code | **PASS**, all tokens identical |
| MTP 2 and adaptive MTP, greedy prose | differs at token 6 (' finds' vs ' ignores') |
| MTP 2, temp 1 seeded code | differs at token 3 |
| server: regenerate the same request from the cache | **PASS**, identical |
| server, MTP off: next turn from the cache vs from scratch (greedy) | **PASS**, 427 of 427 chars identical |
| server, MTP 2: next turn from the cache vs from scratch (greedy) | differs after 97 of 427 chars (MTP rounding, below) |

- **The engine is exact.** Every mode that checks one token at a time is bit-for-bit identical to stock: plain,
  pipelined prefill and pipelined generation.
- **MTP differences are expected.** MTP checks the drafted tokens in one batch, and a batch of 3 rounds slightly
  differently from 3 single steps, so a near-tie can flip. Stock's `--spec-type draft-mtp` verifies in batches the
  same way, so it has the same property. At temp 1 the distribution is unchanged: plain MTP accepts a draft only if
  it equals the sampled token, and speculative sampling uses the standard exact accept/resample rule.
- **The prompt cache is exact.** With MTP off, the cached and from-scratch replies are identical. With MTP on, the
  two runs get different drafts, so the batched verify rounds differently and a near-tie flips. That is the MTP
  property above, not the cache.

## 3. Every decode mode at temp 1, 262K ctx (`llama-cascade-run`, t/s)

| mode | code | prose | 30K | 120K | 240K |
|---|---|---|---|---|---|
| plain (one token per step) | 74.9 | 78.6 | 67.3 | 56.4 | 46.1 |
| MTP 2, 64K draft vocab | 83.5 | 82.8 | **91.5** | **72.4** | 52.0 |
| MTP 2 + speculative sampling | **93.1** | **103.6** | 88.2 | 68.2 | **52.6** |
| adaptive MTP (cost-aware) | 64.8 | 59.2 | 60.0 | 57.9 | 44.5 |
| pipelined generation (pgen) | 40.5* | 65.5 | 71.0 | 35.3 | out of RAM |

Greedy, 16K ctx, for reference: plain 74.5, MTP 2 107.5, adaptive 97.4, pgen 82.2 t/s (code).

Run-to-run spread is about ±10% for MTP at 30K (a rerun after the last fix gave 79.2 t/s with the same
acceptance), and about 3% for plain.

*pgen in this run is noisy. The same test alone (queue 14b) gave 74.5 t/s at 262K ctx, so 40.5 is an outlier from
running after the MTP tests.

**Winner: MTP 2 with the 64K draft vocabulary.** Speculative sampling helps on short prompts and is level at long
ones. It is the server default.

## 4. Other experiments

- **Adaptive (cost-aware) MTP** loses at temp 1. It switches drafting off too often (1.05 tokens per step on code),
  and it keeps paying the rollback-state cost anyway. It is off by default.
- **Pipelined generation (pgen)**, where stage 0 works on the next guess while stage 2 finishes the current token, is
  exact. It wins in greedy mode (82 vs 75 t/s), but at temp 1 only 47–59% of its guesses land (it has to guess 2
  tokens ahead). At best it ties plain, and MTP 2 beats it. At 240K it ran out of host RAM, because the extra
  sequences double the compute buffers. Top-2 guesses (send both candidates down stage 0–1 in one batch) is the only
  thing that could rescue it. That needs branch bookkeeping; it is not built.
- **Gather kernel launch size (done, kept):** the pooled-key gather launched oversized thread blocks. Fixing it is
  bit-exact (all 64 steps have identical logits) and **+3–5% plain decode** (30K 64.0 -> 66.1 t/s, 240K 44.5 ->
  46.8). It is in the binary used for the head to head above.
- **Kernel fusion** was bit-exact, but gave no speed (74.6 vs 73.9).
- **GPU top-k:** the A/B did not run (the engine died in the pgen 240K test just before it). No verdict.

## 5. Next decode and server improvements, by expected payoff

1. **Prefill checkpoints every N tokens** (like stock's context checkpoints), so a long prompt that shares a prefix
   with an earlier one is reused. Stock reused 119K tokens in the 240K test, and cascade reused none.
2. **MTP at 120K:** the server is slower than the harness here (63 vs 72 t/s for the same mode), and slower than
   stock (66.6). Draft acceptance is the same, so the gap is server overhead to profile.
3. **Avoid the full pooled-key gather in the sparse-attention indexer at long context.** About 2.6 ms per token at
   240K, about 12% of decode time. It needs a strided q8_0 indexer kernel.
4. **About 4 ms per token of host/non-kernel time at 240K.** The engram/PLE table is gathered on the host, and the
   stream is handed between stages. CUDA graphs across stages, or device-to-device copies, would cut it.
5. **Warm-up at load** to remove the 8.8 s first-request delay.

## 6. Bigger models over RPC

The core idea holds up. Splitting the model into stages that each own whole layers, and pipelining between them:

- gives about 1.9x prefill at every length, exact
- keeps decode at or above stock
- passes only one 8192-float stream between stages per token

That traffic is small enough for a network link. For a bigger model across aibox1 + aibox3, prefill scales with the
number of stages, and decode pays one hop per stage per step. MTP 2 makes each hop count for about 2 tokens. That is
the case for trying it. The next step would be a stage running on aibox3 over RPC, measured the same way, before
loading anything larger.

## 7. Server status (`llama-cascade-server`, drop-in for `llama-server`)

- Same command line and endpoints as `llama-server`.
- Fixed today: memory at 262K (the scheduler's pipeline-parallel copies doubled the buffers, and the server was
  OOM-killed at 240K), checkpoints moved to host memory, and the MTP context batch reduced to 64.
- MTP off crashed on the first request. The cause was a real engine bug: the stage-input object kept a reference to
  a params copy that no longer existed, and read it when llama.cpp reused a cached graph. MTP mode rebuilt the graph
  every step, so it never hit this. Fixed (the values are copied on every reuse). The MTP-off server passes every
  check (72.5 t/s), and the exactness set re-passes after the fix.
- Farm swap: replace the binary only. The farm script needs no changes. I have not touched any farm config.

## 8. Since the morning report (updated as results land)

**Done and measured:**

| change | result | exact? |
|---|---|---|
| indexer reads the pooled keys in place (strided q8_0 view, no per-token gather of every pool) | plain 240K 45.3 -> **50.6 t/s (+12%)**, MTP 2 240K 51.8 -> **56.1 (+8%)**, plain 120K 56.4 -> 59.7, MTP 2 120K **75.7 t/s** (stock: 66.6) | bit-identical logits, 64 steps at 30K; greedy vs stock PASS |
| MTP-off server crash: stage input read a freed params copy on graph reuse | fixed; MTP-off server passes every check, cached next turn identical to from scratch | yes |
| speculative sampling on by default in the server | the farm runs the binary without env | yes (exact accept rule) |

**Item 2 of the next-steps list (server MTP slower than the harness at 120K) is answered:** per verify step the server
costs the same as the harness (32.7 vs 31.3 ms at 120K, 26.6 vs 26.0 at 30K) and the same as stock (32.8 ms). The gap
was draft acceptance on different prompts, not speed.

**Server, same flags as section 1 (MTP 2, temp 1), after the indexer and get_rows fixes:**

| prompt | stock | morning | now | prefill now (stock) |
|---|---|---|---|---|
| code | 85.6 | 100.0 | **105.4** | |
| prose | 68.2 | 81.8 | **85.4** | |
| 30K | 72.5 | 80.1 | **85.5** | 2559 (1299) |
| 120K | 66.6 | 63.1 | **71.6** | 2223 (1170) |
| 240K | 49.2 | 55.6 | **58.9** | |

Faster than stock at every length. Stock numbers are from the morning session.

**Interval prompt checkpoints** (every 16K tokens, at most 16, saved by each stage right after its chunk): a 240K
prompt sharing ~120K tokens with the previous one restored the checkpoint at 114688 and took 87 s instead of ~141 s.
A follow-up turn on a 249K conversation starts in 0.3 s. Not yet checked token for token at temp 0 on the restore path.
**Warm-up at load:** 6.5 s, before the server reports ready.

**Host time per decode at 240K** (`CASCADE_HOST_PROF=1`, plain): cards spend 4.3 / 7.5 / 1.4 ms in the decode call.
Graph reuse works (254 of 256). The k-pool input fill costs 0.41 ms per card (0.004-0.02 at 16K), and kernel launch
on cards 1 and 2 rises from 0.16 / 0.14 ms at 16K to 1.68 / 0.91 ms at 240K. At 30K CUDA graphs are reused cleanly;
a 240K debug run is next.

**k-pool tables built on the GPU** (`CASCADE_KPOOL_GPU`, default on, linear layout only): the host no longer fills
and uploads index and mask tables over every pool each token (~1.5 MB per stage per token at 240K). Cards 1 and 2 sit
on PCIe x1 and x2 links, which is why their launch time grew with context. Exact: bit-identical logits at 30K (64
steps) and 240K (32 steps), greedy vs stock PASS, MTP accept counts unchanged.

| test (harness) | before | after | stock server |
|---|---|---|---|
| plain 120K | 53.7 | **66.8** (+24%) | |
| MTP 2 120K | 75.4 | **84.2** (+12%) | 66.6 |
| plain 240K | 50.6 | **62.3** (+23%) | |
| MTP 2 240K | 56.2 | **68.8** (+22%) | 49.2 |

Host time per card per token at 240K: inputs 0.44 / 0.41 / 0.42 -> 0.011 / 0.002 / 0.002 ms, launch 0.19 / 1.68 /
0.92 -> 0.10 / 0.15 / 0.12 ms.

**Guess hit rates at temp 1** (true token in MTP top N, earlier guesses right):

| prompt | 1 ahead top 1 / top 3 | 2 ahead top 1 / top 3 / top 4 | 3 ahead top 3 |
|---|---|---|---|
| code | 70% / 91% | 54% / 75% / 81% | 47% |
| 30K | 78% / 90% | 59% / 74% / 80% | 52% |
| 120K | 80% / 89% | 71% / 84% / 86% | 79% |

Early exit (output head on the stream after card 0 or 1) measured 0.0%: almost certainly a broken measurement, parked.

**Memory-adapted guesser, replayed on 2K-token dumps** (kNN over MTP hidden states, 30% mixed in): 2 ahead top 1
57 -> 61% (code) and 51 -> 57% (30K); top 3 79 -> 79% and 70 -> 74%. Helps top 1 a little, does not close the gap.

**Conversation (suffix) cache + MTP 2:** used on 72% of steps at 30K (draft 1.8 ms instead of ~5), 8% on short code.

**Branching cascade** (`pgen=1 pbranch=B`): each front-stage node gets its own sequence, the last stage stays exact.
B=2 is exact (128 tokens vs stock); B=3 diverges (bug, open). It loses on one box:

| mode (temp 1) | code | 30K |
|---|---|---|
| plain | 75.0 | 68.5 |
| **MTP 2** | **83.5** | **95.9** |
| pipelined (pgen) | 77.3 | 62.3 |
| branching B=2 | 54.4 | 9.1 |
| branching B=3 | 45.9 | 5.8 |

Branch hits were 68-78%, as measured. The cost per tick is the problem: on this MoE model each extra token reads other
experts (card 0: 5.2 ms for 1 token, 7.4 for 3, 8.8 for 6), and sequence copy/remove scan the whole cache (62-97 ms
per tick at 30K). To revisit across boxes, where hop latency is idle time worth filling, after the B>=3 bug and the
bookkeeping are fixed.

**Plan agreed:** a branching cascade (pipelined decode with 2-3 guessed branches in flight, exact multi-draft
speculative sampling), fed by an MTP head that adapts to the conversation, with spare boxes supplying guesses instead
of sitting on the critical path; megakernels later. Go/no-go for the branching cascade: top-3 hit rate at 2 ahead.
