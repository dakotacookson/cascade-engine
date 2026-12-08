# Cascade Engine: plan

A llama.cpp fork built for one model on one farm. Tokens move through the cluster like cars on a racetrack: each
track section is a GPU stage, several cars are on the track at once, and a pit lane (the compute reserve) holds
cars running on a guess until the real result confirms them.

- **Model:** `Qwen4-35B-A3B-abliterated-Mix-33G.gguf` (`~/llama-models/`), arch `qwen4exp`. Only this model.
- **Base:** llama.cpp (`~/llama.cpp`, upstream as a remote). Already runs `qwen4exp`, its DSV4 compressed KV
  cache, and `--spec-type draft-mtp`.
- **Ideas borrowed from:** Strata (`~/ref/strata`, MIT; credit kept in NOTICE). Its `docs/QWEN4_35B.md` covers this
  exact model.

## 1. The model, as measured from the GGUF

| Part | Size (this file) | Read per token | Notes |
|---|---|---|---|
| Routed experts (41 layers × 256, top-8) | 17.5 GiB | ~0.55 GiB | Q4_K / Q5_K / IQ4_XS |
| Engram / PLE n-gram table (`per_layer_token_embd`) | **10.7 GiB** | a few rows (KB) | layer 1 only; hash runs on the CPU from token IDs |
| Attention, DeltaNet, shared expert, hyper-connections, head | ~2.6 GiB | all of it | 30 DeltaNet + 10 sparse-attention layers |
| MTP layer (`blk.40`) | in the file | per draft | llama.cpp `draft-mtp` |
| KV cache | int8 ≈ **10.5 KB per token** | top-2048 rows + index | only the 10 attention layers; 1M tokens ≈ 10 GiB |

The consequences:
- **Decode does not slow down much at 1M.** Sparse attention reads its top 2,048 rows plus a compressed index, not
  the whole cache. Strata measured 110 tok/s decode on a 1M-token prompt (3× V100). Earlier I said the KV cache
  would set the speed at 1M; for this model that was wrong.
- **The engram table is 10.7 GiB of VRAM that hardly gets read.** Moving it to host RAM is the cheapest big win.
- **The hop between stages is about 16 KB per token** (4 hyper-connection streams × 2048 × 2 bytes). 1GbE carries
  that easily, so each hop costs about one round trip.
- **MTP drafts are accepted only about 40% of the time** (Strata, `--spec 4`). Guessed cars will often be wrong, so
  the plan has to stay useful when they are.

Reference point: Strata gets 78 tok/s on 1× V100, 100 tok/s on 3× V100, and 117–123 tok/s with MTP (single user).

## 1b. How Strata runs Qwen4 (read from `~/ref/strata`, engine `engine/src/q4lite`)

Strata is its own engine, not llama.cpp, and many of its fastest kernels are Blackwell-only (`*_bw.cu`). So we port
its **ideas**, not its code.

| Strata does | Where | What we take |
|---|---|---|
| Engram table in RAM, or read from the SSD when RAM is short; **16 rows per token**; a small "hot seed" can live on the GPU | `q4_main.cpp:633`, `ngram/ple_reader.cpp`, `--ple-io` | Phase 1: same, with the table in host RAM on aibox1 |
| **Speculation without snapshots:** the check window runs with the DeltaNet state left untouched (the window's inputs are kept); commit then **replays only the accepted tokens** into the state. The engram conv history and the last-two-token context are restored and replayed the same way | `q4_engine.hpp:100-120`, `q4_gdn.cu:722,813` (`gdn_commit_dev`) | Phase 3 pit lane: verify, then commit-by-replay per stage |
| **Tree checking:** up to 16 draft branches are checked in one pass, and only the winning path is replayed into the state | `q4_gdn.cu:293-466` (Tree16) | Phase 3: tree drafts to get past the 40% single-guess acceptance |
| Suffix-tree prompt-lookup drafter, and a draft-size policy driven by **measured** time per round | `spec/suffix_drafter.cpp`, `spec/draft_policy.cpp` | Phase 3/4: drafting source and adaptive depth |
| Layer split with **pipelined groups**: different requests sit on different cards at once (our phase 2) | `docs/BATCHING.md` | Phase 2 has a working example to copy |
| **But the pipelined groups run no drafts.** Strata runs either drafting or pipelining, never both | `docs/BATCHING.md:62-64`, `QWEN4_35B.md` §11 (`--batch-mtp` refused on a layer split) | **This is our new part:** speculative cars inside the pipeline |
| int8 KV is the default for this model (KL 0.007 against fp16; needle passes at 4K and 32K) | `QWEN4_35B.md` §5 | Phase 1: q8_0 KV |
| All-cards split (tensor split through pinned host memory): about 1.5–2× in one box, but **only on identical cards** | `docs/SPLIT_ENGINE.md` | Not for aibox1 (mixed cards, 3060 on x1). Maybe later for 2× 3060 alone |

## 1c. Measured on the farm (phase 0, 2026-12-08)

Tools: `cascade/probe/bw_probe.cu`, `cascade/probe/net_probe.py` in `~/cascade-engine`.

| aibox1 card | Read bandwidth | % of spec | 16 KB host→card | 16 KB card→card |
|---|---|---|---|---|
| 3080 Ti (x16) | 864 GB/s | 95% | 3.6 µs | 28–37 µs |
| 3060 #1 (x1) | 342 GB/s | 95% | 26.6 µs | 46–48 µs |
| 3060 #2 (x2) | 342 GB/s | 95% | 16.3 µs | 29–48 µs |

- An empty kernel launch costs 4.1 µs on each card. No peer-to-peer between cards (the VM has no P2P), so
  card-to-card copies go through host memory.

| aibox1 ↔ aibox3 over 1GbE (TCP_NODELAY, Python) | Median | p99 |
|---|---|---|
| 4 B round trip (token ID) | 0.22 ms | 0.32 ms |
| 16 KB round trip (one token's hidden state) | 0.55 ms | 0.77 ms |
| 48 KB round trip (a 3-token check window) | 1.25 ms | 2.15 ms |
| Bulk | 102 MB/s | |

- aibox1 is a VM with a virtio network card. Its Mellanox ConnectX-3 cards (the RDMA fork) are not passed through.
- aibox1 has **23 GB of RAM**. The engram table (10.7 GiB) already lives there through `-ot`, which leaves no room
  for a RAM-resident KV cache. The KV cache stays in VRAM.
- Farm config already has engram on the CPU and q8_0 KV, so phase 1 items 2–3 are done. The farm builds from
  llama.cpp PR 33682 (sparse decode for this model), so cascade-engine branches from it.
- Not reachable yet: aibox2 (SSH host key not trusted from aibox1), main rig (no SSH on the LAN).

## 1d. Baseline speed, stock llama.cpp (phase 0, 2026-12-08)

Generation tok/s, 400 tokens, `cascade/bench/baseline.py`. Each prompt runs twice; the second (warm) run is
shown, because the first run of each prompt is often slower. "long" is generation after a 30K-token prompt.

| Config | aibox1 code | prose | edit | long | aibox3 code | prose | edit | long |
|---|---|---|---|---|---|---|---|---|
| MTP off | 67 | 63 | 75 | 59 | 34 | 35 | 48 | 32 |
| MTP, 2 drafts (farm) | **77** | 66 | **105** | 52 | 40 | 36 | **74** | 38 |
| MTP, 3 drafts | 75 | 52 | 108 | 52 | 43 | 25 | 60 | 30 |

Acceptance per draft position (MTP 2, aibox3): 1st guess 64-97%, 2nd 25-72%. Edit text is the most predictable,
prose the least.

What this says:
- A fixed draft count is a compromise. 3 drafts helps edits on aibox1 but hurts prose badly on both boxes.
- On aibox1, MTP makes generation after a long prompt **slower** (52 vs 59). To be explained with the trace.
- Long prompts barely slow generation without MTP (59 vs 63 on aibox1): the sparse attention works.
- aibox1 at 262144 context with MTP runs card 2 out of memory (cuBLAS workspace). The farm config is at that edge
  too. The benches use 131072.

## 1e. First real win: keep the engram table in RAM (`--lazy-mode off`)

llama.cpp's lazy mode (default `auto`: on for tensors over 4 GiB; the farm config sets `on`) reads
`per_layer_token_embd` rows from the file on demand, through mmap, at every step. `--load-mode none` does not change
that. The trace (`CASCADE_TRACE`) showed what it costs:

| CPU engram step | aibox1 (local SSD) | aibox3 (NAS) |
|---|---|---|
| per 3-token check, median | 6.1 ms (rows in RAM: 0.03 ms) | 14.0 ms, 32% of the step |
| per 1024-token prompt chunk | 214 ms | 1,540 ms, 49% of the chunk |

aibox1, MTP 2, same flags plus `--lazy-mode off` (warm runs):

| | Farm today | Lazy off |
|---|---|---|
| Code | 77 | **95-99** (+25%) |
| Prose | 66 | **82-85** (+27%) |
| Edit | 105 | **114** (+9%) |
| After 30K prompt | 52 | **84** (+62%) |
| Reading 30K prompt | 642 | **1,366** (2.1x) |

It needs ~11 GiB of free RAM per box (both have 23 GB). All benches use it from now on. Earlier drafting results
(1d, round 1 and 2) were measured with the stall, so they are re-run.

Also from the aibox3 trace: **the P100 is aibox3's slowest card** (13.8 ms of a 47 ms check step) even though it has
the most bandwidth there. Pascal has no fast int8 dot product for the quantized kernels, so the planner must use
measured stage times, not bandwidth.

## 1f. Drafting with the engram fix in place (phase 1b round 3, aibox1)

| aibox1, lazy off | Code | Prose | Edit | Long |
|---|---|---|---|---|
| MTP 2 | **95-99** | **82-85** | 114 | **84** |
| MTP up to 4, stop below 50% | 80 | 64-66 | 85 | 61 |
| Prompt lookup + MTP 4 (50%) | 56-69 | 54-62 | **122-149** | 61 |

| aibox3, lazy off | Code | Prose | Edit | Long | Prompt |
|---|---|---|---|---|---|
| MTP 2 | 60-68 | 55-56 | 77-81 | 53 | 638 t/s |

- With the engram stall gone, extra MTP drafts cost more than they save (each draft step is ~1.8 ms on the 3060
  that holds the MTP layer). MTP 2 is the best general setting on aibox1.
- Prompt lookup only drafts on repeated text, but then drafts 64 tokens. It wins on edits and loses elsewhere.
  The `CASCADE_SPEC_GATE` experiment (branch `wip/spec-gate`) switched drafters off by acceptance and did not help;
  next try: cap prompt-lookup draft length by its recent acceptance.
- **Noise:** two configs that behaved the same differed by 15-25% on prose. Sampling at temperature 1, two runs
  per prompt, and other programs on aibox1 (ComfyUI, CodeProject.AI, full swap) all add to it.

### Next (in order)
1. **Better bench:** temperature 0 (same text for every config, so only speed differs and the output check is
   free), 3 runs per prompt, median and spread reported, background load logged.
2. Prompt-lookup draft length cap from recent acceptance.
3. Phase 2: the first two-box track (aibox1 + aibox3).

## 1g. Cascade engine: findings and task list (2026-12-08)

**Fixed goal:** one request at a time, always 262144 context, every card working on that request at once.

Found so far (aibox1, all checked against stock, greedy):
- Stage contexts work: layers 0-13 / 14-27 / 28-39, one context per card, 48/48 tokens identical, logit diff 0.
  Stage times per token 3.55 / 4.97 / 5.71 ms; the chain costs 0.66 ms over stock.
- Early exit does not work for this model: the guess after layer 36 of 40 matches the final token only 23.5% of the
  time (layer 28: 7%). The hyper-connection stream lines up with the head only at the end. Guesses must come from MTP.
- Simulation with measured numbers: a generation cascade fed by plain MTP guesses only ties MTP-2 speculative
  decoding (~109-120 vs 109 t/s). It needs better guesses (tree) to pull ahead.
- The cards are bound by kernel launch overhead, not memory: per token the 3080 Ti needs ~0.7 ms for its weights at
  full bandwidth but takes 3.55 ms; a 3060 needs ~1.75 ms and takes 4.97 ms.

### Task list (one test at a time, each checked token-for-token against stock, nvidia-smi logged alongside)
1. Pipelined prompt reading on the stage engine (all cards on different prompt chunks) - in test
2. MTP top-k hit rate per position (`CASCADE_MTP_RANK=1`) - code ready, sizes the tree
3. Kernel overhead, the largest single target:
   a. Check that CUDA graphs are active. llama.cpp turns them off for CPU splits in the graph (the engram step on
      card 0), batches over 1 token (MTP checks) and some ops. Profile which passes run as graphs.
   b. Fuse small ops: hyper-connection mix/combine math and DeltaNet gate math into fewer kernels.
   c. Move the engram step out of the graph: gather the 16 rows on the host beforehand and upload them as a plain
      input, removing the CPU split (a CPU-GPU sync in card 0's pass that may disable CUDA graphs).
4. Layer split by measured speed (more layers on the 3080 Ti), MTP head on the 3080 Ti
5. Tree verification (top 2-3 MTP candidates per position in one pass)
6. Generation cascade fed by the tree (cards 0-1 run ahead on the likely next tokens)
7. Hide CPU work between steps (per-stage threads)
8. Fetch engram rows early for guessed tokens (follows from 3c)
9. Speed at 100K-250K context, then the sparse-attention indexer if it is the cost there
10. Suffix drafter (Strata) in place of ngram-mod: adaptive draft length from repeated text, keeps the edit-task gain
    (up to 149 t/s) without the losses on prose. Replaces the earlier "cap prompt-lookup length" quick fix.
11. Port ik_llama.cpp MoE kernel ideas: fused up+gate expert matmul, faster quant kernels (port ideas, not the build)
12. Prompt caching across requests: confirm the cache is kept between turns for agents that resend a long prefix

### Results so far (aibox1, all output-identical to stock)
- Pipelined prompt at 262K, layout 15/13/12: 3229 t/s (stock ~1395, 2.3x). Card 1 is the bottleneck (94% busy).
- Engram gathered on the host (`ple_host=1`): card 0 4.13 -> 3.56 ms/token after a 30K prompt; stage engine now at or
  above stock speed for plain decode (74.2 vs 73.9 t/s).
- CUDA graphs are active (942 reuses). The cards still run 2-5x below their memory limit: kernel cost, not launches.
- 16 layers on card 0 at 262K leaves too little memory: decode drops to 76 ms/token. 15 is the limit.

### Hard constraints (user, 2026-12-08)
- End goal: 256K (262144) context is practical. KV cache stays q8_0, model quantization is never changed.
- Prompt prefill stays fast. Decode gains are measured against our own engine first.
- Speed tests run at temperature 1, top-p 0.95, top-k 20 (the farm settings). Greedy (temp 0) only for the
  check that the output does not deviate from stock.

### Ideas, ranked by expected decode gain (2026-12-08)
1. Fuse the small ops. Profile first (`cascade/engine/profile.sh`, `prof_summary.py`). Likely candidates: the 4-way
   hyper-connection mix and combine (small matmuls and norms, twice per layer), the DeltaNet gates, MoE routing (top-k,
   softmax, gather). One kernel per group, as Strata does. Helps every token, with or without MTP.
2. Generation cascade: cards 0 and 1 run ahead on the next step's likely tokens while card 2 checks the current step.
   Built on the MTP generation path of the stage engine.
3. Tree verification where MTP is weakest (the second guess): one branch state per candidate in the DeltaNet layers.
   Size from the MTP rank numbers.
4. Faster MTP drafting: MTP head on the 3080 Ti, or keep its scratch work on the card (~1.8 ms per draft on a 3060).
5. Layout tune for prefill: 15/12/13 to unblock card 1 (expect 3400+ t/s).
6. Suffix drafter for repetitive text (edits, refactors).
7. Long-context check at 100K-250K; indexer work if it is the cost there.
8. Engine as a real server: OpenAI-style endpoint on the stage engine so the farm can use it.
9. Cross-box work: aibox3 only, and only last, once speed gains are proven on aibox1 (user, 2026-12-08).
   The 4080 and aibox2 are out of scope for now.

### Later: across boxes and the full track
13. Two-box track (aibox1 + aibox3): find where the RPC server went in this llama.cpp version, run stages on aibox3,
    trace both boxes with the network hop (0.55 ms per 16 KB measured)
14. Planner: stage boundaries from measured stage times (the P100 shows bandwidth alone gets it wrong)
15. Cancel messages that overtake work behind a wrong guess; rollback by replay of accepted tokens
16. Track log and viewer (`CASCADE_LOG=track`, `track_view.py`): queue depth, busy % per stage, wasted work, cancel
    delay, where jams form (section 2c, 2d)
17. Automatic re-planning of stage boundaries; guess depth chosen per request
18. Bring in the main rig (RTX 4080) and aibox2

## 2. The track (target layout)

```
          engram lookup (host RAM, from token IDs; 8 KB result rides along with the token)
               │
 token ─► [S1 aibox1 3080 Ti] ─PCIe─► [S2 aibox1 3060s, small share] ─1GbE─► [S3 box3 P100 / 2060s]
                                                                              │
          ◄──────────────── token ID (4 B) ◄── [S4 main 4080: last layers + head + MTP] ◄─1GbE─┘
```

- The planner gives the fastest-memory cards (3080 Ti 912 GB/s, P100 732, 4080 717) most of the layers and the
  3060s (360 GB/s) the fewest. Box 2 stays off the track and runs side jobs.
- The KV cache stays with whichever stage owns its attention layers.
- Exact stage boundaries come from measured numbers (phase 0), not from this sketch.

## 2b. Scope for now

aibox1 and aibox3 only. aibox3 (P100 + 2060 Super + 2060) is the test bed: slower, so problems are easier to see.
The main rig and aibox2 come later.

## 2c. Traffic jams (pile-ups)

A jam forms in front of the slowest stage. Cars arrive faster than it clears them, the queue grows, and stages
upstream have to stall. A wrong guess adds a second kind: a cancelled car still holds its slot until the cancel
reaches it. We need to see both as they happen, not work them out afterwards:
- **Per-stage queue depth** over time. A queue that keeps growing is a jam.
- **Per-stage busy/idle time.** The jammed stage shows ~100% busy, and the stages after it go idle.
- **Wasted work:** time spent on cars later cancelled, per stage.
- **Cancel delay:** time from a rejection at the last stage until each stage drops the car.
- **Back-pressure rule:** each stage holds at most N cars. When full, the stage before it waits, rather than
  memory growing without limit. N is set from measured stage times.

## 2d. Logging (built in from the first commit)

Every cascade change writes structured logs, so errors and bugs can be seen and fixed as they happen.
- **Track log** (`CASCADE_LOG=track`): one JSON line per event: `ts_us, box, stage, card, car_id, token_pos,
  guess|real, event (enter/start/done/send/recv/cancel/commit/rollback), dur_us, queue_depth`. Written by a
  background thread, so logging never slows the track.
- **Console summary** every N tokens: tok/s, acceptance rate, each stage's busy %, deepest queue, wasted %.
- **Errors carry context:** box, stage, car, position and the last 20 events for that car. No bare "failed".
- **Checks on by default:** after every commit, all stages must agree on the committed position; a mismatch is
  logged with both sides' state, and the run stops rather than produce wrong text.
- **Viewer:** `cascade/tools/track_view.py` turns a track log into a timeline (one row per stage, cars as bars,
  jams and cancels highlighted).

## 3. Phases

### Phase 0: measure (no code, about a day)
1. Baseline on today's aibox1 setup: decode tok/s, prompt tok/s at 4K/32K/128K, and MTP acceptance at draft
   1/2/3/4.
2. Each card's real memory bandwidth, and the TCP round trip for a 16 KB message between every pair of boxes.
3. Output: `bench/baseline.md`, plus a first planner run that predicts stage times.

**Exit:** known numbers for the baseline speed, guess acceptance, per-card bandwidth and round trip.

### Phase 1: repo and VRAM diet on aibox1 (ideas from Strata)
1. New repo `~/cascade-engine`, branched from llama.cpp, with `upstream` as a remote and a weekly rebase.
2. **Engram to host RAM.** Keep `per_layer_token_embd` in pinned RAM and gather the rows on the CPU. Today `-ot`
   turns off pipeline parallelism (`src/llama-context.cpp:562`), so allow an override that only touches this
   table.
3. int8 KV (q8_0) for the 10 attention layers.
4. **Goal:** the trunk (~20 GiB) plus a 1M-token int8 cache (~10 GiB) on aibox1 alone, at least as fast as the
   baseline.

**Exit:** 1M context on one box, needle test passes, no speed loss.

### Phase 1b: single-box speed-ups (each box faster on its own; the cascade needs them all)
1. **Smarter drafting with stock flags** (`cascade/bench/phase1b_spec.sh`): confidence-based depth
   (`--spec-draft-p-min`, up to 4 drafts) and prompt lookup ahead of MTP (`--spec-type ngram-mod,draft-mtp`).
2. **Per-device trace** (`CASCADE_TRACE=<file>`, summarized by `cascade/tools/trace_summary.py`): time per card per
   step, so the slowest stage and the cost of the CPU engram lookup are measured, not guessed.
3. **Code where flags are not enough:** depth chosen per request from the running acceptance rate; engram rows
   for drafted tokens fetched while the GPU works; fix whatever the trace shows (e.g. MTP after long prompts).

**Exit:** each box faster than its MTP-2 baseline on code, prose and edit, with identical output at temperature 0.

### Phase 2: cascade with real cars (no guessing yet)
1. Pipeline stages across boxes over RPC, placed by the planner. Persistent connections, `TCP_NODELAY`, pinned
   buffers.
2. Several streams in flight at once: stream A on stage 3 while stream B is on stage 1. Today llama.cpp only
   overlaps chunks of a prompt, so decode needs new scheduling code.
3. Check this first: `llama-kv-cache-dsv4.cpp` rejects multiple sequences on one compressed stream ("single
   compressed stream cannot serve multiple sequences"). Several cars may need separate cache streams.

**Exit:** with 2–4 parallel requests, every stage stays busy, and the combined speed is above aibox1 alone.

### Phase 3: guessed cars (the compute reserve)
1. Fill empty track slots with guessed tokens: the MTP draft plus prompt-lookup (n-gram) drafting.
2. **Pit lane:** each stage keeps provisional state for guessed cars.
   - Attention layers: KV rows tagged as provisional, removed if the guess is wrong (`llama_memory_seq_rm`).
   - **DeltaNet layers (30 of 40): use Strata's commit-by-replay.** Leave the state untouched while checking a
     window, keep the window's inputs, then replay only the accepted tokens. That needs no state copies, so each
     stage commits once the last stage reports how many tokens were accepted. Compare with how llama.cpp's MTP
     path does it today, and keep whichever is cheaper.
   - The engram conv history and its two-token context are restored and replayed the same way.
   - The compressed index groups every 4 tokens, so rollback across a group boundary needs care.
   - Later: tree drafts (several branches per check, as in Strata's Tree16), to raise acceptance above 40%.
3. **Race control:** when the last stage rejects a guess, a cancel message overtakes the cars behind it, so
   stages drop work instead of finishing it.
4. Adjust guess depth to the measured acceptance rate (at 40%, depth 1–2 will probably be best).

**Exit:** single-user decode faster than phase 2, and output that matches non-speculative runs exactly.

### Phase 4: smart track
1. Re-plan stage boundaries automatically from measured stage times.
2. Let each car carry its own guess depth, based on how predictable the text is (code repeats; prose doesn't).
3. Optional: split prompt reading across boxes for very long prompts.

## 4. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| DeltaNet state rollback is hard | Phase 3 cost | Strata's commit-by-replay (`gdn_commit_dev`); compare with llama.cpp's MTP path |
| Strata's fastest kernels are Blackwell-only | less to port | port ideas, not kernels; tune llama.cpp's CUDA path for Ampere/Turing/Pascal |
| 40% acceptance limits the gain from guessing | smaller single-user gain | prompt-lookup drafting; adaptive depth; phase 2 gains don't depend on guessing |
| DSV4 cache is single-sequence | Phase 2 cost | separate cache stream per car |
| llama.cpp moves fast | rebase work | keep the fork's changes in a few files; rebase weekly |
| CUDA version for Pascal (P100) | box 3 build | stay on CUDA 12.x on every box |

## 5. Honest targets (to be checked against phase 0)

- Phase 1: same speed, much longer context (1M on aibox1).
- Phase 2: total speed with several users well above one box; single-user speed about the same.
- Phase 3: about 1.3–2× single-user decode over the baseline, depending on acceptance and on how slow the slowest
  stage is.
