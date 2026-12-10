# Cascade Engine: detailed results

Every number behind the charts in the [README](../README.md), with the conditions it was measured under.
Speed tests: temperature 1, top-p 0.95, top-k 20, 128 generated tokens, MTP with 2 drafts on models that have
an MTP head. Hardware: see [The rig](../README.md#the-rig).


## One box, 256K window

| ~249K-token prompt | stock llama.cpp | **Cascade, KV q8_0** | **Cascade, KV q4_0** | **Cascade, KV q8_0 + GPU top-k** |
|:---|---:|---:|---:|---:|
| Prompt reading | 865 t/s <sup>1</sup> | 2,238 t/s | **2,388 t/s** | 2,246 t/s |
| Decode | 49.2 t/s | 84.2 to 84.4 t/s | 84.5 t/s | **91.8 t/s** |
| Next turn on the same chat | 52.3 t/s | 88.9 t/s | 83.1 t/s | **88.9 t/s** |
| Time to start that next reply | | **0.3 s** | **0.3 s** | |
| Peak VRAM per card | | 10.6 / 9.7 / 11.2 GB | 11.2 / 9.0 / 9.5 GB | |

<sup>1</sup> Half of stock's prompt was already cached from the previous request; Cascade read all 249K from scratch.

**GPU top-k** (now the default) has the last card pick the 64 best candidates per token itself, so only those cross
PCIe instead of the full 248K-entry logit row. Same replies, token for token; decode at 249K goes from about 84 to
**91.8 t/s** (1.9x stock).

Live through the farm's API gateway (key auth, llama-swap, the farm's generated start script) the same prompt runs at
**83.1 t/s decode and 2,195 t/s prompt reading**, and **84.8 t/s** on the next turn.

**Stages hand off on the GPU** (current build): each local stage writes its output rows straight into a buffer on the
next stage's card, and device events keep the order, so the host waits once per step instead of once per stage. The
draft head also picks its candidates on the GPU now. With a ~253K-token prompt and the tuner's layout: **92.1 t/s
decode, 2,379 t/s prompt reading**, 22.8 ms per step against 23.3 ms before (about 2%). At this context the cards'
own work dominates each step, so removing host gaps buys little; it matters more where steps are short.

> [!NOTE]
> **About the baseline.** "Stock" is the farm's own llama.cpp build, which already includes the upstream
> long-context pull request #33682. Cascade is measured against the fastest thing that was running before it, not
> plain upstream.

## Two boxes, 32K window

Same model, same two machines over the LAN. Stock splits the model with `ggml-rpc`; Cascade runs layers 18-27 as a
remote stage on the second box.

| | stock llama.cpp RPC | **Cascade stages** | gain |
|:---|---:|---:|:---:|
| 30K prompt: prompt reading | 41 t/s (12 min 12 s) | **754 t/s (40 s)** | **18x** |
| 30K prompt: decode | 11.7 t/s | **60.5 t/s** | **5.2x** |
| Short prompt: prompt reading | 10 t/s | **135 t/s** | **13x** |
| Short prompt, prose | 19.8 t/s | **61.4 t/s** | **3.1x** |
| Next turn on the 30K chat | 48.5 t/s | **63.0 t/s** | 1.3x |
| Short prompt, code | 69.9 t/s | **72.4 t/s** | 1.04x |

### Two boxes, 256K window (current build)

Since the table above, the second box's layout was fixed (each card now holds the KV cache of the layers it runs,
instead of a split that sent every layer's attention across cards) and the P100 kernels below were added. Same two
machines, layers 18-32 on the second box, 256K window:

| | before (old layout) | **now** |
|:---|---:|---:|
| 30K prompt: prompt reading | 634 t/s | **1,001 t/s** |
| 30K prompt: decode | 30.5 t/s | **68.2 t/s** (2.2x) |
| Short prompt, code | 52 to 54 t/s | **76.8 t/s** |
| Short prompt, prose | 52 t/s | **66.7 t/s** |
| ~249K prompt: prompt reading | not run <sup>2</sup> | **537 t/s** (7.7 min) |
| ~249K prompt: decode | not run <sup>2</sup> | **51.1 t/s** |
| Next turn on the 249K chat | not run <sup>2</sup> | **52.4 t/s** |
| 512K window, ~498K prompt: decode | | **41.7 t/s** |
| 512K window, ~498K prompt: prompt reading | | **347 t/s** (24 min) |
| Next turn on the 498K chat | | **42.7 t/s** |
| Second box's compute per step at 30K | 51.2 ms | **13.7 ms** |

<sup>2</sup> At 51 ms a step on the second box already at 30K, the old layout would have taken hours at 249K.
Stock RPC was not run at 256K.

**Why the gap is so large:** stock RPC splits the model op by op and pays a network round trip for many of those
ops. Cascade gives each machine whole layers and its own KV cache, so the only traffic is one 32 KB hidden state per
token per boundary: **2.1 ms per step, flat at any context length.**

<details>
<summary><b>Where a two-box step goes, and the P100 problem</b></summary>

<br>

One generated token, 15 layers on the second box, short context:

| Part of the step | Hardware | Layers | Time |
|:---|:---|:---:|---:|
| Stage 0 | aibox1: 3080 Ti + 3060 | 0-17 | 7.0 ms |
| Network, there and back | LAN (TCP) | | 2.1 ms |
| **Stage 1** | **aibox3: 2060 SUPER + P100 + 2060** | **18-32** | **19.8 ms** |
| Stage 2, output head, MTP | aibox1: 3060 | 33-39 | 6.7 ms |
| Draft and sampling | aibox1 | | 3.8 ms |

Per layer, aibox3 took **about 1.3 ms against 0.4 ms on aibox1: 3.4x slower.** Most of that turned out to be the
layout: the weights of each layer sat on one card and its KV cache on another, so the graph split at every layer.
With each card holding its own layers' cache (`--cascade-gpu-layers`) the second box's 15 layers take **12.9 ms
instead of 19.8 ms** at short context and 13.7 instead of 51 ms at 30K.

Two boxes are still **for capacity, not speed**: every layer moved to slower cards adds its time to each step, so
aibox1 alone (92.1 t/s at 253K) beats any two-box layout (51.1 t/s). Two boxes are how the model reaches 512K.

</details>

## Any model: the probe and the tuner

Cascade no longer needs a hand-made layout. `--cascade-probe` measures the model on each machine (every layer
boundary, each card's time per layer, the output head), and `cascade/tools/cascade-plan.py` turns those reports into
a layout and ready-to-run launch scripts. It works from the model's own layers, so it is not tied to Qwen4: it has
been run on Qwen4-35B-A3B, Qwen3.5-4B, LFM3-2B and Gemma 2 2B. Same 30K-token prompt, 128 tokens out:

| Qwen4-35B-A3B, 30K prompt | Decode | Prompt reading |
|:---|---:|---:|
| aibox1, hand-made layout | 94.5 t/s | 2,655 t/s |
| **aibox1, tuner's layout** | **98.1 t/s** | 2,551 t/s |
| Two boxes, hand-made layout (layers 18-32 on aibox3) | 68.3 t/s | 997 t/s |
| **Two boxes, tuner's layout** (layers 31-35 on aibox3) | **78.9 t/s** | **1,895 t/s** |

Given both machines, the tuner picks aibox1 alone for Qwen4 (two boxes are for capacity, see above); the two-box
rows use `--use-all`, which makes it give every machine layers.

| LFM3-2B, 30K prompt | stock llama.cpp | **Cascade, tuner's layout** | gain |
|:---|---:|---:|:---:|
| aibox1: decode | 179.1 t/s | **332.0 t/s** | **1.85x** |
| aibox1: prompt reading | 8,059 t/s | **14,922 t/s** | **1.85x** |
| Winbox (Windows 11): decode | 143.2 t/s <sup>4</sup> | **259.0 t/s** | **1.81x** |
| Winbox (Windows 11): prompt reading | 10,633 t/s <sup>4</sup> | **13,337 t/s** | 1.25x |

<sup>4</sup> On Winbox the baseline is the plain `llama-server` from the same build, not a separate upstream build.

For a small model the tuner puts every layer on the fastest card: stock spreads it over all cards and pays a handoff
at each boundary. Stock runs the same flags in every row.

One box, two and three, same model and prompt; every multi-box Cascade row is the tuner's layout (`--use-all`).
Two boxes: layers 0 and 22-23 on aibox1, 1-21 on aibox3's 2060 SUPER. Three boxes: layers 0-18 and 23 on aibox1,
19-20 on aibox3's P100, 21-22 on Winbox's 3050 and 4080.

| LFM3-2B, 30K prompt | Decode | Prompt reading |
|:---|---:|---:|
| **Cascade, aibox1 alone** | **332.0 t/s** | **14,922 t/s** |
| stock llama.cpp, aibox1 alone | 179.1 t/s | 8,059 t/s |
| **Cascade, two boxes** (aibox1 + aibox3) | **133.2 t/s** | **5,624 t/s** |
| stock llama.cpp RPC, two boxes | 85.4 t/s | 751 t/s |
| **Cascade, three boxes** (+ Winbox, Windows) | **91.4 t/s** | **4,547 t/s** |
| stock llama.cpp RPC, three boxes | 68.9 t/s | 526 t/s |

Stock RPC on Winbox runs `ggml-rpc-server` built from this repository with `-DGGML_RPC=ON`: it is the same upstream
commit as the stock build on the Linux boxes, so the RPC protocol (v11) matches.

A three-box step takes 11.0 ms: 2.4 ms on aibox1, 1.3 ms on aibox3 (0.5 ms of it network), 6.2 ms on Winbox
(0.6 ms network) and 1.0 ms back on aibox1 for the last layer. Winbox's two layers are the slow part: the tuner split
them over both of its cards, and Windows adds launch overhead per kernel. For a 2B model every extra machine costs more
than it gives; the tuner says so, and picks aibox1 alone unless told to use every machine.

## Five models, one box and two

Every model at the context sizes it supports, stock against Cascade, with the tuner's layout for every Cascade row.
One box is aibox1 alone; two boxes are aibox1 and aibox3 over the LAN, stock running `ggml-rpc`. Each request was
capped at 10 minutes after loading; a run past that is "too long". Decode / prompt reading in tokens/s, 128 tokens
out, speed-test sampling.

**One box (aibox1)**

| Model | Prompt | stock llama.cpp | **Cascade** | Decode gain |
|:---|:---|---:|---:|:---:|
| Gemma 2 2B | 2K | 35.0 / 2,687 | **54.5 / 7,107** | 1.6x |
| LFM3 2B | 2K | 226.8 / 6,513 | **414.3 / 14,859** | 1.8x |
| LFM3 2B | 32K | 171.3 / 7,672 | **318.8 / 14,112** | 1.9x |
| LFM3 2B | 128K | 102.6 / 3,261 | **193.5 / 9,052** | 1.9x |
| Qwen3.5 4B | 2K | 97.4 / 2,863 | **192.0 / 6,105** | 2.0x |
| Qwen3.5 4B | 32K | 75.9 / 5,838 | **150.2 / 6,564** | 2.0x |
| Qwen3.5 4B | 128K | 45.4 / 3,282 | **92.4 / 4,212** | 2.0x |
| Qwen3.8 27B (dense) | 2K | 40.9 / 457 | **48.4 / 573** | 1.2x |
| Qwen3.8 27B (dense) | 32K | 37.5 / 622 | 34.9 / **1,096** | 0.93x |
| Qwen3.8 27B (dense) | 128K | 22.4 / 451 | 22.4 / **800** | 1.0x |
| Qwen4 35B-A3B | 2K | 86.8 / 780 | **94.6 / 1,646** | 1.1x |
| Qwen4 35B-A3B | 32K | 74.7 / 1,358 | **96.5 / 2,800** | 1.3x |
| Qwen4 35B-A3B | 128K | 70.1 / 1,228 | **83.9 / 2,730** | 1.2x |

**Two boxes (aibox1 + aibox3)**

| Model | Prompt | stock RPC | **Cascade** | Decode gain | Prompt gain |
|:---|:---|---:|---:|:---:|:---:|
| Gemma 2 2B | 2K | 29.9 / 493 | **49.5 / 2,684** | 1.7x | 5.4x |
| LFM3 2B | 2K | 116.2 / 1,318 | **302.9 / 4,727** | 2.6x | 3.6x |
| LFM3 2B | 32K | 79.0 / 661 | **242.3 / 9,514** | 3.1x | 14x |
| LFM3 2B | 128K | 42.1 / 245 | **152.1 / 8,095** | 3.6x | 33x |
| Qwen3.5 4B | 2K | 66.5 / 699 | **161.5 / 3,331** | 2.4x | 4.8x |
| Qwen3.5 4B | 32K | 47.4 / 599 | **132.8 / 6,379** | 2.8x | 11x |
| Qwen3.5 4B | 128K | 25.4 / 227 | **85.4 / 4,270** | 3.4x | 19x |
| Qwen3.8 27B (dense) | 2K | 25.5 / 179 | **38.3 / 453** | 1.5x | 2.5x |
| Qwen3.8 27B (dense) | 32K | 21.7 / 223 | **29.5 / 944** | 1.4x | 4.2x |
| Qwen3.8 27B (dense) | 128K | 13.6 / 123 | **20.8 / 674** | 1.5x | 5.5x |
| Qwen3.8 27B (dense) | 256K | too long | **12.2 / 441** | | |
| Qwen4 35B-A3B | 2K | 42.3 / 133 | **82.3 / 698** | 1.9x | 5.2x |
| Qwen4 35B-A3B | 32K | 37.7 / 381 | **78.7 / 1,899** | 2.1x | 5.0x |
| Qwen4 35B-A3B | 128K | 26.2 / 276 | **75.2 / 1,843** | 2.9x | 6.7x |
| Qwen4 35B-A3B | 256K | too long | **70.8 / 1,262** | | |
| Qwen4 35B-A3B | 512K | not run | **57.9 / 845** | | |

The three-box set was stopped after the two-box one; the three-box LFM3 rows above (in *Any model*) are from earlier.

**What the matrix shows:**

- **Small models, one box: about 2x.** The tuner keeps a 2-4B model on the fastest card, while stock spreads it over
  all three and pays a handoff at each boundary.
- **Two boxes: 1.4x to 3.6x decode, up to 33x prompt reading,** and the gap grows with context. Stock RPC pays network
  round trips per op; Cascade sends one hidden-state row per boundary.
- **Qwen4 gains less on one box (1.1x to 1.3x)** because stock already runs it well; its long-context path comes from
  the same upstream work Cascade builds on.
- **The dense 27B is the weak spot.** At 32K it decodes 7% slower than stock: its draft head accepts fewer tokens
  with the reduced draft vocabulary. The draft vocabulary is now measured per model (see *Settings*), and the 27B gap
  is the next thing to fix.
- **Long context only Cascade reaches on two boxes:** Qwen4 at 512K decodes at 57.9 t/s; stock at 256K did not finish
  a request in 10 minutes.

## Tensor parallel, and why the cards do not talk directly

Stock llama.cpp's `-sm tensor` splits each layer across all cards, so every card works on every token, but the cards
must sum partial results twice per layer. On the rig that sum goes through host memory: on both Linux boxes
`cudaDeviceCanAccessPeer` reports no direct path between cards (closed NVIDIA driver, GeForce cards, Proxmox VMs with
a 256 MiB BAR1), and on aibox1 the two 3060s sit on Gen3 x1 and x2 links. Measured under load:

| Box | Card | VRAM bandwidth | PCIe link | Host to card |
|:---|:---|---:|:---|---:|
| aibox1 | RTX 3080 Ti | 813 GB/s | Gen4 x16 | 25 GB/s |
| aibox1 | RTX 3060 | 321 GB/s | Gen3 x1 | 0.7 GB/s |
| aibox1 | RTX 3060 | 326 GB/s | Gen3 x2 | 1.5 GB/s |
| aibox3 | RTX 2060 SUPER | 386 GB/s | Gen3 x16 | 13.4 GB/s |
| aibox3 | Tesla P100 | 512 GB/s | Gen3 x2 | 1.5 GB/s |
| aibox3 | RTX 2060 | 273 GB/s | Gen3 x1 | 0.7 GB/s |
| Winbox | RTX 4080 | 604 GB/s <sup>5</sup> | Gen4 x16 | 25.6 GB/s |
| Winbox | RTX 3050 | 153 GB/s | narrow | 2.9 GB/s |

<sup>5</sup> Measured while the desktop was in use.

A layer split moves one small row per stage boundary, so narrow links barely matter to it; tensor parallel moves data
at every layer, so on links like these it loses. Measured on aibox1, Qwen4, MTP 2 drafts, KV q8_0:

| Qwen4, aibox1, decode / prompt reading (t/s) | 2K prompt | 32K prompt |
|:---|---:|---:|
| stock llama.cpp, tensor parallel (`-sm tensor`) | 55.8 / 380 | 51.8 / 713 |
| stock llama.cpp, layer split | 86.8 / 780 | 74.7 / 1,358 |
| **Cascade** | **94.6 / 1,646** | **96.5 / 2,800** |

Tensor parallel decodes 31-36% slower than stock's own layer split here, and Cascade is 1.7-1.9x faster than it.
Without direct card-to-card copies and with x1/x2 links, the sums at every layer cost more than the parallel work
saves. Memory clocks sit one step below maximum under CUDA load (P2 state); locking them would add
about 2% and needs root.

## Older cards: the Tesla P100

The second box has a Tesla P100 (Pascal, sm_60, 2016). It has no int8 dot-product instruction, which llama.cpp's
quantized matrix-vector kernels rely on, but it does have full-rate FP16. Cascade includes **qr0n's GP100 FP16
matrix-vector kernels** ([qr0n/p100-llama-cpp](https://github.com/qr0n/p100-llama-cpp), MIT), which run only on a
P100: every other card's code is unchanged (checked: token-identical replies on the RTX 30 box before and after).

| P100 alone, 4096 x 14336 matrix, 3 tokens per step | llama.cpp kernel | **GP100 kernel** | |
|:---|---:|---:|:---:|
| Q8_0 | 239 us | **157 us** | 1.5x |
| Q4_K | 230 us | **105 us** | 2.2x |
| Q6_K | 254 us | **176 us** | 1.4x |
| IQ4_XS | 183 us | **168 us** | 1.1x |
| Correctness against the CPU (Q8_0, Q4_K, IQ4_XS, Q6_K) | | **121 / 121 pass** | |

In the full model the gain is smaller: **the P100's share of each step went from 15.4 to 15.0 ms (2.7%)**, because
this model's dense matrices are small (hidden size 2048) and its MoE experts, a quarter of the P100's time, are not
covered yet. CUDA graphs on Pascal (`--cuda-graphs-pascal on`) are safe here (identical replies) and add about 1%.
The fix that mattered on that box was the layout above.

<details>
<summary><b>P100 measurements, second box alone (2060 SUPER + P100 + 2060), 256K window, KV f16</b></summary>

<br>

| | P100 kernels off | **P100 kernels on** |
|:---|---:|---:|
| P100 share of a step, short context | 15.41 ms | **15.06 ms** |
| P100 share of a step, at 249K | 31.75 ms | **31.22 ms** |
| 30K prompt: prompt reading | 859 t/s | 858 t/s |
| ~249K prompt: prompt reading | 302 t/s | 301 t/s |
| ~249K prompt: decode | 41.9 t/s | 41.4 t/s <sup>3</sup> |

<sup>3</sup> Decode tokens per second also depend on how many drafted tokens are accepted, which differs between runs
with different kernels; the per-step times above are the direct comparison.

Next for older cards: the MoE expert kernels, and prompt reading on the P100 (302 t/s at 249K).

</details>

<details>
<summary><b>q8_0 or q4_0?</b></summary>

<br>

| | q8_0 | q4_0 |
|:---|---:|---:|
| Decode at ~249K | 84.2 to 84.4 t/s | 84.5 t/s |
| Prompt reading at ~249K | 2,238 t/s | 2,388 t/s |
| KV cache at 256K | about 3.75 GB | about 2.0 GB |
| Use it for | the default: reference quality, fits at 256K with over 1 GB free per card | 512K and two-box, where memory decides what fits |

q4_0's extra prompt speed comes from the memory it frees: with a q4_0 cache Cascade puts two more layers on the
fastest card automatically.

</details>

<details>
<summary><b>A free 17% for Llama RPC Farm users</b></summary>

<br>

The farm used to start every model with `GGML_SCHED_DEBUG=3` and `GGML_RPC_DEBUG=3` for its flow visualizer. That
logging cost **84.2 -> 69.5 t/s** at a 249K context and wrote about 350 MB of log every ten minutes. The farm now has
an admin **Performance mode** switch that turns it off everywhere and hides the visualizer and logs tabs.

</details>
