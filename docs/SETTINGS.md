# Cascade Engine: settings


Every cascade setting is a command-line flag, so it goes straight into a farm or llama-swap model config next to
the usual `llama-server` flags. `llama-cascade-server --help` lists them. Each flag sets an environment variable of
the same meaning (`--cascade-gpu-topk` -> `CASCADE_GPU_TOPK`); the variables still work, and a flag wins over one.
On/off flags take `on` or `off`.

| Flag | Default | What it does |
|:---|:---|:---|
| **Layout** | | |
| `--cascade-gpu-layers DEV=A-B,...` | | layers per card (`CUDA0`, `ROCm1`, `Vulkan0`, ... as `--list-devices` shows them), any card order; writes the matching `--device`, `-ot` and `--tensor-split`. A first item `CPU=A-B` runs those layers on the CPU, in RAM (writes `-ngl` too) |
| `--cascade-ts A,B,C` | | tensor split when `-ts` is not given (the tuner's `--cascade-gpu-layers` is the measured way) |
| `--cascade-split B1,B2,...` | | stage boundaries in layers: stage *i* runs layers B(*i*-1) up to B(*i*), the last stage to the end; stage 0 (from layer 0) and the last stage run here |
| `--cascade-remote I=HOST:PORT,...` | | stages another machine runs, by stage number, at its stage server's address; stages not listed run in this process |
| `--cascade-remote-wait SEC` | 900 | how long to wait for a remote stage at start |
| `--cascade-skip-tensors REGEX` | | weights this process never reads (the layers the remote stages run); with an `=CPU` `-ot` rule for the same layers they take no memory. Example and the whole plan: [README, reading the plan's flags](../README.md#2b-let-the-tuner-pick-the-layout) |
| `--cascade-net-f16 on\|off` | on | send stream rows as f16: half the bytes, not bit-exact (greedy output measured identical on the 24B) |
| `--cascade-net-window N` | 2 | network requests in flight per stage |
| `--cascade-pipe-lead N` | 4 | prompt chunks a stage may run ahead of the next |
| `--cascade-pp on\|off` | | allow pipeline parallelism with tensor overrides |
| `--cascade-ple-host on\|off` | on | keep the per-layer token table in host memory |
| `--cascade-input-net on\|off` | on | host memory for graph inputs a stage leaves unused, so filling them cannot crash (the probe always on) |
| **Stage server** (`--cascade-stage`) | | |
| `--cascade-stage-layers BEGIN,END` | | layers this machine runs |
| `--cascade-stage-listen HOST:PORT` | 0.0.0.0:47500 | where it listens |
| `--cascade-stage-rs N` | 2 | recurrent state slots |
| `--cascade-stage-max-states N` | 64 | saved states kept |
| `--cascade-stage-firewall on\|off` | on | Windows: add a firewall rule for this program and port (asks for admin rights if needed) |
| `--cascade-stage-spin-us US` | 20000 | while decode steps keep coming, the stage server hands each step between its threads without sleeping, for up to this long; 0 turns it off |
| **Speculative decoding** | | |
| `--cascade-mtp N` | from `--spec-draft-n-max` | MTP draft tokens per step, 0 off |
| `--cascade-load-mtp on\|off` | on | load the MTP head even when drafting is off |
| `--cascade-mtp-ubatch N` | 64 | ubatch of the draft context |
| `--cascade-draft-vocab N` | 65536 for Qwen4, full otherwise | vocabulary rows the draft head scores; the tuner measures the best value per model |
| `--cascade-spec-min-p P` | 0 | stop a draft below this probability |
| `--cascade-spec-sample on\|off` | on | sampled (not greedy) verification |
| `--cascade-lookup N` | 48 | prompt lookup drafts per step for requests without MTP drafts (llama.cpp's ngram-simple: `--spec-ngram-simple-size-n` sets the match length, default 12); 0 turns it off |
| `--cascade-lookup-short N` | 4 | without a full-length lookup match, a second try with this shorter match (after an edit the full one needs 12 unchanged tokens); 0 turns it off |
| `--cascade-spec-stream auto\|on\|off` | auto | pipelined drafts go to a lone remote stage without waiting for each reply; auto does it when the stage's measured round trip is at least `CASCADE_SPEC_STREAM_MS` (0.25 ms): 6% slower on one machine (0.06 ms), 4% faster over 1 GbE (0.5 ms); chains always stream |
| `-md FILE` (`--model-draft`) | | a separate draft model of the same vocabulary, on this machine; it drafts for requests without MTP drafts, in place of prompt lookup (`--spec-draft-n-max` drafts a step, `-ngld` its layers on the GPU, `-ctkd`/`-ctvd` its cache). Not loaded for a model with an MTP head, with `--parallel` above 1, or for a recurrent model with remote stages. Drafters that read the model's own context (DFlash, Eagle3, Gemma 4 assistant) are refused: that context is split over the stages |
| env `CASCADE_DRAFT_CTX` | 32768 | context of the draft model (at most the server's); past it the draft model stops drafting |
| env `CASCADE_DRAFT_GPU` | the card of the last layer | the card the draft model loads on, in the numbering of `--list-devices` |
| `--cascade-mtp-cache same\|f16` | same | cache type of the MTP draft layer. f16 takes less memory at long context than a quantized cache plus the f16 copy its batches need, but its drafts read twice the bytes; the planner picks f16 only when a layout needs the memory |
| env `GGML_CUDA_FA_GEMM_DEVICES` | from the probe | the CUDA cards (in the probe's numbering) that use GEMM attention, or `none`; overrides `GGML_CUDA_FA_GEMM`. The probe times every full-attention prompt chunk on a pre-Volta card both ways (`ms_pp`, `ms_pp_gemm`) and the planner writes this list into each machine's script. P100, Qwen3.5-4B, one layer's 1024-token chunk: 85 -> 75 ms at 8K, 199 -> 146 ms at 32K |
| env `GGML_CUDA_FA_GEMM` | 1 | cuBLAS-GEMM attention for long prompt batches (128+ tokens over a 4096+ cache, dense attention) on pre-Volta cards. 1: the P100 (sm_60) only; 2: every pre-Volta card (consumer Pascal runs f16 at 1/64 rate: for measuring); 0: off. P100, Qwen3.5-4B, q8_0 cache: prompt reading at 64K 382 -> 562 t/s (+47%), 16K +2%, empty cache and decode unchanged |
| `--cascade-stage-keep on\|off` | off | a stage server keeps serving after its engine disconnects, for the next engine. Off: the stage exits with its engine, and the engine exits when any stage fails (also between requests), so a failure on any machine ends the whole run, as with llama.cpp RPC |
| `--cascade-chain auto\|on\|off` | auto | remote stages next to each other pass each step along and the last one replies (one network trip per box, not two); auto keeps it only when it measures faster |
| `--cascade-spec-pipe on\|off` | on | with lookup drafts and two or more stages, the early stages start the next draft batch while the last stage checks this one |
| `--cascade-spec-pipe-depth N` | stages | draft batches in flight with `--cascade-spec-pipe` |
| `--cascade-spec-cost on\|off` | off | size drafts by measured step cost |
| `--cascade-mtp-rank on\|off` | off | log the rank of each drafted token |
| **Media** | | |
| `--mmproj FILE` | | image (and audio) input: the encoder runs on this machine, stage 0 takes its embeddings, later stages (also remote ones) take the stream rows at the media's positions. `--parallel 1` only; encoders that need non-causal attention are refused. `/props` reports the modalities |
| env `CASCADE_MMPROJ_GPU` | the card of the last layer | the card the encoder runs on when `--mmproj-device` is not given |
| **Sampling and cache** | | |
| `--cascade-gpu-topk N` | 64 | candidates picked on the GPU; 0 copies all logits |
| `--cascade-ckpt-every N` | 16384 | prompt tokens between state checkpoints |
| `--cascade-ckpt-max N` | 16 | checkpoints kept |
| `--cascade-kpool-gpu`, `--cascade-kpool-view` | on | index pool on the GPU |
| `--cascade-warmup on\|off` | on | warm-up pass at start |
| `--cascade-early on\|off` | off | early-exit guess from each stage |
| `CASCADE_HC_DEV=0` (variable only) | on | hand decode rows between local stages through the host instead of on the GPU; the step log then shows each stage's own compute time |
| **Probe** (`--cascade-probe`) | | |
| `--cascade-probe-out FILE` | stdout | where the report goes (a crash list goes to `FILE.skip`) |
| `--cascade-probe-text FILE` | built-in sample | text the draft head is measured on (use your own workload for the best choice) |
| (what it loads) | | the probe sizes the cards with a run that reads no weights, then loads as many of the last layers as fit them, one layer of each MoE kind with its experts in RAM, and below those the fewest layers that hold every layer kind, in RAM, for the CPU's timings. Layers below those are left unread, so a model bigger than one machine is probed without reading all of it; its split checks then run on the loaded layers. The report records the free RAM, each layer's expert bytes and the tables outside the layers, so the planner can pool every machine's cards and RAM |
| **Older cards** | | |
| `--p100-kernels on\|off` | on | FP16 matvec kernels on the Tesla P100 (only that card) |
| `--p100-norm-fusion on\|off` | on | P100 norm + matvec fusion |
| `--p100-act-cache on\|off` | on | P100 activation reuse between matvecs |
| `--cuda-graphs-pascal on\|off` | off | CUDA graphs on Pascal cards (P100, GTX 10) |
| **Other CUDA** | | |
| `--cuda-p2p on\|off` | | direct copies between cards |
| `--cuda-li-dec on\|off` | on | indexer decode kernel |
| `--cuda-compact-chunked on\|off` | on | chunked attention over the selected keys |
| `--cuda-cascade-fusion on\|off` | off | extra op fusion (sigmoid-mul-add, scale-silu) |
| `--cuda-get-rows-full-block on\|off` | off | 256-thread `get_rows` blocks |
| env `GGML_CUDA_DISABLE_TOP_K_WARP=1` | | turn off the one-warp top-k for rows up to 512 with k up to 32 |
| env `GGML_CUDA_DISABLE_TOP_K_IOTA=1` | | turn off the plain index fill when top-k keeps the whole row |
| env `GGML_CUDA_DISABLE_FUSE_SCALE_SILU=1` | | turn off the scale + SiLU fusion |
| env `GGML_CUDA_DISABLE_FUSE_MOE_FFN_TAIL=1` | | turn off the fused MoE tail (weighted expert sum + gated shared expert + residual) |
| env `LLAMA_QWEN4EXP_HC_SHARED_SCALE=1` | | Qwen4: the hyper-connection inject scale as one shared multiply (the old graph) instead of folding it into the view |
| env `LLAMA_QWEN4EXP_SHEXP_GATE_EARLY=1` | | Qwen4: the old node order for the shared expert and its gate |
| **Profiling and the harness** | | |
| `--cascade-prof A:B` | | CUDA profiler from step A to step B |
| `--cascade-host-prof on\|off` | off | host-side timing log |
| `CASCADE_TRACE=FILE` (variable only) | | per-split timings as JSON lines; serializes the cards, so slower |
| `--cascade-nseq N`, `--cascade-serve MODE` | | `llama-cascade-run` only |

The P100 flags only change what runs on a P100; every other card runs exactly what it ran before. The `--cuda-*`
and `--p100-*` flags do nothing on other backends.

**Modes.** The first argument picks what `llama-cascade-server` runs; the rest are the usual flags:

| Mode | What it runs |
|:---|:---|
| (none) | the OpenAI-compatible server |
| `--cascade-stage` | a stage server for another machine's engine (same as `llama-cascade-stage`) |
| `--cascade-probe` | the probe: measures this machine and writes a report for the tuner |
| `--cascade-run` | the test harness (same as `llama-cascade-run`) |

**Tuner** (`cascade-plan.py MAIN.json [REPORT=HOST:PORT ...]`):

| Option | Default | What it does |
|:---|:---|:---|
| `--at N` | the probe's `--ctx-size` | cache fill to plan for |
| `--draft N` | 2 (0 when the model has no MTP head) | draft tokens per step |
| `--reserve-gb G` | 0.5 | memory left free on every card |
| `--net-ms MS` | 2.1 | network cost per remote stage per step: round trip plus rows sent (see [2b](../README.md#2b-let-the-tuner-pick-the-layout)) |
| `--measure-net` | | measure each remote `HOST:PORT` with TCP connects and use that, plus the rows' transfer time, instead of `--net-ms` |
| `--net-gbps G` | this machine's network card (Linux) | with `--measure-net`: link speed for the rows' transfer time |
| `--max-orders N` | 2000 | card orders tried one by one; above this a local search runs instead |
| `--ctx-size N` | the probe's | context the server will run with; the cache is scaled to it |
| `--cards M=DEV[+DEV],...` | every card | only these cards (`M`: 0 for the main machine, 1.. for the others in order) |
| `--accept P` | 0.75 | draft acceptance assumed when choosing the draft vocabulary, only for probe reports that did not measure it |
| `--use-all` | | only layouts that give layers to every listed machine |
| `--ram off\|HOST:PORT=GB,...` | each machine's free RAM as probed, less 2 GiB | RAM the plan may fill. Cards come first; when they run short, a MoE layer keeps its experts in RAM (the rest of it stays on its card), or whole layers run on the CPU, whichever the probe timed as faster. Only when nothing fits does a machine map the model and read the rest from storage as it runs. `off`: no layer weights in RAM |
| `--scripts DIR` | | write `main.sh` (or `.cmd`) and one stage script per machine |
| `--bin PATH` | the probed binary | engine binary the scripts run |
| `--draft-model FILE` | | budget a draft model (`-md`) on the main machine's last card: its weights, an f16 cache at `--draft-ctx` and 256 MiB |
| `--draft-ctx N` | 32768 | the draft model's context, as `CASCADE_DRAFT_CTX` |
| `--mmproj FILE` | | budget a media encoder on the main machine's last card: its file size and 1 GiB |
| `--json` | | also print the plan as JSON |
