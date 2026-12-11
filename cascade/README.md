<img src="../media/cascade.png" alt="Cascade Engine logo" width="120" align="right">

# cascade/

The Cascade Engine's own code, kept apart from upstream llama.cpp so rebases stay easy. The project overview, the
measured numbers and the quick start are in the [main README](../README.md).

- `engine/`: the engine (`cascade-core.h`), the server (`cascade-serve.cpp`), the stage server (`cascade-stage.cpp`,
  `cascade-net.h`, Linux and Windows sockets), the probe (`cascade-probe.cpp`), the flags (`cascade-args.h`), the
  harness (`cascade-run.cpp`) and launch scripts (`serve-farm.sh` starts the server with the
  farm's flags for Mix-33G).
- `bench/`: server benchmarks (`bench-server.py`), long reasoning checks, one- and two-box launchers
  (`rpc-cascade.sh` for Cascade, `rpc-stock.sh` for stock RPC). Logs go to `$CASCADE_LOG_DIR` (default
  `~/cascade-logs`).
- `probe/`: per-card bandwidth (`bw_probe.cu`, `nvcc -O3 -arch=native bw_probe.cu -o bw_probe`) and network
  round trip (`net_probe.py serve PORT` on one box, `net_probe.py HOST PORT` on the other).
- `tools/`: the tuner (`cascade-plan.py`: probe reports in, layout and launch scripts out), result comparison, GPU
  monitoring, profiling summaries, box sync.
- `PLAN.md`, `REPORT.md`: the plan, measurements and phases.

Environment settings read by the server: `CASCADE_SPLIT` (stage bounds), `CASCADE_TS` (tensor split when `-ts` is not
given), `CASCADE_REMOTE` (`stage=host:port` for a remote stage), `CASCADE_REMOTE_WAIT`, `CASCADE_SKIP_TENSORS`,
`CASCADE_PIPE_LEAD`, `CASCADE_NET_WINDOW`, `CASCADE_GPU_TOPK` (default 64: the last card sends only the top
64 candidates per token to the CPU, not the full logits; 0 turns it off), `CASCADE_INPUT_NET`, `CASCADE_TRACE`
(per-split timing log). The stage server reads `CASCADE_STAGE_LAYERS`, `CASCADE_STAGE_LISTEN`, `CASCADE_STAGE_SPIN_US`
(default 20000: while decode steps keep coming, its threads hand each step on without sleeping in between; 0 turns
it off) and, on Windows, `CASCADE_STAGE_FIREWALL`. The full list is in the [main README](../docs/SETTINGS.md).

Every setting is also a command-line flag (`--help` lists them, with the variable each one sets; a flag wins over
the variable). Examples:

```
--cascade-split 18,33 --cascade-remote 1=192.168.1.20:47500     # engine: layers 18-32 run on another machine
--cascade-stage-layers 18,33 --cascade-stage-listen 0.0.0.0:47500   # that machine's stage server
--cascade-gpu-layers CUDA0=18-22,CUDA1=23-26,CUDA2=27-32     # layers per card: writes --device, -ot, --tensor-split
--cascade-probe <usual flags> --cascade-probe-out a.json     # measure this machine for cascade-plan.py
--cascade-mtp 2 --cascade-gpu-topk 64                         # draft tokens per step, GPU top-k
--p100-kernels on --cuda-graphs-pascal on                     # P100 FP16 matvec kernels, CUDA graphs on Pascal
```

`--cascade-gpu-layers` puts each card's weights and its KV / recurrent state on the same card; setting `-ot` and
`--tensor-split` by hand so they disagree splits the graph at every layer and can cost 2-4x in decode speed.

Branches: work lands on `staging`; `main` only moves when a phase passes its exit check. Upstream llama.cpp is the
`upstream` remote.
