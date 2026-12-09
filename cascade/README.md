# cascade/

The Cascade Engine's own code, kept apart from upstream llama.cpp so rebases stay easy. The project overview, the
measured numbers and the quick start are in the [main README](../README.md).

- `engine/`: the engine (`cascade-core.h`), the server (`cascade-serve.cpp`), the stage server (`cascade-stage.cpp`,
  `cascade-net.h`), the harness (`cascade-run.cpp`) and launch scripts (`serve-farm.sh` starts the server with the
  farm's flags for Mix-33G).
- `bench/`: server benchmarks (`bench-server.py`), long reasoning checks, one- and two-box launchers
  (`rpc-cascade.sh` for Cascade, `rpc-stock.sh` for stock RPC). Logs go to `$CASCADE_LOG_DIR` (default
  `~/cascade-logs`).
- `probe/`: per-card bandwidth (`bw_probe.cu`, `nvcc -O3 -arch=native bw_probe.cu -o bw_probe`) and network
  round trip (`net_probe.py serve PORT` on one box, `net_probe.py HOST PORT` on the other).
- `tools/`: result comparison, GPU monitoring, profiling summaries, box sync.
- `PLAN.md`, `REPORT.md`: the plan, measurements and phases.

Environment settings read by the server: `CASCADE_SPLIT` (stage bounds), `CASCADE_TS` (tensor split when `-ts` is not
given), `CASCADE_REMOTE` (`stage=host:port` for a remote stage), `CASCADE_REMOTE_WAIT`, `CASCADE_SKIP_TENSORS`,
`CASCADE_PIPE_LEAD`, `CASCADE_NET_WINDOW`, `CASCADE_GPU_TOPK` (default 64: the last card sends only the top
64 candidates per token to the CPU, not the full logits; 0 turns it off). The stage server reads `CASCADE_STAGE_LAYERS` and `CASCADE_STAGE_LISTEN`.

Branches: work lands on `staging`; `main` only moves when a phase passes its exit check. Upstream llama.cpp is the
`upstream` remote.
