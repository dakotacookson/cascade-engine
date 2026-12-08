# cascade/

The cascade engine's own code, kept apart from upstream llama.cpp so rebases stay easy.

- `PLAN.md`: the plan, measurements and phases.
- `probe/bw_probe.cu`: per-card read bandwidth and 16 KB copy latency (`nvcc -O3 -arch=native bw_probe.cu -o bw_probe`).
- `probe/net_probe.py`: TCP round trip between two boxes (`net_probe.py serve PORT` on one, `net_probe.py HOST PORT` on the other).
- `bench/baseline.py`: start llama-server with a flag set and measure speed and MTP acceptance. Logs go to `$CASCADE_LOG_DIR` (default `~/cascade-logs`).

Branches: work lands on `staging`; `main` only moves when a phase passes its exit check. Upstream llama.cpp is the `upstream` remote.
