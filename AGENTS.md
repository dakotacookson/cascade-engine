# Instructions for agents working on Cascade Engine

Cascade Engine is a fork of llama.cpp. It adds a pipelined, multi-machine decode path (`llama-cascade-server`), a probe that measures a model on each machine, and a tuner that turns probe reports into a layout and launch scripts. These rules are for anyone, human or AI agent, who changes this repository.

If `AGENTS.local.md` exists at the repository root, read it. It holds the user's own instructions (git-ignored) and takes precedence over this file.

Sending a change to upstream llama.cpp (ggml-org/llama.cpp)? Their rules apply there: [docs/llama.cpp-AGENTS.md](docs/llama.cpp-AGENTS.md).

Want an AI agent to tune your models, not change the code? Read [cascade/AGENT-TUNING.md](cascade/AGENT-TUNING.md).

## Rules

- Ask the user before `git commit`, `git push`, opening a PR or posting any comment.
- In commit messages, use `Assisted-by: <assistant name>`. Do NOT use `Co-authored-by:`.
- Never write passwords, API keys or tokens into files, scripts, commits or logs. Pass them in the environment at run time.
- Cascade must work on its own. Other tools (llama-swap, the Llama RPC Farm, your own scripts) use only the probe report JSON and `cascade-plan.py --json`. Do not make the engine depend on any of them.
- Do not change a speed number in the docs without a measurement behind it (see [Measuring](#measuring)).

## Where things are

| Path | What it is |
|:---|:---|
| `cascade/engine/cascade-serve.cpp` | `llama-cascade-server`: the server, stage chain, MTP drafting |
| `cascade/engine/cascade-stage.cpp` | a stage on another machine (`--cascade-stage`) |
| `cascade/engine/cascade-probe.cpp` | `--cascade-probe`: per-machine measurement, writes the report JSON |
| `cascade/engine/cascade-core.h`, `cascade-net.h` | shared stage, sampling and network code |
| `cascade/engine/cascade-args.h` | every `--cascade-*` flag and its environment variable |
| `cascade/tools/cascade-plan.py` | the tuner: reports in, layout and launch scripts out |
| `src/llama-graph.cpp` (`build_cascade_cut`), `src/llama-context.*` | the hooks in llama.cpp that cut a model's graph into stages |
| `src/models/*.cpp` | per-architecture graphs; some have their own stage code |
| `cascade/bench/` | benchmark scripts |
| `README.md` | results, quick start, every setting |

Keep Cascade logic in `cascade/` and in small, guarded hooks in `src/`. Code paths that stock llama.cpp runs must behave exactly as upstream when no Cascade flag is set: that keeps merges from upstream easy and the stock baseline honest.

## Any model, any architecture

The probe and the tuner must work for every architecture llama.cpp loads, not only the ones they were built on. They have been checked on Qwen4 (`qwen4exp`, MoE with MTP), Qwen3.5/3.8 (`qwen35`, hybrid recurrent with MTP), LFM3 (`lfm3`, hybrid with sliding window) and Gemma 2 (`gemma2`, tied output head, f32).

- Test a change on at least two architectures that differ (dense and MoE, attention-only and hybrid recurrent, tied and separate output head).
- The stage cut must keep llama.cpp's `GGML_TENSOR_FLAG_COMPUTE` marks: branches that `ggml_build_forward_select` left out must stay out. Any graph walk must guard against cycles (recurrent state written back in place).
- The strict probe (two passes per context, junk in unused inputs, a middle-stage test, NaN counts as a failure) must pass at every boundary the tuner may use. If a model fails it, fix the cut: do not loosen the check.
- Read limits from the model, not from habit: context length (`<arch>.context_length` in the GGUF header), whether it has an MTP head, whether the output head is tied.
- A probe report is a file format other tools read. Add fields; do not rename or remove them. The tuner must still accept older reports and say when it falls back to an estimate.

## Code style

Follow llama.cpp's style ([CONTRIBUTING.md](CONTRIBUTING.md)) and these:

- ASCII only in code and docs: `-`, `->`, `x`, `...`. Write other characters in strings as escapes.
- Comments: few, short, in simple technical English, only where the code is not self-explanatory. Do not hard-wrap. Do not refer to the task or the conversation.
- Python tools run on a bare Python 3 install: standard library only.
- Windows is a first-class platform. Build and run Windows paths too (`.cmd` scripts, `\\server\share` paths, UTF-8 file reads with an explicit encoding).

## Measuring

A speed claim needs a measured stock baseline and a Cascade run, same machine, same flags, same prompt.

- Sampling: temperature 1, top-p 0.95, top-k 20, seed 42, 128 tokens out, one request per prompt size.
- Prompts: real text, sized in tokens with the model's own tokenizer (2K, 32K, 128K, and longer only within the model's trained context). Start each prompt with a unique line so no run reuses another's cache.
- Stock means the stock `llama-server` (one box) or stock llama.cpp RPC with `ggml-rpc-server` (several boxes), same commit and flags.
- Report decode and prompt speed. For MTP models also report draft acceptance: a decode difference can come from drafting alone.
- Change one thing at a time. A result that looks too good or too bad is checked again before it goes in the docs.
- No speed regressions: a change that makes any measured model slower than before is not done.

## Hardware safety

These machines are often shared and run other people's servers.

- Stop only processes you started: match them by full command line and port, never by program name alone. Do not run broad `pkill -f` patterns.
- Watch temperatures and stop above the card's limit (the Tesla P100s here stop at 82 C). Leave at least 0.5 GB free on every card.
- If a GPU drops off the bus or a machine stops answering, stop and wait: do not retry in a loop.
- Do not compile on a machine while it is measuring speed: the build load changes the numbers.
- Large models on a network share: on Windows, mapping them can fail (`0xc0000006`); use `--load-mode none` there.

## Before you push

1. `git status`: no notes, logs, test output or scratch scripts in the change.
2. Build on Linux and Windows if you touched engine code. Run the probe on at least two architectures if you touched the cut, the probe or the tuner.
3. Re-measure the affected rows of the README tables, or say in the PR which numbers are now stale.
