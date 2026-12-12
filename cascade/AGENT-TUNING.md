# Tuning your models with an AI agent

`cascade-plan.py` picks a layout from probe reports, and for most setups that is all you need. An AI agent with shell access (Claude Code, Codex, or any agent that can run commands) can go further: it can measure, try layouts and flags the tuner does not cover, and stop when the numbers stop improving. This is how the results in the README were found.

Use an agent when:

- the tuner says no layout fits, or its layout is slower than you expect;
- your hardware is unusual (mixed card generations, slow links, a Windows machine in the chain, cards shared with other work);
- you want to try settings the tuner does not choose (batch sizes, draft settings, network settings);
- you want a stock-vs-Cascade comparison for your own models.

The agent works for you on your machines. You stay in charge: it should ask before anything it cannot undo.

## What the agent needs

- Shell access to every machine in the chain (SSH from one of them is enough).
- The model files, and where each machine reads them from.
- `llama-cascade-server` on each machine, and the stock `llama-server` (and `ggml-rpc-server` for several machines) from the same build, for the baseline.
- `python3` on the machine that runs the measurements.
- Your rules: which processes and ports are yours to stop, temperature limits, which configs it must not touch.

Passwords (network shares, SSH) go in the environment, not in the brief, files or scripts.

Using the Llama RPC Farm ([README](../README.md#3-drop-it-into-llama-swap-or-the-llama-rpc-farm))? Its Auto tune
runs the probe on each machine and the planner for you (steps 3 and 4), and keeps each probe report for the same
model, binary and hardware, so a second tune takes under a minute. Start an agent from its result when you want to go further.

## A brief to start from

Paste this to your agent and fill in the parts in angle brackets:

```text
Tune Cascade Engine for <model file> on <machines: names, addresses, GPUs>.
Goal: the fastest decode at <context sizes> without running out of memory. Prompt speed second.

Rules:
- Read cascade/AGENT-TUNING.md and AGENTS.md in the cascade-engine repository first.
- Stop only processes you started, matched by command line and port. Never kill by program name.
- Stop if any GPU passes <limit> C, and leave at least 0.5 GB free on every card.
- Do not edit <configs you must not touch>. Ask me before anything you cannot undo.
- Measure with the fixed settings in the guide. Change one thing at a time.
- Report each result as a table: settings, decode t/s, prompt t/s, draft acceptance, and the stock baseline.
```

## The workflow

### 1. Know the hardware and the model

- On each machine: `nvidia-smi` (cards, free memory, temperature), the network speed between machines, whether the model file is local or on a share.
- From the model's GGUF header: architecture, trained context length (`<arch>.context_length`), whether it has an MTP head. Never test past the trained context.

### 2. Measure stock first

Run the stock server with the flags you normally use and measure it (step 5). One machine: `llama-server`. Several machines: `llama-server --rpc HOST:PORT,...` with `ggml-rpc-server -H 0.0.0.0 -p PORT` on the others. Every later number is compared with this.

### 3. Probe each machine

```bash
llama-cascade-server --cascade-probe <your usual flags> --cascade-probe-out <machine>.json
```

Probe at the largest context you will serve. The probe takes from under a minute (2B models) to about 7 minutes
(Qwen4-35B, 40 layers), longer when the model is read from a network share. It sizes the layers on the cards with a
dry run first, and retries with fewer layers on the cards when the model does not load. Read the report:

- `split_ok`: layer boundaries that can be machine boundaries. A boundary missing here cannot be used.
- `costs`: time and memory per layer kind on each card. `"estimated": true` means a layer could not run alone on that card (usually memory): treat that card's numbers with care.
- `devices[].free_with_model`: free memory with the model loaded.
- `vocab.draft`: for MTP models, how often a draft is kept at each draft vocabulary size.
- `skipped`: probe steps that crashed and were skipped.

### 4. Start from the tuner, then try changes

```bash
python3 cascade/tools/cascade-plan.py main.json box2.json=HOST:47500 --ctx-size <ctx> --at <tokens> --scripts plan/
```

Label every report `REPORT=HOST:PORT` and the planner also tries each machine as the main one (`--main auto`, the
default; `--main first` keeps the first report as main). Other planner options worth knowing:

| Option | What it does |
|:---|:---|
| `--json` | prints the plan as JSON for scripts |
| `--use-all` | only layouts that give every machine layers |
| `--cards M=DEV[+DEV],...` | only these cards (M is 0 for the main machine, 1.. for the others) |
| `--ram off` or `HOST:PORT=GB,...` | RAM the plan may put layers in (default: each machine's free RAM less 2 GiB) |
| `--objective balance` | least time on the busiest card, for pipelined drafts (`--cascade-spec-pipe`) |
| `--measure-net` | times the network to each machine instead of assuming 2.1 ms |
| `--bin PATH` | the engine binary the scripts run |

Its scripts turn on the MTP drafts the plan counts on. Take its layout as the first guess, measure it, then try one
change at a time. Things worth trying:

| Setting | What it changes |
|:---|:---|
| `--cascade-gpu-layers DEV=A-B,...` | which layers each card runs |
| `--cascade-split`, `--cascade-remote` | stage boundaries and the machines that run them |
| `--batch-size`, `--ubatch-size` | prompt speed and compute buffer size |
| `--spec-draft-n-max` | MTP draft tokens per step |
| `--cascade-draft-vocab N` | rows the draft head scores: cheaper drafts, but fewer kept if cut too far |
| `--cascade-gpu-topk N` | sampling candidates picked on the GPU (on by default) |
| `--cascade-net-window`, `--cascade-pipe-lead` | network requests in flight, how far stages run ahead |
| `--cache-type-k`, `--cache-type-v` | cache size against quality |

Every flag is in the README's Settings section.

### 5. Measure the same way every time

One request per prompt size, at fixed sampling, reading the server's own timings:

```python
import json, sys, urllib.request
port, prompt_file = sys.argv[1], sys.argv[2]
body = {"messages": [{"role": "user", "content": open(prompt_file, encoding="utf-8").read()}],
        "temperature": 1.0, "top_p": 0.95, "top_k": 20, "max_tokens": 128, "seed": 42}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
t = json.loads(urllib.request.urlopen(req, timeout=3600).read())["timings"]
print(f"prompt {t['prompt_n']} at {t['prompt_per_second']:.0f} t/s, decode {t['predicted_n']} at "
      f"{t['predicted_per_second']:.1f} t/s, drafts {t.get('draft_n_accepted')}/{t.get('draft_n')}")
```

- Prompts of real text, sized with the model's tokenizer (`llama-tokenize -m MODEL -f FILE --show-count`). Start each with a unique line so no run reuses a cached prompt.
- Stock and Cascade at the same context size and flags.
- For MTP models, compare draft acceptance as well as speed: a lower decode can come from fewer kept drafts alone, not slower steps.
- A surprising result is measured again before anything is concluded.

### 6. Check it is right, not only fast

- Same model, greedy sampling (temperature 0): Cascade and stock should give the same text.
- Run the longest context you will serve once, all the way.
- Check free memory on every card under load.

### 7. Keep the result

Write down the final flags and launch scripts, with the table of results against stock. If the best layout came from the tuner, `plan/` already has the scripts.

## Problems we hit, and what fixed them

| Problem | Fix |
|:---|:---|
| A new server cannot open its port right after the last one stopped | wait until `ss -tan` no longer lists the port (closing connections hold it) |
| Windows: a script cannot read a prompt file | open text files with `encoding="utf-8"` |
| Windows: the model crashes while loading from a network share (`0xc0000006`) | current builds read a model on a share instead of mapping it (with `--load-mode` at auto); on older builds pass `--load-mode none` |
| Windows: the probe or a stage is killed with no report, or `CUDA error: shared object initialization failed` | update to v2.1.0-cascade or later: older builds pinned host memory for every layer a card did not run |
| One machine fails and every other one exits too | by design: a failure on any machine ends the whole run. Read the first error in each machine's log |
| Windows: `\\server\share` paths lose a backslash in generated commands | do not re-escape paths taken from the tuner's `.cmd` scripts |
| The tuner says no layout fits at a smaller context than the probe's | pass `--ctx-size` so it scales the cache to the context you serve |
| A card's layer cost is marked estimated | that card could not run the layer alone; the tuner takes memory from the same layer kind measured elsewhere |
| Context set past the model's trained length | read `<arch>.context_length` and stay at or below it |
| An MTP model decodes slower with Cascade than stock at long prompts | compare draft acceptance; try `--cascade-draft-vocab 0` (full vocabulary) |
| A remote stage over SSH never returns | start it detached (`setsid nohup ... &`) with its output redirected |
