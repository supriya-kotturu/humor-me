# Explorer (Northeastern HPC) jobs

GPU batch work only. Nothing on the laptop may depend on these jobs having run: the sim and
bandits start on placeholder priors.

Access is through the CS5180 course (Fall 2026). Course-only accounts and the student dir
are **deleted after final grades**: copy results back to the laptop after every run.

## Limits that shape how we use it (NURC course guide)

| Partition | Time default / max | Running jobs | RAM |
|---|---|---|---|
| `courses` (CPU) | 4 h / 24 h | 50 | 256 GB |
| `courses-gpu` | 4 h / 8 h | **1** | **12 GB** |

- A `courses-gpu` session idle for ~1 h gets an email, then is killed. Long runs go through
  `sbatch`, not an open notebook.
- 12 GB system RAM: enough for a 7B model (weights go to the GPU), not for loading all 400k
  jokes next to it. The script reads only the sample.
- One GPU job at a time: free an interactive GPU session before `sbatch`.
- **GPUs:** `courses-gpu` has **V100-SXM2 (32 GB)** and **P100 (12 GB)** nodes
  (`sinfo -p courses-gpu --Format=nodes,gres:40,statecompact`). Neither supports bfloat16, so
  models load in float16 (`--dtype half`). The job requests a V100.
- **Driver supports CUDA ≤ 12.3** (`found version 12030`), so PyTorch must be a **cu121** build.
  Current vLLM needs newer drivers and drops Volta, so the job uses plain `transformers`
  (`--backend transformers`, the default).
- **Login node (`explorer-0X`) is for light work only** (git, editing, `sbatch`): it killed a 1-minute
  data-prep step. Anything heavy runs where the prompt shows a compute node (`cNNNN`/`dNNNN`).

## The environment that works (2026-10-31)

| Piece | Version | Why |
|---|---|---|
| Python | `module load python/3.13.5` | Default `python3` is 3.9: too old for current ML libraries. uv couldn't download its own 3.12 (GitHub transfers timed out) |
| Installer | `uv` (installed with the 3.13 module's pip) | Much faster than pip on network storage, with visible progress |
| PyTorch | `torch==2.5.1+cu121` | Matches the CUDA 12.3 driver |
| transformers | `>=4.56,<5` (4.57.6 tested) | 5.x needs a newer torch than 2.5 |
| **Not installed** | vLLM, torchvision, torchaudio | vLLM can't run here; torchvision leftovers break `transformers` imports |

Exact list: [requirements-cluster.txt](requirements-cluster.txt). `explorer/env.sh` loads the module,
activates the venv and sets `HF_HOME`/`UV_CACHE_DIR` in the course dir.

## One-time setup

Use **OOD → Clusters → Explorer Shell Access** (the "JupyterLab ML Courses" app fails with "does not
supply a sub app form file"). Run installs as **batch jobs**: they survive a closed browser, and
interactive sessions were killed mid-install by their time limit. **Paste each command as one
line**: a blank line after a trailing backslash makes `sbatch` wait for a script on stdin.

```bash
# login node: clone and get uv (light work)
export COURSE_DIR=/courses/CS5180.202710/students/$USER          # term 202710 = Fall 2026
cd $COURSE_DIR && git clone https://github.com/supriya-kotturu/humor-me.git && cd humor-me
module load python/3.13.5 && python3 -m pip install --user uv && module unload python/3.13.5
export PATH=$HOME/.local/bin:$PATH && mkdir -p logs

# venv + packages, as a batch job (~5 min); then read logs/setup-<id>.out
sbatch -p courses --cpus-per-task=4 --mem=32G --time=01:00:00 -o logs/setup-%j.out --wrap 'module load python/3.13.5; export UV_CACHE_DIR=$COURSE_DIR/uv-cache; uv venv --clear --python "$(which python3)" $COURSE_DIR/venv && source $COURSE_DIR/venv/bin/activate && uv pip install -r explorer/requirements-cluster.txt --index-strategy unsafe-best-match && python -c "import torch, transformers; from transformers import Qwen2ForCausalLM; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"'
```
The log's last line should be `2.5.1+cu121 4.57.x False` (`False` is right: no GPU on a CPU node).

**Data:** `train.jsonl` is gitignored. Rebuild it on a compute node instead of uploading. It's
deterministic, so the joke ids match the laptop's (check `after_length: 402981`):
```bash
srun -p courses --cpus-per-task=2 --mem=16G --time=00:30:00 --pty bash
cd $COURSE_DIR/humor-me && git clone --depth 1 https://github.com/orionw/rJokesData data/external/rJokesData
module load python/3.13.5 && python3 -m pipeline.rjokes && exit
```

**GPU smoke test** (50 jokes; the first run also downloads the 7B model, ~15 GB, in < 1 min):
```bash
srun -p courses-gpu --gres=gpu:v100-sxm2:1 --cpus-per-task=4 --mem=12G --time=00:30:00 --pty bash
cd /courses/CS5180.202710/students/$USER/humor-me && source explorer/env.sh
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python explorer/label_modes.py --input data/processed/rjokes/train.jsonl --n 50 --out /tmp/smoke.jsonl --dtype half
head -3 /tmp/smoke.jsonl && exit
```
Measured 2026-10-31: `True Tesla V100-SXM2-32GB`; **50/50 labeled, 3.4 jokes/s, 0 parse failures**
(→ ~2.5 h for 30k). The "generation flags are not valid" warning is expected: decoding is greedy.
The batch run was faster: **5.2 jokes/s, 30k in ~1.6 h, 11 parse failures** (job 11534420;
[log screenshot](../assets/labeling/batch-labeling.png)).

## Runs

| Step | How | Output |
|---|---|---|
| Smoke test (interactive) | See "GPU smoke test" above. **Then `exit` the session.** | Throughput, parse failures |
| Full labeling (batch) | `mkdir -p logs && sbatch explorer/label_modes.sbatch` (override: `N=5000 MODEL=... sbatch ...`) | `data/processed/rjokes/modes.jsonl` (ids + labels, no text) |
| Monitor / cancel | `squeue -u $USER`, `tail -f logs/humor-label-<id>.out`, `scancel <id>` | |
| **Interrupted?** (time limit, node failure, `scancel`) | Submit the **same** command again. It skips ids already in `modes.jsonl` (checkpointed every 2,000 jokes) and continues, on whatever node it gets | Same file, grows |
| **Is the sample big enough?** | Printed at the end of the job (`explorer/mode_precision.py`): per-mode 95% CI of the mean upvote percentile | Table; "extend" hint if any mode is wider than ±0.02 |
| **Room labels (D-89)** | `mkdir -p logs && sbatch explorer/label_state.sbatch` (smoke test: `python -m explorer.label_state --n 50 --out /tmp/state_smoke.jsonl --dtype half`). Resumable like the mode labels | `data/processed/rjokes/state.jsonl` (ids + venue/energy/age, no text), then `dpo_state.jsonl` (text + mode + room, **cluster only**) |
| **Extend the sample** | `N=60000 sbatch explorer/label_modes.sbatch` (same seed → labels the *next* 30k of the same shuffle) | Same file, grows |

**Precision rule (fixed before the first run):** label 30k; if any mode's 95% CI half-width on
mean percentile is wider than ±0.02, extend by 30k and recheck. Precision depends on jokes per
mode (±0.29/√n), not on the share of the 400k labeled.

## Exp 24 judge (Qwen ranks generated bits from your votes)

Runs `explorer/judge_generators.py` on a bundle the laptop writes: the generated bits of Exp 24 and your rankings, as prompts
(our own jokes only, no rJokes, no model names, no key file). Output is a ranking of letters per call. Everything lives under
`data/model_comparison/judge/` (gitignored). Why Qwen: it is neither candidate's family, and it is already cached here
(D-95).

| Step | Where | How |
|---|---|---|
| 1. Bundle | laptop | `python -m sim.compare_generators judge --export-bundle data/model_comparison/judge` (smoke: add `--smoke 3`). Writes `calls.jsonl`. Needs your 30 votes and `run` finished |
| 2. Upload | OOD **Files** app (Clusters > Explorer > Files), or `scp` | Put `calls.jsonl` in `$COURSE_DIR/humor-me/data/model_comparison/judge/` (make the folder if it is missing). Upload that one file only |
| 3. Smoke test | cluster | `mkdir -p logs && LIMIT=3 sbatch explorer/judge_generators.sbatch`, then `cat data/model_comparison/judge/replies.jsonl`: three lines with a `ranking` each, and `logs/humor-judge-<id>.out` showing the time per call. Delete `replies.jsonl` before the full run (or upload the full bundle: finished ids are skipped) |
| 4. Full run | cluster | `sbatch explorer/judge_generators.sbatch` (about 180 prompts of 12 to 20k tokens; V100, float16, SDPA attention, greedy; `courses-gpu` allows 8 h). Interrupted? Submit the same command again: it skips ids already in `replies.jsonl`. It exits with an error if some calls were not rankings: submit again to retry them (`replies.jsonl.failed.jsonl` shows what the model said) |
| 5. Download | OOD Files app | Copy `data/model_comparison/judge/replies.jsonl` to the laptop |
| 6. Score | laptop | `python -m sim.compare_generators judge --import-replies <downloaded file>`, then `score` |

A long few-shot prompt is the risk here: if a call runs out of GPU memory the job splits it, then skips it, and the next run tries it again.
The `--max-len 30000` default is Qwen2.5's 32k context less room for the reply.

## Exp 24 judge with Ollama (first model to try: qwen3.8:27b)

The same bundle and the same steps as the Qwen2.5-7B judge above, with an Ollama server inside the job. Why: the user picked
`qwen3.8:27b` from Ollama's local list; it is neither Gemini nor Claude, and a 27B model at 4 bit (about 17 GB) fits a V100 (D-95).
Qwen2.5-7B stays the fallback.

**Before you rely on it (not verified from here):**
- The Ollama Linux build must support the **V100 (compute 7.0)** and the cluster driver (**CUDA <= 12.3**). If it cannot start on
  the GPU the job fails loudly: it checks `ollama ps` shows GPU use (and no CPU offload) before any call, instead of running a 27B
  model on the CPU for hours.
- The compute node must reach Ollama's registry for the one-time ~17 GB `ollama pull`. If it cannot, run the pull once from a
  `courses` CPU job with the same `OLLAMA_MODELS`, then submit the GPU job.
- **Context:** Ollama truncates a prompt silently to its context window. The job starts the server with `OLLAMA_CONTEXT_LENGTH=32768`,
  the judge asks for that context in each request, refuses a prompt estimated above it, and treats a reply whose `prompt_eval_count`
  is under half the estimate as truncated (listed in `replies.jsonl.failed.jsonl`, retried on the next run, never an answer).
  Each call starts with a unique line so Ollama cannot reuse a cached prefix (otherwise that count would be misleading), which means
  the examples are re-read every call: expect on the order of a minute per prompt, so a few hours for the 180 calls (an estimate).

| Step | Where | How |
|---|---|---|
| 1. Bundle | laptop | `python -m sim.compare_generators judge --judge-provider ollama --export-bundle data/model_comparison/judge-ollama` (smoke: add `--smoke 3`). Needs your 30 votes and `run` finished |
| 2. Upload | OOD **Files** app | Put `calls.jsonl` in `$COURSE_DIR/humor-me/data/model_comparison/judge-ollama/` (that one file only) |
| 3. Smoke test | cluster | `mkdir -p logs && LIMIT=3 sbatch explorer/judge_ollama.sbatch`. The first job installs Ollama under `$COURSE_DIR/ollama` (no root) and downloads the model to `$COURSE_DIR/ollama/models`, so it is slow; read `logs/humor-judge-ollama-<id>.out` (it prints `nvidia-smi` and `ollama ps`: the PROCESSOR column must say `100% GPU`) and `data/model_comparison/judge-ollama/replies.jsonl` (three lines, each with a `ranking`) |
| 4. Full run | cluster | `sbatch explorer/judge_ollama.sbatch` (V100, 8 h max, 12 GB system RAM: the model lives in GPU memory). Interrupted? Submit the same command again: it skips ids already in `replies.jsonl` and the model is already on disk. It exits with an error if calls were not rankings: submit again |
| 5. Download | OOD Files app | Copy `replies.jsonl` to the laptop |
| 6. Score | laptop | `python -m sim.compare_generators judge --judge-provider ollama --import-replies <file>`, then `score` |

Other model: `MODEL=<name> sbatch explorer/judge_ollama.sbatch` (and `--judge-model <name>` on the laptop); fallbacks in order are
muse-glimmer 30b, then the transformers Qwen2.5-7B job above.

## Training the writer (D-123, D-124)

SFT and DPO of `Qwen/Qwen3-4B-Instruct-2507` (the same model as the laptop's `qwen3:4b-instruct`), LoRA, fp16 on the V100, TRL. Three
writers: **A** the base, **B** SFT then DPO on Haiku's labelled pairs (DPO toward an AI judge's taste), **C** DPO on your own 120 pairs.
Why this model and not bonsai: D-124 (bonsai has no full-precision checkpoint and needs transformers 5.2 or newer). Training text uses
Ollama's chat layout, not Hugging Face's (`explorer/chatml.py`, D-124). Times are estimates until `smoke.sbatch` measures a step.

**Run order.** Every step is yours to run; the PR ran none of them. "Laptop" steps need Ollama up with `OLLAMA_NUM_PARALLEL=3` and
`OLLAMA_CONTEXT_LENGTH=8192`, and no live show running (the GPU is shared).

| # | Where | Command | Time (estimate) | Cost |
|---|---|---|---|---|
| 1 | laptop | `python -m sim.dpo_pairs write --split train --writer qwen3:4b-instruct --env-file backend/.env` (resumable; then `topup --split train --writer qwen3:4b-instruct --env-file backend/.env`) | 800 bits at about 8 to 11 s: 2 to 3 h | Haiku safety check, about $0.3 |
| 2 | laptop | `python -m sim.dpo_pairs label --split train --writer qwen3:4b-instruct --env-file backend/.env` (resumable; prints the cost as it goes) | at most 4,800 calls: 30 to 60 min | about $1.3 with caching ($12 without) |
| 2a | laptop | After PR #91 (rules-v4, D-125) passes your hand check and is merged: `git merge origin/main`, then `python -m sim.dpo_pairs reflag --split train --writer qwen3:4b-instruct --env-file backend/.env` (resumable; frees threads the old name check wrongly rejected, prints the cost), then step 2 again (asks only for the new pairs). Skip it and train on today's export if you decide not to wait (D-123) | minutes, then a few hundred calls | an estimate: under $0.5 in all |
| 3 | laptop | `python -m sim.dpo_pairs export --writer qwen3:4b-instruct`: writes `data/dpo/train/` (`sft_B`, `dpo_B`, `dpo_C`, `eval_prompts`, `manifest.json`) | seconds | none |
| 4 | laptop | `scp data/dpo/train/{sft_B,dpo_B,dpo_C}.jsonl data/dpo/train/manifest.json <you>@<explorer login host>:/courses/CS5180.202710/students/<you>/humor-me/data/dpo/train/` (make the folder first; or the OOD Files app). `eval_prompts.jsonl` stays on the laptop | minutes | none |
| 5 | cluster, once | `git fetch && git checkout feat/dpo-train` (or `main` once merged), then install the training libraries into the same venv: `sbatch -p courses --cpus-per-task=4 --mem=32G --time=01:00:00 -o logs/setup-train-%j.out --wrap 'source explorer/env.sh; uv pip install -r explorer/requirements-train.txt -c explorer/requirements-cluster.txt --index-strategy unsafe-best-match'` | about 5 min | none |
| 6 | cluster | `mkdir -p logs && sbatch explorer/smoke.sbatch`, then read `logs/humor-smoke-<id>.out`: the versions, `[template] tokenizer == render_hf`, `[model] ... all fp32`, `[data] longest row` under 1536, a loss for every step, the second B run continuing from `checkpoint-6` (`[resume] from ...checkpoint-6 (own checkpoint, torch.load guard bypassed for optimizer/scheduler/rng state)`; a resume that is refused says `[resume] refusing`), `[memory] peak`, seconds per step, the tail of each tokenized example (the end token `<|im_end|>` once), `[tokenizer] merged folder == base tokenizer`, and a last block of `[summary]` lines, one per stage (ok / failed / skipped): paste that block. NaN lines: see below the table. **Do not submit anything long until this looks right.** | 30 to 45 min (first run downloads the 8 GB model) | none |
| 7 | cluster | `sbatch explorer/sft_B.sbatch` | about 1 to 2 h | none |
| 8 | cluster | `sbatch explorer/dpo_B.sbatch` (merges the SFT adapter first) | 3 to 6 h | none |
| 9 | cluster | `sbatch explorer/dpo_C.sbatch` (independent of B; `courses-gpu` runs one job at a time, so queue it behind or before B) | under 1 h | none |
| 10 | cluster | `WRITER=C ADAPTER=data/dpo/train/runs/dpo_C sbatch explorer/merge_gguf.sbatch`, then `WRITER=B ADAPTER=data/dpo/train/runs/dpo_B BASE=data/dpo/train/runs/merged_sft_B sbatch explorer/merge_gguf.sbatch` (CPU partition; the first one builds llama.cpp and installs cmake into the venv if it is missing, so queue B's with `--dependency=afterany:<C's job id>` to keep two builds out of the same folder) | about 30 min each | none |
| 11 | laptop | `scp <you>@<host>:/courses/CS5180.202710/students/<you>/humor-me/data/dpo/train/runs/gguf/*-Q4_K_M.gguf data/dpo/train/gguf/` (about 2.5 GB each; Explorer course storage is deleted after final grades, so copy everything back now) | minutes | none |
| 12 | laptop | `ollama show qwen3:4b-instruct --modelfile > data/dpo/train/gguf/Modelfile.base`, then for each writer `python -m sim.dpo_pairs modelfile --base data/dpo/train/gguf/Modelfile.base --gguf data/dpo/train/gguf/humor-qwen3-B-Q4_K_M.gguf --out data/dpo/train/gguf/Modelfile.B` and, from inside that folder, `cd data/dpo/train/gguf && ollama create humor-qwen3-B -f Modelfile.B` (same for C; Ollama 0.40 reads the Modelfile's `FROM ./` against the current folder, and from the repo root it fails with "invalid model name"). The Modelfile keeps the base's template and parameters and swaps only the weights | minutes | none |
| 13 | laptop | `python -m sim.dpo_pairs eval write --writer A --env-file backend/.env`, then `ollama stop` it and the same for `--writer B` and `--writer C` (60 bits each, one writer at a time: the bit times are the latency measure) | about 10 min each | Haiku safety check, about $0.1 |
| 14 | laptop | `python -m sim.dpo_pairs eval plan` (30 of 30 pairs ready?), `eval power`, **then `eval bar --wins N`** (the proposal is 10; `eval vote` refuses without it, after the re-rank's self-agreement is known) | minutes | none |
| 15 | laptop | `python -m sim.dpo_pairs eval vote` (30 blind pairs: 15 B against A, 15 C against A; resumable, `q` stops) | at your ranking pace (5 to 6 min a pair) 2.5 to 3 h; unmeasured | none |
| 16 | laptop | `python -m sim.dpo_pairs eval judge --model opus --env-file backend/.env`, then `--model haiku` (reported only) | 30 to 60 min | Opus about $2.7 (360 calls), Haiku about $0.1 |
| 17 | laptop | `python -m sim.dpo_pairs eval score --record`, then `python scripts/run_notebook.py notebooks/decisions-model.ipynb` | minutes | none |
| 17a | laptop | `python -m sim.dpo_pairs eval examples` (the first pair of each outcome per comparison, trained writer on the left, to `reports/dpo/vote-examples.md`) and `python -m sim.dpo_pairs eval rejected --match "suicid\|self-harm" --out reports/safety/suicide-rejections.md` (every thread the safety filter rejected for that reason). `eval score` also splits each comparison's votes by which bit was longer (reported only) | seconds | none |
| 18 | cluster | **Exp 41 (D-126), B after SFT only:** `ls data/dpo/train/runs/merged_sft_B/config.json` (built by `dpo_B.sbatch`), then `WRITER=S ADAPTER=data/dpo/train/runs/sft_B MERGED=data/dpo/train/runs/merged_sft_B sbatch explorer/merge_gguf.sbatch` (reuses that merged folder, converts and quantizes only). Check `head -c 4` gives `GGUF` and note the sha256 | about 20 min | none |
| 19 | laptop | Download `humor-qwen3-S-Q4_K_M.gguf` to `data/dpo/train/gguf/`, compare the sha256, `cd data/dpo/train/gguf && ollama create humor-qwen3-S -f Modelfile.S` (B's Modelfile with the weights swapped), then `python -m sim.dpo_pairs eval write --writer humor-qwen3-S --env-file backend/.env` (one writer loaded) | about 15 min | Haiku safety check, about $0.05 |
| 20 | laptop | **Votes dropped, D-139 (4 of 30 answered, kept, not analysed): skip `plan`, `bar` and `vote`.** `sft_eval judge --model opus --env-file backend/.env` and `--model haiku`, `sft_eval score --record`, then rerun `notebooks/decisions-model.ipynb` | votes 2.5 to 3 h; judges 30 min | Opus about $1.8, Haiku about $0.1 |
| 21 | laptop | **S2 (D-132, Exp 44), data.** `python -m sim.s2_data headlines --days 30 --env-file backend/.env` (past month's news, gist-v2; needs at least 400 gists; the name rescue is always on here, and the run prints how many gists it saved and which words are still rejected). To refetch: `headlines --rebuild`, then `python -m sim.s2_data pool --rebuild` (both refused once bits are written), then `python -m sim.s2_data pool` (freezes 2,200 training bits and 60 eval prompts; do it before any writing) | minutes | Haiku, a few cents |
| 22 | laptop | `python -m sim.s2_data write --writer qwen3:4b-instruct --env-file backend/.env` (resumable), then `topup` with the same flags. Add `--opener-hint` to both only if Claude says so after the pilot (D-132, option 3): it spreads openers at generation and leaves the exported prompts plain; one folder is one mode. Ollama up with `OLLAMA_NUM_PARALLEL=3` and `OLLAMA_CONTEXT_LENGTH=8192`, no live show running | 2,200 bits at about 8 to 11 s: 5 to 7 h; unmeasured | Haiku safety check, about $0.9 |
| 23 | laptop | `python -m sim.s2_data label --writer qwen3:4b-instruct --teach-root <main checkout>/data/dpo --env-file backend/.env` (prints the cost first; at most 4 workers), then `export` and `gate --record` (writes `data/dpo/train/sft_S2.jsonl`, `manifest_S2.json`, and `reports/metrics/s2_data.json`). **Stop here if the gate fails** and tell Claude: no GPU time until the data passes | 1 to 2 h | about $3.6 with caching (scaled from $2.6 at 1,600 bits) |
| 24 | laptop | `scp data/dpo/train/sft_S2_conn.jsonl data/dpo/train/sft_S2_conn_val.jsonl data/dpo/train/manifest_S2_conn.json <you>@<explorer login host>:/courses/CS5180.202710/students/<you>/humor-me/data/dpo/train/` (the connected-only export, row 32: 869 rows plus 60 validation rows, gate passed at the 800-row bar) | minutes | none |
| 25 | cluster | Two runs, one at a time (courses-gpu runs one job). **First, like-for-like with S:** `DATA=data/dpo/train/sft_S2_conn.jsonl OUT=data/dpo/train/runs/sft_S2 sbatch explorer/sft_B.sbatch` (S's recipe: 2 epochs, no validation). **Then the epoch curve:** `DATA=data/dpo/train/sft_S2_conn.jsonl VAL=data/dpo/train/sft_S2_conn_val.jsonl EPOCHS=4 OUT=data/dpo/train/runs/sft_S2_4ep sbatch explorer/sft_B.sbatch` (logs `eval_loss` on the validation rows and keeps a `checkpoint-N` folder per epoch; lr stays 1e-4; its learning rate falls on a 4-epoch schedule, so its epoch 2 is not S's recipe) | about 1 to 1.5 h, then 2.5 to 3.5 h | none |
| 26 | cluster | One merge per epoch to compare: `WRITER=S2e1 ADAPTER=data/dpo/train/runs/sft_S2_4ep/checkpoint-<N of epoch 1> sbatch explorer/merge_gguf.sbatch`, likewise `S2e2`, `S2e3`, `S2e4` (`ls data/dpo/train/runs/sft_S2_4ep` shows the checkpoint numbers; the 2-epoch run merges as `WRITER=S2 ADAPTER=data/dpo/train/runs/sft_S2`; `merge_gguf.sbatch` takes any adapter folder; each gives `humor-qwen3-S2eK-Q4_K_M.gguf`; check `head -c 4` gives `GGUF` and note the sha256). Pick the epoch by code scores on the eval set, votes only for the winner | about 30 min | none |
| 27 | laptop | Download the GGUF to `data/dpo/train/gguf/`, compare the sha256, `python -m sim.dpo_pairs modelfile --base data/dpo/train/gguf/Modelfile.base --gguf data/dpo/train/gguf/humor-qwen3-S2-Q4_K_M.gguf --out data/dpo/train/gguf/Modelfile.S2`, then `cd data/dpo/train/gguf && ollama create humor-qwen3-S2 -f Modelfile.S2`. The eval bench (S against S2) is a later PR | minutes | none |
| 28 | laptop | **Funniness filter (D-133, Exp 45), after row 23's `label`.** `python -m sim.s2_funny calib sample --env-file backend/.env` (freezes 80 bits, 40 topic and 40 headline, connected threads only; asks judge v2 about the bits it visits) | minutes | Haiku, a few cents |
| 29 | laptop | `python -m sim.s2_funny calib bar` (fixes the proposed bar: precision at least 75% with at least 16 judge-yes bits, and kappa at least 0.4; **change the flags first if you want another bar**, it cannot change after you vote), then `python -m sim.s2_funny calib vote` (80 bits, "obviously funny to a typical audience?" y or n, `q` stops, resumable, `--limit 40` for two sittings) | about 35 min of your time | none |
| 30 | laptop | `python -m sim.s2_funny calib judge --model haiku --env-file backend/.env`, then `--model opus` (the rubric is `FUNNY_RUBRIC` in `sim/s2_funny.py`, drafted by Claude: edit it **before** this step if you want to) | 2 min | Haiku under $0.05; Opus about $0.30 |
| 31 | laptop | `python -m sim.s2_funny calib score --record` (-> `reports/metrics/s2_funny_calib.json`; prints agreement, precision, kappa, both yes rates and the yield projection). **Done 2026-12-01: no judge passed (Exp 45, negative), so there is no funny filter; go to row 32's connected-only export** | seconds | none |
| 32 | laptop | **The data S2 trains on (D-133, after Exp 45):** `python -m sim.s2_funny connected --env-file backend/.env` (each bit's best usable thread that judge v2 calls connected, under the caps; writes `data/dpo/train/sft_S2_conn.jsonl`, `sft_S2_conn_val.jsonl` and `manifest_S2_conn.json`), then `python -m sim.s2_data gate --conn --record`. Use these files in rows 24 and 25 in place of `sft_S2.jsonl` and `sft_S2_val.jsonl`. (`funny` is only for a judge that passed) | 20 to 40 min | Haiku (connectedness), a few dollars at most |
| 33 | laptop | **Too few rows?** `python -m sim.s2_data pool --extend 1000` (even number; the old bits stay valid), then rows 22, 23 and 32 again for the new bits only. About 3 s a bit to write, about $1.6 per 1,000 bits to label. Not needed: you accepted 869 rows and lowered the bar to 800 (2026-12-01) | hours of writing | about $1.6 per 1,000 bits |
| 34 | laptop | **Exp 46 (D-133 addendum): does judge v2 agree with you on qwen3 threads?** `python -m sim.s2_conn_check draw` (freezes 20 threads, 10 topic and 10 headline), `python -m sim.s2_conn_check judge --env-file backend/.env`, `python -m sim.s2_conn_check label` (your blind y or n: one bit, or separate jokes? `q` stops, resumable), then `python -m sim.s2_conn_check score --record` (-> `reports/metrics/s2_conn_check.json`) and rerun `notebooks/decisions-model.ipynb` | about 10 min of your time | Haiku, about 15 calls, cents |
| 35 | laptop | **Exp 44's model side (D-132): the eval bench, S2e1 against the base A** (`sim/s2_eval.py`; after S2 is merged and `ollama create humor-qwen3-S2` is done). `python -m sim.s2_eval write --writer qwen3:4b-instruct --env-file backend/.env` (A, the base every number is against): 60 eval bits, one writer served at a time (`ollama stop` the others), resumable, into `data/dpo-s2/eval/<writer>/`. **Repeat for `humor-qwen3-S2e1` (the chosen writer), then optionally `humor-qwen3-S2` and `humor-qwen3-S2e4` (the epoch comparison) and `humor-qwen3-S` (a descriptive row only: different training data, not compared).** Refuses if the pool's eval split is not `eval_prompts_S2.jsonl` | about 5 min per writer (estimate) | Haiku safety check, cents |
| 36 | laptop | `python -m sim.s2_eval metrics --no-judge` (any subset with `--writers A S2e1 S2`): the code-only numbers on screen, no judge, no record | seconds | free |
| 37 | laptop | `python -m sim.s2_eval metrics --record --env-file backend/.env`: adds judge v2's connected rate (reported only, trust pending Exp 46), prints the call count and cost and asks first; saves `reports/metrics/s2_eval_metrics.json` (numbers, no text). Commit that file | about 1 min | about $0.0025 per writer (60 Haiku calls, estimate) |
| 38 | laptop | (no step: the writer is fixed to S2e1, your choice of 2026-12-04; `pick` is gone. Use `--s2 NAME` below only to vote on another writer) | none | free |
| 39 | laptop | (dropped, D-139: the votes are not run) `python -m sim.s2_eval bar --wins 10` (proposed 10 of 15, Exp 38's and 41's; **fix it before you vote**, it cannot change after) | seconds | free |
| 40 | laptop | (dropped, D-139: the votes are not run) `python -m sim.s2_eval vote` (15 blind pairs, S2e1 against A; 1, 2, t for a tie, q to stop; resumable) | about 10 min | free |
| 41 | laptop | (dropped, D-139: the votes are not run) `python -m sim.s2_eval score --record` (-> `reports/metrics/s2_eval.json`: wins, ties, whether the longer bit won, the chance of reaching the bar). Commit it, then re-run the Exp 44 notebook cells | seconds | free |
| 42 | laptop | **Exp 48 (D-135): prompt or SFT for connected bits.** `python -m sim.prompt_vs_sft write --writer qwen3:4b-instruct --env-file backend/.env`, `ollama stop qwen3:4b-instruct`, then the same with `--writer humor-qwen3-S2` (both prompts, 60 eval bits each); `draw` (freezes 120 threads from 30 prompts); `label` (blind y/n, resumable, q stops); `score --record` (-> `reports/metrics/prompt_vs_sft.json`) | about 15 min per writer; labels about 45 min | live safety check, cents |
| 43 | laptop | **S2e1D (D-137), step 1: S2e1's bits on S2's whole train split.** First make the model: `ollama create humor-qwen3-S2e1` must exist (row 27). Then `python -m sim.s2_data write --split train --writer humor-qwen3-S2e1 --env-file backend/.env` (all 2,200 bits, resumable, no `--n`; Ollama up with `OLLAMA_NUM_PARALLEL=3` and `OLLAMA_CONTEXT_LENGTH=8192`, no live show), then `topup` with the same flags. Bits go to `data/dpo-s2/bits/train-humor-qwen3-S2e1/` | about 5 to 7 h (estimate, can run overnight) | Haiku safety check, about $0.8 |
| 44 | laptop | `python -m sim.s2_data label --writer humor-qwen3-S2e1 --teach-root <main checkout>/data/dpo --env-file backend/.env` (resumable, prints the cost first, at most 4 workers). Haiku, both orders, consistent pairs only, as for B | 30 to 90 min | about $2.6 with caching (estimate) |
| 45 | laptop | `python -m sim.s2_data export --dpo-only --writer humor-qwen3-S2e1`: writes `data/dpo/train/dpo_S2e1.jsonl` (about 3,700 train pairs), `dpo_S2e1_val.jsonl` (about 400 pairs from 220 held-out bits) and `manifest_S2e1.json` (held-out bit ids, row counts, hardware share and opener-stem shares of the chosen first lines against S2's bars: reported, not a gate). Read the manifest before training; **tell Claude if the hardware share is over 15%** | seconds | none |
| 46 | laptop | Upload `dpo_S2e1.jsonl`, `dpo_S2e1_val.jsonl` and `manifest_S2e1.json` from `data/dpo/train/` through the OOD Files app (Go To... `/courses/CS5180.202710/students/<you>/humor-me/data/dpo/train/`); `scp` fails because the CLI cannot do the SSO login. On the cluster, `git fetch && git checkout feat/s2e1-dpo` so `dpo_B.sbatch` and `train_dpo.py` take `VAL` and `EPOCHS` | minutes | none |
| 47 | cluster | `R=data/dpo/train/runs; ADAPTER=$R/sft_S2_4ep/checkpoint-109 MERGED=$R/merged_S2e1 DATA=data/dpo/train/dpo_S2e1.jsonl VAL=data/dpo/train/dpo_S2e1_val.jsonl EPOCHS=3 OUT=$R/dpo_S2e1 sbatch --job-name=humor-dpo-S2e1 explorer/dpo_B.sbatch` (merges the S2e1 adapter into an fp16 base first, then DPO with B's hyperparameters; eval and a checkpoint at the end of every epoch, all kept). Cut by the time limit? Submit the same command again. Read the log for `[val]`, then the per-epoch eval lines | about 4.5 h (estimate: 90 min an epoch; B took 32 min for 1,484 pairs) | none |
| 48 | cluster | Download each checkpoint folder's `trainer_state.json` (the last checkpoint's holds every epoch's eval) as `trainer_state_S2e1D.json` into `data/dpo/train/runs/` on the laptop, then `python -m sim.train_runs --record` (adds `S2e1D` to `reports/metrics/train_runs.json`: per epoch, train and validation loss, reward accuracy and margins, chosen and rejected reward, `logps/chosen` and `logps/rejected`, and the pick) and commit it. The pick rule (D-137): lowest validation loss, a tie within 0.01 goes to the earlier epoch, a falling chosen reward moves it earlier. The curve picks the epoch; the vote decides adoption | minutes | none |
| 49 | cluster | Merge only the picked checkpoint: `WRITER=S2e1D ADAPTER=data/dpo/train/runs/dpo_S2e1/checkpoint-<N of the picked epoch> BASE=data/dpo/train/runs/merged_S2e1 sbatch explorer/merge_gguf.sbatch` (BASE is the merged S2e1, not the stock model: the DPO adapter sits on it) | about 20 min | none |
| 50 | laptop | Download `humor-qwen3-S2e1D-Q4_K_M.gguf` to `data/dpo/train/gguf/`, compare the sha256, `python -m sim.dpo_pairs modelfile --base data/dpo/train/gguf/Modelfile.base --gguf data/dpo/train/gguf/humor-qwen3-S2e1D-Q4_K_M.gguf --out data/dpo/train/gguf/Modelfile.S2e1D`, then `cd data/dpo/train/gguf && ollama create humor-qwen3-S2e1D -f Modelfile.S2e1D` | minutes | none |
| 51 | laptop | **Eval (a later PR, after #105's re-point lands; its commands are not here yet):** 60 bits per writer on S2's 60 eval prompts for S2e1D and S2e1, 15 blind votes S2e1D against S2e1, **bar 10 of 15 fixed before any vote**, opener repeats and safety pass paired against S2e1. Met: DPO helped on the varied base. Not met: not shown | writing about 15 min each, votes 1.5 h | Haiku safety check, a few cents |
| 52 | - | **Deadline:** S2e1D goes into the demo only if its vote is done by **Dec 7**. Rows 43 to 47 take about 11 to 14 h together before any vote, so start row 43 as soon as `humor-qwen3-S2e1` is in Ollama. Otherwise it is a report result | - | - |
| 53 | laptop | **Exp 49 (D-139), step 1: bits for every writer, no votes.** After the overnight write finishes, one writer at a time (`ollama stop` the last): `python -m sim.s2_eval write --writer qwen3:4b-instruct --env-file backend/.env`, then `--writer humor-qwen3-B`, then `--writer humor-qwen3-C`. S2e1, S2, S2e4 and S come from row 35; S2e1D and S2-with-one-epoch-then-DPO (D-137's DPO epochs 1 and 2, D-139 addendum) come with D-137 and may be missing; write each with `--writer humor-qwen3-S2e1D` and `--writer humor-qwen3-S2-with-one-epoch-then-DPO` | about 10 min each | Haiku safety check, cents |
| 54 | laptop | `python -m sim.s2_eval metrics --record --env-file backend/.env` (every writer with bits, paired against A; the judge step asks first, cents). Commit `reports/metrics/s2_eval_metrics.json` | about 1 min | about $0.01 |
| 55 | laptop | `python -m sim.writer_tourney judge --model opus --env-file backend/.env` prints the calls and cost and spends nothing; then the same with `--yes` (about 720 calls, resumable, cached, 4 at once) | about 1 h | **Opus about $5.5 (estimate from Exp 37's $0.91 for 120 calls)** |
| 56 | laptop | `python -m sim.writer_tourney score --record` (-> `reports/metrics/writer_tourney.json`, counts only). Optional: `judge --model haiku --yes` then `score --model haiku --record` (circular, labelled so) | minutes | Haiku about $0.1 |
| 57 | laptop | **Informal blind vote, reported only:** `python -m sim.s2_eval plan --a B --b S2e1 --n 10`, `vote --a B --b S2e1 --n 10` (1, 2, t, q; resumable), `score --a B --b S2e1 --n 10` (wins, ties, Wilson interval, and how many of your pairs Opus agrees with, once row 55 has run). No bar | about 30 min | free |
| 58 | laptop | **Exp 41 without votes (D-126, D-139):** `python -m sim.sft_eval judge --model opus --env-file backend/.env` (about $2; also `--model haiku`, circular), then `python -m sim.sft_eval score --record`. Then `python scripts/run_notebook.py notebooks/decisions-model.ipynb` and `notebooks/decision-plot.ipynb`, and commit the records | 30 min | Opus about $2 |
| 59 | laptop | **Exp 50 (D-141): round robin of 8 writers, step 1.** `ENV=/d/vs-code-workspace/humor-me/backend/.env; python -m sim.writer_elo judge --env-file $ENV` prints the calls and cost per pairing and spends nothing (expect about 1,260 calls; the 7 S2e1 pairings are 0, Exp 49's answers); then the same with `--yes` (resumable, cached, 4 at once) | about 1 h | **Opus about $9.5 (estimate from Exp 37's $0.91 for 120 calls)** |
| 60 | laptop | `python -m sim.writer_elo score --record` (-> `reports/metrics/writer_elo.json`, numbers only). Then `python scripts/run_notebook.py notebooks/decisions-model.ipynb` and `notebooks/decision-plot.ipynb`, and commit the record and the chart | minutes | free |

An interrupted Slurm job: submit the same command again (training resumes from the last checkpoint, saved every 25 steps, and a job saves
and stops itself at 7.5 h). **NaN in the log.** A `grad_norm` of nan or inf on the first 1 to 3 steps (and after a resume) with a finite loss is normal: the fp16 loss scaler starts too high, skips that step and halves itself (`[scaler] step N skipped ... loss scale now ...`). Training goes on. A real failure stops the run with exit code 3 and a `[stop]` line: a NaN loss (at once), or 5 skipped steps in a row (`fp16 unstable, rerun with DTYPE=fp32`). Then rerun with `DTYPE=fp32` (`DTYPE=fp32 sbatch explorer/dpo_B.sbatch`, also works for the smoke): plain fp32, about 20 GB, several times slower. If fp32 stops too, lower `LR=` (`LR=5e-6`). The loader may also print "incorrect regex pattern ... fix_mistral_regex" for a merged folder: a transformers 4.57 false alarm for Qwen; the jobs load the tokenizer from the base model and the smoke checks the ids.
If the reward accuracy stays at 0.5 after a few dozen steps, raise it. Outputs live under `data/dpo/train/runs/` on the cluster.

## Storage: what survives where

Each job lands on **whatever node is free**: never assume the same machine twice. Everything that
must survive lives on the shared filesystems, which every node mounts:

| Location | Survives | Notes |
|---|---|---|
| `/courses/CS5180.<term>/students/$USER` | Across jobs, **until final grades** | Ours: repo, venv, `HF_HOME` model cache, `modes.jsonl` |
| `/home/$USER` | Permanent | 75 GB: too small for model weights |
| `/scratch/$USER` | **Purged monthly**, no backup | Not used |
| `/projects` | Permanent | Needs a research-group allocation; not available to course accounts |
| node-local `/tmp` | **Gone when the job ends** | Smoke-test output only |

No S3-style object storage. The permanent copy is the laptop + git: copy `modes.jsonl` back after
every run (ids and labels only, so it can be committed).

After the run, copy `modes.jsonl` back to the laptop, then spot-check 100 labels by hand
before the sim uses them: hand labels in `data/labels/rjokes_hand_check.csv`, agreement from
`python explorer/hand_check.py` (notebook Exp 9).
