# humor-me

A voice-only stand-up comedy robot that learns which comedic style works in which room.
Before each bit (5 jokes on one premise) a **director**, a contextual bandit (LinUCB), picks one of six
modes, such as Neurotic or Cynic. A small writer model, fine-tuned with SFT and then DPO, writes the bit.
A safety filter checks it, a local voice speaks it, and the operator presses a key for how hard each joke
landed. That key press is the reward, and the director carries what it learns from show to show.
RL course final project (demo Dec 8, 2026; presentation and report Dec 14).

**Final report:** [Reading the Room: A Robot Comedian That Learns Its Audience, and the Limits of AI-Judged Humor](docs/report.md)

| | |
|---|---|
| **Report** | [docs/report.md](docs/report.md): the problem, methods, results, limitations and every design decision (Appendix A) |
| **Director (simulation)** | LinUCB gets 97% of the laughs of a director that knows the room's taste, and 18% more than always performing as Neurotic, the mode an AI judge rates funniest (Exp 4); it holds under a human-derived taste too (Exp 13) |
| **Trained writer** | Writer B (SFT, then DPO) beat the untrained base on 11 of 15 blind votes (Exp 38) |
| **Safety** | Word rules, then a Claude Haiku check on every bit; caught 29 of 30 fresh offensive lines (Exp 19) |
| **Live show** | Runs end to end: operator screen, writer, safety, voice, keys, logs; the next bit is written while the current one plays (Exp 22, Exp 31) |
| **Not built yet** | A laugh detector that hears the room; today the operator's keys are the reward |
| **Evidence** | Every decision: [docs/decisions.md](docs/decisions.md); every experiment, re-runnable: [notebooks/decisions.ipynb](notebooks/decisions.ipynb); charts: [notebooks/decision-plot.ipynb](notebooks/decision-plot.ipynb) |

Stand-up transcripts are used **only** to learn structure, never as text the model imitates.

![The operator screen mid-show in audience mode: a full-width lilac-to-blue wave of the robot's voice, a pause icon, the Where / Mood / Ages strip and four named reaction buttons (Big laugh, Laugh, Chuckle, Silence); no joke text](reports/figures/operator-ui.png)

*The operator screen during a simulated show: the robot's voice as the wave, its line as a subtitle, and the keys the operator presses for the room's reaction.*

- Design and decisions: [docs/](docs/README.md)
- Agent instructions (rules that must not be broken): [CLAUDE.md](CLAUDE.md)

## Repository map

| Folder | What it is | Status | Details |
|---|---|---|---|
| [`pipeline/`](pipeline/README.md) | Transcript PDFs → beats/bits/sets (paused); rJokes prep | S0–S6 built, paused; R1 built | [README](pipeline/README.md) · [wiki](pipeline/wiki/README.md) |
| [`data/`](data/README.md) | Corpus (local only) + committed config: lexicon, body trims | Active | [README](data/README.md) |
| [`backend/`](backend/README.md) | FastAPI server: show loop, director, writer calls (Ollama), safety filter, voice, consented room recording, websocket to the UI | Built | [README](backend/README.md) |
| [`sim/`](sim/README.md) | Simulated audience, director policies and every experiment (`run()` functions, cached) | Built | [README](sim/README.md) |
| [`frontend/`](frontend/README.md) | Next.js operator screen: voice wave, subtitle, reaction keys, consent box | Built | [README](frontend/README.md) |
| [`scripts/`](scripts/README.md) | One-off tools: paper PDF → markdown, LLM latency probe | Active | [README](scripts/README.md) |
| [`docs/`](docs/README.md) | Design, roadmap, data sources, pipeline spec, decision log | Active | [README](docs/README.md) · [wiki](docs/wiki/README.md) |
| [`notebooks/`](notebooks/decisions.ipynb) | **Decision notebooks**: `decisions.ipynb` indexes every decision; `decisions-data`, `decisions-director`, `decisions-live` and `decisions-model` re-run the experiments behind them, with claim checks | Active | [decisions.ipynb](notebooks/decisions.ipynb) |
| [`explorer/`](explorer/README.md) | GPU batch jobs on Northeastern's Explorer cluster | rJokes labels (90k); writer training (SFT, DPO) | [README](explorer/README.md) |
| [`references/`](references/md/README.md) | Reference papers (local only) and their markdown conversions | Local | [README](references/md/README.md) |

## How the pieces depend on each other

```mermaid
%%{init: {"theme": "default"}}%%
flowchart LR
    subgraph BROWSER["Browser"]
        UI["Operator screen<br/>setup, reaction keys,<br/>waveform, consent + mic"]
    end

    subgraph LAPTOP["Laptop backend"]
        LOOP["Show loop"]
        DIR["Director<br/>LinUCB picks a mode"]
        WRITE["Writer<br/>3 threads per bit"]
        SAFE["Safety filter"]
        TTS["Voice (Kokoro)"]
        LOGS[("Logs + room audio")]
    end

    subgraph MODELS["Models"]
        OLLAMA["Trained writer<br/>(Ollama, local GPU)"]
        HAIKU["Claude Haiku<br/>safety check"]
    end

    subgraph OFFLINE["Offline"]
        SIM["Simulated audience<br/>+ experiments"]
        TRAIN["SFT then DPO<br/>(Explorer HPC)"]
    end

    DETECT["Laugh detector<br/>(future work)"]

    UI <-->|"websocket"| LOOP
    LOOP -->|"bit rating = reward"| DIR
    DIR -->|"mode"| WRITE
    WRITE <--> OLLAMA
    WRITE --> SAFE
    SAFE <--> HAIKU
    SAFE -->|"safe bit"| LOOP
    LOOP --> TTS
    LOOP --> LOGS
    LOGS -->|"relearn each show"| DIR
    SIM -.->|"chose LinUCB"| DIR
    TRAIN -->|"model"| OLLAMA
    LOGS -.-> DETECT
    DETECT -.->|"reward"| DIR

    classDef ui fill:#fbdce8,stroke:#ad1457,color:#000
    classDef rl fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef model fill:#e8dcf8,stroke:#6a1b9a,color:#000
    classDef infra fill:#d6e9fb,stroke:#1565c0,color:#000
    classDef data fill:#fff4c2,stroke:#b8860b,color:#000
    classDef api fill:#ffe0c2,stroke:#e65100,color:#000
    classDef future fill:#f5f5f5,stroke:#757575,color:#000,stroke-dasharray: 5 5
    class UI ui
    class DIR,SIM rl
    class WRITE,OLLAMA,TRAIN model
    class LOOP,SAFE,TTS infra
    class LOGS data
    class HAIKU api
    class DETECT future
    style BROWSER fill:#fffafc,stroke:#ad1457
    style LAPTOP fill:#f7fbff,stroke:#1565c0
    style MODELS fill:#fbf8ff,stroke:#6a1b9a
    style OFFLINE fill:#f8fff9,stroke:#2e7d32
```

Source: [architecture.mmd](docs/figures/architecture.mmd). Picture: [architecture.png](docs/figures/architecture.png).

The two learning loops on their own: the live loop updates the director from the operator's rating of each bit, and
the offline training loop turns Claude Haiku's pairwise preferences into a new writer. Adapted from a diagram by
Tingyu Zhang. Source: [pipeline-loops.mmd](docs/figures/pipeline-loops.mmd). Picture:
[pipeline-loops.png](docs/figures/pipeline-loops.png).

Build order: **setup → offline data (rJokes labels, simulated audience) → director and writer
experiments → backend + frontend (live)**. The backend and frontend can be built in parallel
with the offline work. The dashed boxes are future work.

## Setup

Prerequisites: Python 3.14 for the root (tooling) venv, **Python 3.12 for the backend venv** (Kokoro needs it; see `backend/README.md`), Node 24+,
npm, Git. Commands below use Git Bash on Windows; on macOS/Linux replace
`.venv/Scripts/python` with `.venv/bin/python`.

There are **two Python environments** on purpose: the pipeline needs PDF tooling, the
backend needs a web server, and keeping them apart stops dependency conflicts.

```sh
# 1. Tooling env (pipeline + scripts) at the repo root
py -3.14 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt

# 2. Backend env: Python 3.12, plus spaCy's English model (steps and why in backend/README.md)
cd backend
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
cp sample.env .env          # then fill in ANTHROPIC_API_KEY (safety check); the writer runs on Ollama
cd ..

# 3. Frontend
cd frontend && npm install && cd ..
```

## Running things

### Build the transcript dataset (paused)

Run from the repo root with the tooling env. Each stage reads the previous stage's output.

| Step | Command | Reads | Writes | Notes |
|---|---|---|---|---|
| 0 | Download PDFs into `data/raw/` | | `data/raw/*.pdf` | Manual. Local only, never committed. |
| 1 | `.venv/Scripts/python -m pipeline.ingest --suggest` | PDFs | appends to `data/body_overrides.yaml` | **Only when you add new PDFs.** Review the proposed counts. |
| 2 | `.venv/Scripts/python -m pipeline.ingest` | PDFs + overrides | `data/interim/*.body.txt`, `*.meta.json` | Stops if a set has no override entry. |
| 3 | `.venv/Scripts/python -m pipeline.markers` | `*.body.txt` + `data/markers.yaml` | `*.clean.txt`, `*.events.jsonl`, updates `*.meta.json` | Stops on unmapped reaction strings → run with `--draft`, review, add to lexicon. |
| 4 | `.venv/Scripts/python -m pipeline.beats` | clean text + events + `datasets.json` | `data/processed/<dataset>/beats.jsonl`, `*.labeled.txt` | S3. Check `labeled.txt` by eye. |
| 5 | `.venv/Scripts/python -m pipeline.bits <set_id>` (or `--all`) | `lines.jsonl` + `backend/.env` | `data/processed/<dataset>/bits.jsonl` | S4+S5 in one Gemini call per set; output validated, cached. Needs `TRANSCRIPT_PIPELINE_MODEL` + key. |
| 6 | `.venv/Scripts/python -m pipeline.validate` | `bits.jsonl` + hand labels | `data/processed/eval_bits.json` | S6: needs `data/labels/<set>.yaml` from `pipeline.labels` |

Tests (synthetic data only, never reads the corpus): `.venv/Scripts/python -m pytest tests -q`

Rerun from scratch at any time: delete `data/interim/` and `data/processed/`, then run
steps 2 → 3. Everything there is regenerated; `data/raw/` and the two YAML files are inputs.

### Run the simulation experiments

The simulated audience and the director policies live in `sim/` ([README](sim/README.md)). Every experiment is a
cached `run()` function; the decision notebooks re-run them all and check each claim:

```sh
.venv/Scripts/python scripts/run_notebook.py      # all decision notebooks, then the charts; exits 1 if a check fails
.venv/Scripts/python -m sim.evaluate_policies     # e.g. compare every director across a 300-show career
```

### Run a show

```sh
OLLAMA_NUM_PARALLEL=3 OLLAMA_CONTEXT_LENGTH=8192 ollama serve                    # terminal 1 (quit the tray app first)
cd backend && .venv/Scripts/python -m uvicorn app.main:app --port 8000 --env-file .env   # terminal 2
cd frontend && npm run dev                                                         # terminal 3, then open http://localhost:3000
```

Before the first show set `JOKE_SOURCE=llm` and `ANTHROPIC_API_KEY` in `backend/.env` and pull a writer
(`ollama pull qwen3:4b-instruct`). The full step-by-step guide (settings, simulated vs live rooms, reaction keys, rating,
troubleshooting) is in [docs/build-and-run.md](docs/build-and-run.md).

## Data and copyright rules

- Transcripts are fan transcriptions of copyrighted specials. They stay in `data/raw/` and
  `data/interim/`, which are gitignored. Only code, the marker lexicon and trim counts are
  committed. See [docs/data-sources.md](docs/data-sources.md).
- The generator is never trained on transcript text; a memorization guard rejects generated
  lines that overlap transcript n-grams.
- Reference papers stay local; `references/md/README.md` says how to regenerate them.

## Acknowledgements

- Joke statistics from the rJokes dataset (Weller and Seppi, 2020); used for mode statistics only, never as joke text.
- Stand-up transcripts from Scraps from the Loft, used locally with the site's permission to study structure; not
  redistributed.
- GPU time on Northeastern Research Computing's Explorer cluster.
- Methods from HumorGen (comedic personas), DPO (Rafailov et al., 2023) and LinUCB (Li et al., 2010).
- Code and docs were written with the AI (Claude, Anthropic); the author made every design decision.
