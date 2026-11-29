# Build and run

How to set up the project and run a show, simulated or live. The short version is in the
[README](../README.md#run-a-show).

## 0. Setup

Follow [README: Setup](../README.md#setup): the root venv, the backend venv (Python 3.12) and the frontend.

You need an NVIDIA GPU (built and tested on an 8 GB RTX 4060 laptop; the writer must fit fully on the GPU, or the
show refuses to start; the voice runs on the CPU), [Ollama](https://ollama.com), and an Anthropic API key for the
safety check (about $0.003 a show). Commands are for Git Bash from the repo root.

## 1. Configure the backend (once)

In `backend/.env` (copied from `backend/sample.env`):

| Setting | Value | Why |
|---|---|---|
| `JOKE_SOURCE` | `llm` | The default `bank` plays only the hand-written jokes |
| `ANTHROPIC_API_KEY` | your key | Every bit is safety-checked by Claude Haiku; without it, bits fall back to the bank |
| `JOKE_WRITER_MODEL` | `qwen3:4b-instruct`, or `humor-qwen3-B` if you have the trained model | Which local model writes the jokes; the setup form can change it per show |

Leave the rest at their defaults. Tonight's context (market move, news) is on by default and also uses the key.

## 2. Get a writer model (once)

```sh
ollama pull qwen3:4b-instruct          # the base writer, available to anyone
# Trained writers B and C, only if you have their GGUF files in data/dpo/train/gguf/ (not in the repo):
(cd data/dpo/train/gguf && ollama create humor-qwen3-B -f Modelfile.B && ollama create humor-qwen3-C -f Modelfile.C)
```

## 3. Start Ollama (terminal 1)

Quit the Ollama tray app first: it serves at a 32k context and the writer no longer
fits the GPU.

```sh
OLLAMA_NUM_PARALLEL=3 OLLAMA_CONTEXT_LENGTH=8192 ollama serve    # 3 slots: each bit is 3 calls at once
```

## 4. Start the backend (terminal 2)

Check http://localhost:8000/health answers.

```sh
cd backend && .venv/Scripts/python -m uvicorn app.main:app --port 8000 --env-file .env
```

## 5. Start the operator screen (terminal 3)

Then open http://localhost:3000.

```sh
cd frontend && npm run dev
```

## 6. Set up the show

In the form, set the venue, energy and age group (teens get a stricter safety filter), the writer, and
approve or untick tonight's news summaries. Pick the room:

- **Simulated:** a simulated audience reacts by itself. Nothing to press; good for a first run or a demo without a crowd.
- **Live:** you press a key after each joke. Needs `backend/app/blocklist.local.txt` (your own slur list, gitignored),
  or the live room refuses to start. Tick the consent box only if the room was told the show is recorded and agreed;
  then the room audio is saved too.

## 7. During a live show

Press one key per joke while "React now" shows. That key is the reward the director learns from.

| Key | The room |
|---|---|
| `W` | Most of the room laughed, sustained |
| `K` | A clear laugh from a good part of the room, or applause |
| `Space` | A few chuckles, or a groan |
| `D` | Nothing, it fell flat |

`P` pauses and resumes (the joke playing when you pause loses its label, so pause only when you must).

## 8. After the show

Rate the set 1 to 5 (keys 1 to 5) or Skip. The rating is reported, never trained on. The show
log is in `data/sessions/<id>.jsonl` (gitignored; never commit it). Add the show to the show ledger:

```sh
.venv/Scripts/python -m sim.show_ledger --record
```

The next show's director relearns from every saved log when it starts.

## If something goes wrong

| Symptom | Fix |
|---|---|
| The show won't start: the model is not fully on the GPU | Quit the tray app, stop other models (`ollama ps`, `ollama stop <name>`), restart step 3 |
| Every bit is a hand-written bank joke | `JOKE_SOURCE=llm` missing, or no `ANTHROPIC_API_KEY`, or Ollama not running |
| Long waits before each bit | `OLLAMA_NUM_PARALLEL` is below 3, so the 3 calls queue |
| Live room refuses to start | Create `backend/app/blocklist.local.txt` |
| No audio recorded | Consent box not ticked, or the mic was blocked; use a wired mic and turn off its audio enhancements ([backend/README.md](../backend/README.md)) |
