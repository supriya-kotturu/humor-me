# Design

This is the design as built today. What is planned is in "Future work" at the end. Evidence for each choice is in
[decisions.md](decisions.md) (D-xx) and [metrics.md](metrics.md); current state is in [status.md](status.md).

## Goal

A voice-only robot that performs stand-up for the room in front of it. It picks a comedy style per bit, writes the
material, checks it for safety, speaks it, and learns from how the room reacted. Research first; the live show is the
vehicle. The demo has no banter or roasts (D-45).

## Architecture

The simple picture is [figures/architecture.png](figures/architecture.png) (source: `figures/architecture.mmd`). This
one shows the show loop. A show is 8 bits of 5 jokes each (D-28).

```mermaid
%%{init: {"theme": "default"}}%%
flowchart LR
    subgraph Browser["Browser: operator screen"]
        UI["Setup form, consent box,<br/>reaction keys, waveform"]
        MIC["Microphone<br/>(only if consent ticked)"]
    end

    subgraph Backend["Laptop backend: one show at a time"]
        LOOP["Show loop<br/>bridge lines fill the waits"]
        DIR["Director<br/>LinUCB + 20% random"]
        GEN["Writer<br/>3 threads per bit"]
        SAFE["Safety<br/>rules, then Haiku,<br/>fails closed"]
        TTS["Voice<br/>Kokoro on CPU"]
        TON["Tonight's context<br/>operator-approved"]
        BANK["Joke bank<br/>+ cached bits"]
    end

    subgraph Models["Models"]
        OLL["Trained writer<br/>(Ollama, laptop GPU)"]
        HAI["Claude Haiku<br/>safety check"]
    end

    subgraph Disk["data/sessions (gitignored)"]
        LOG[("Show log<br/>one JSONL per show")]
        WAV[("Room audio<br/>WAV on the show clock")]
    end

    UI -->|"setup, approvals, keys 0 to 3"| LOOP
    MIC -->|"audio frames"| WAV
    LOOP -->|"bit context"| DIR
    DIR -->|"mode"| LOOP
    LOOP -->|"mode, bit"| GEN
    TON -->|"context"| GEN
    GEN <--> OLL
    GEN -->|"threads"| SAFE
    SAFE <--> HAI
    SAFE -->|"safe bit"| LOOP
    BANK -->|"fallback, openers"| LOOP
    LOOP --> TTS
    TTS -->|"line + audio"| UI
    LOOP -->|"every row"| LOG
    LOG -->|"relearn at show start"| DIR

    classDef ui fill:#fbdce8,stroke:#ad1457,color:#000
    classDef rl fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef model fill:#e8dcf8,stroke:#6a1b9a,color:#000
    classDef infra fill:#d6e9fb,stroke:#1565c0,color:#000
    classDef data fill:#fff4c2,stroke:#b8860b,color:#000
    classDef stop fill:#f8d7d7,stroke:#c62828,color:#000
    class UI,MIC ui
    class DIR rl
    class GEN,OLL model
    class LOOP,TTS,TON infra
    class LOG,WAV,BANK data
    class SAFE,HAI stop
```

Invariants this keeps: audio only (no face or video), every row needed to replay a show is in the log, the mode never
reaches the browser (D-81), and a rating is the reported outcome, never a training reward.

### Learning timescales

| Timescale | Mechanism | Updates |
|---|---|---|
| Within a show (minutes) | Director chooses a mode per bit from the operator's keys | Bandit estimates, rebuilt from all logs at show start (D-56) |
| Before the demo (offline) | SFT then DPO on the writer, trained on Explorer (D-52, D-123, D-124) | Model weights |

No gradient updates happen during a live show.

## The director

The director picks one of six modes for each bit (D-25), not for each joke. A comedian commits to an angle, and five
jokes give a steadier signal than one. The modes are Neurotic, Cynic, Observer, Wordsmith, Optimist and Absurdist. They
are modes of one fixed identity, a self-aware, slightly anxious robot (D-03).

- **Algorithm:** LinUCB with a uniform prior (D-26). It lost the fewest laughs in simulation, also under human taste (D-42).
- **Context:** the operator sets `venue`, `energy` and `age` before the show (D-08). Audio can't tell age.
- **Exploration:** 20% of bits get a random mode, and the probability is logged so other directors can be tested on the
  logs later (D-58, D-67, D-68).
- **Memory:** at show start the director relearns from all saved logs by replay (D-56). A paused or cut-short show still
  teaches it from its finished bits (D-90).
- **Tried, not adopted:** tonight's results as extra inputs (A, D-29), a per-show correction (B, D-30) and a planner
  with in-show exploration and fatigue (C1, an MDP, D-47 to D-50). LinUCB stays.
- **Teens** always get a stricter safety filter (D-09). It is a hard rule, not a bandit choice.

The room's preferences in the simulator (`sim/audience.yaml`) are made up. The simulator tests whether the algorithm
adapts, not whether the jokes are funny.

## The writer

For each bit the writer makes three parallel calls on the same prompt. Each returns one connected thread of 5 jokes
(D-110, D-111, D-76). One DPO example is then one request plus the five jokes the room hears.

- **Model:** `humor-qwen3-B`, trained with SFT then DPO, is the default. The operator picks the writer per show (D-127).
  It beat the untrained base in a blind vote (D-123, D-124). It runs on Ollama on the laptop GPU, and a show won't start
  unless the model sits fully on the GPU (D-97, D-109).
- **Tonight's context:** an optional operator line, the market's last move, and news gists the operator approves
  before the show (D-119, D-120). Death, disaster, crime and war are dropped.
- **Next-bit guess:** after joke 3 the show guesses the next mode and writes that bit while jokes 4 and 5 play. The
  director still decides at the bit's end, so rewards don't change (D-115).
- **Waits:** pre-rendered bridge lines play while a bit is written and checked (D-74, D-112). Each bit logs where its
  time went (D-113).
- **Fallback:** a hand-checked joke bank backs up a failed call or a rejected bit (D-74, D-75). Earlier live bits are
  cached and open later shows so the room never hears long silence (D-91).

## Safety

Every bit goes through two steps, and nothing is spoken without passing both (D-63 to D-73):

1. **Rules:** word and pattern rules. No appearance, bodies or protected attributes, no named people, and stricter rules
   for teens (no alcohol, drugs or sexual content).
2. **Claude Haiku**, thinking off, one call per bit (D-100). If the check still fails or times out after its retries, or
   can't confirm a line, the line is blocked (fails closed, D-70, D-88).

Bank jokes use the rules only, so they work when the AI service is down (D-75). Roast and banter replies are not part of
the demo (D-45).

## Reward design

| Signal | Granularity | Role |
|---|---|---|
| Operator's key press, 0 to 3 | Per joke | **Training reward** (D-57) |
| Bit reward = mean labelled level / 3, needs at least 3 of 5 labels | Per bit | What the director learns from (`backend/app/reward.py`) |
| End-of-show rating, 1 to 5 | Per show | **Reported outcome**; never a training reward (D-02, D-83) |

Raw laugh counts are not the reward: they are gameable by joke spam and confounded by room size. A joke that was
playing when a pause hit is left out (D-92). Expect noise: HumorGen reports 31.7% inter-annotator agreement.

## Research hypothesis

H1: adapting the mode to the room's reactions (contextual bandit) yields higher rewards and show ratings than (a) the
best fixed mode (Neurotic, per HumorGen) and (b) a random mode per bit.

| Condition | Purpose |
|---|---|
| Plain LLM "be funny" | Floor |
| Fixed Neurotic | Strong static baseline |
| Random mode | Controls for variety |
| **Contextual bandit** | Method |

In the simulator LinUCB reaches 97% of the oracle (Exp 4) and about 95% of the true best (Exp 16). Within a show it
reads rooms, not a room turning (Exp 5, Exp 6). The live comparison needs more shows than the demo will have. Show ratings are in the show ledger (D-116).

H2 (future): a reward model trained on logged laughs and votes beats the AI judge at predicting audience response.

## Audio and consent

The only audio kept is the room's, and only when the operator ticks "The room was told this show is recorded and
agreed" before the show (D-59, D-79). Without the tick no audio is accepted and no file is created.

- **Capture:** the microphone track's frames (Chrome), with echo cancellation, noise suppression and auto gain off,
  because they would erase laughter. Audio is mono, 16 kHz.
- **Transport:** binary 256 ms frames on the show's websocket; control messages are text frames. A mic that fails or stays
  silent for 15 s means the show runs unrecorded.
- **Show clock:** frames carry capture-clock timestamps. Gaps are filled with silence, so the WAV sample index equals
  time since the first frame whatever the CPU does (see the dev-log; an AudioWorklet missed deadlines while Kokoro ran).
- **File:** `data/sessions/<session>.wav` beside `<session>.jsonl`, gitignored. A crash leaves a file any reader opens.
- **Alignment:** `show_start.audio.start_at` is the first sample's time, so a line's place in the WAV is
  `audio_start_at - start_at`. Jitter and drift passed, a steady 0.24 s delay is harmless (D-80, Exp 21).

Room setup for a show (no Bluetooth, mic enhancements off) is in [backend/README.md](../backend/README.md).

## Future work

Not built; none of it is needed for the demo.

- **Laugh detector:** a voice-activity and laughter model on the recorded audio, first as shadow labels beside the
  operator's keys, then as the reward (D-59, D-60). Today the audio is only captured.
- **Laugh-aware turn-taking:** wait out a laugh, cut in on silence, instead of fixed timing. Needs the detector.
- **Reward model and DPO on show logs:** train on logged laughs and votes, once there are about 30 shows (D-61).
- **Callbacks (C2):** plant a hook early and pay it off in a later bit. The payoff is delayed, so it needs a planner
  rather than a bandit (D-17, D-46).
- **Banter and roasts:** the robot takes a roast with concede-and-escalate (invariant 4). Cut from the demo (D-45).
- **Camera snapshot:** one optional scene snapshot at session start, turned into text and discarded. Not built.
