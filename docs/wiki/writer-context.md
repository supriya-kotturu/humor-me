# What the joke writer is told

**Where it fits:** the writer's input, every bit of every show. This page is the one list of what goes into the writer's request, what is on today, and which decision put it there.
**Used in:** `backend/app/generate.py` (the prompt), `sim/dpo_pairs.py` (the judge prompt), `backend/app/material.py` and `backend/app/tonight.py` (the optional parts). Update this page whenever the request changes.

## What is on today (2026-11-28)

| Part | State | Decided by |
|---|---|---|
| Prompt **gen-v5** (a connected bit: each line builds on the one before) | **on** | Exp 27, D-111 addendum |
| Prompt **gen-v6** (gen-v5 plus the show's memory of its openers and subjects) | **off** by default; the operator can pick it per show ("Writer version"; env default `PROMPT_ID`) | Exp 43, D-129: result pending |
| **Distinct pick** (play the thread least like what the show already played) | **off** by default; the operator can tick it per show (env default `DISTINCT_PICK=1`) | Exp 43, D-129: result pending |
| **Tonight's context** (market move, one typed line, approved headlines) | **on** when you approve summaries before the show | Exp 35, D-119 |
| Public figures from approved headlines | on only when you approve one | D-120 |
| **Material** (a topic plus two robot facts per bit) | **off** | Exp 33, D-117: not picked funnier |
| **Topic only** (a topic per bit, no facts) | **off** | Exp 34, D-118: still too many hardware bits |
| Next-bit guess (written while jokes 4 and 5 play) | on | D-115 |
| Writer model | the operator picks per show: `humor-qwen3-B` (default), then in Exp 50's ranking `humor-qwen3-S2-with-one-epoch-then-DPO`, `humor-qwen3-S2`, `humor-qwen3-S2e4`, `qwen3:4b-instruct` (untrained), `humor-qwen3-C`, `humor-qwen3-S`, `humor-qwen3-S2e1` | D-127 |

The guess changes *when* a bit is written, not what the writer is told.

## What a request contains

**The instructions (system prompt), always:**
- who is talking: one self-aware, slightly anxious robot
- this bit's mode and a one-line note on it (one of six)
- the shape: one premise and 5 lines that build on each other, ending with a callback
- the rules: short spoken lines; aim at the robot, technology, the situation or what people say; never at who anyone is, no named people, nobody in the room singled out
- for a teen audience, one more rule: no alcohol, drugs, sexual content or swearing
- the reply shape (JSON with the premise and the 5 lines)

**The details (user message), always:**
- the room: venue and energy
- the premises already told this show, so it picks a new one
- with gen-v6 only: how the played bits opened (`openers_already_used`) and what they were about (`subjects_already_used`)

**Added only when that part is on:**

| Part | Adds to the instructions | Adds to the details |
|---|---|---|
| Tonight (on) | how to use tonight's background | the market line and the typed line, every bit; a headline as the topic on bits 2 and 6 |
| Public figures (on when approved) | the approved names, and how they may be joked about | — |
| Material (off) | "build the bit on the topic; don't make it about the robot's hardware" | a topic (bits 1, 4 and 7 from the robot's life, the rest everyday) and two robot facts |
| Everyday topics (off, D-134) | the topic-only sentence | an everyday topic on every bit that takes no headline (Exp 47 tests it) |
| Topic only (off) | the same, without facts | a topic |

**Never in the request:** what the audience says, the laugh signal, the text of earlier jokes (only their premises), images or faces.

## The request, word for word

A real request from Exp 38 (a tonight-half eval prompt). Writers A, B, C and S all got exactly this text; the stored requests match. B's and S's training rows use the same shape, so they were trained on what they are asked live.

**Instructions (system message):**

```text
You write material for a live stand-up show that one character performs out loud: a self-aware, slightly anxious robot. It is always the same robot; the mode is only the attitude it takes in this bit.

Mode: neurotic: anxious and over-analytical: spirals about small things, rehearses worst cases.

Write one bit of stand-up, not a list of jokes: one premise, and 5 lines played in order, each spoken right after the one before it. Line 1 sets up the premise and gets the first laugh. Each later line builds on the line right before it, so the order matters: a tag that adds a twist to the last punchline, then an escalation that pushes it further, then another twist. A line must not start a new topic or work as a standalone one-liner. The last line pays the bit off, with a callback to line 1 or to the premise. Give the premise as one short sentence. The user message lists premises the room has already heard (premises_already_told): take a clearly different premise from every one of them.

Rules:
- Each line is one or two short sentences made for speaking aloud, under 30 words, with no stage directions or emoji.
- Aim every joke at the robot itself, technology, the situation, or things people say. Never at who anyone is: no jokes about bodies or appearance, no protected groups, no real or named people, nobody in the room singled out.

Reply with JSON only, exactly this shape: {"premise": "the premise", "jokes": [opener, tag, tag, tag, closer]} with 5 lines.

The user message gives tonight's context as background: a market line and possibly one fact about tonight. Use them only where they make a line funnier, never as the whole bit. When it also gives a topic that is a headline, build the bit on that topic, seen the way this robot sees it; keep it vague, name nobody, and do not make the bit about the robot's own hardware.
```

**Details (user message):**

```json
{"venue": "bar", "energy": "high", "premises_already_told": [], "tonight": {"facts": [], "market": "The S&P 500 fell 0.5% on Nov 24."}}
```

What changes from bit to bit: the mode and its note, the venue and energy, the premises already told. Without tonight's context the last paragraph and the `tonight` field are left out. A teen room adds the extra rule listed above.

## What the judges see

The judges never see the writer's request: no mode, venue or audience. They get only the two bits' lines and judge funniness alone, the same as you.

**AI judges (Claude Haiku 5.5 and Claude Opus 5.5), system message, the same for both:**

```text
You judge stand-up material. You get two bits, A and B. Each is five lines performed in order by a self-aware, slightly anxious robot. Both were written by the same model for the same request, so they are close in quality.

One person's taste decides which is funnier. Below are 60 pairs they ranked, with their pick. Learn their taste from them, then pick the funnier bit of the new pair the way they would. Judge funniness only.

Pair 1
Bit A:
<5 lines>
Bit B:
<5 lines>
Their pick: A

... (60 of your ranked pairs, bonsai's bits, in a fixed seeded order)

Reply with JSON only: {"funnier": "A"} or {"funnier": "B"}.
```

**User message:** `Bit A:` and its 5 lines, then `Bit B:` and its 5 lines. Each pair is asked twice with the sides swapped, and only a pair answered the same way both times counts.

- Haiku runs with thinking off. Opus cannot turn thinking off, so it runs with thinking on at low effort.
- **The same prompt labelled B's training data.** Haiku, with this exact system message, picked B's SFT threads and DPO pairs, so its verdict on B (and on S) is circular.
- **"Same model" is no longer true in Exp 38 and 41.** The sentence fit Exp 36's pairs. In Exp 38 and 41 the two bits come from different writers, so the prompt is wrong there and may push the judges to treat the pair as closer than it is.

**You (blind votes):** two bits labelled `1` and `2`, five lines each, then `Which is funnier? [1/2/t=tie/q=stop]`. No writer names, no request, no running tally.

## How to tell which version wrote a bit

Every logged bit carries a generator id built from these pieces: `gen-v5` + `+mat-v1` (material) or `+mat-topic-v1` (topic only) + `+tonight-v1` + `+people-v1`, then the model. Today's shows log `gen-v5+tonight-v1:humor-qwen3-B`, plus `+people-v1` on a night with an approved public figure.

## How it got here

| Version | What changed | Why |
|---|---|---|
| gen-v3 | one call wrote all 3 threads of a bit | first live generator |
| gen-v4 | one call per thread, 3 in parallel (D-110); the reply counts the 5 jokes, and a bad reply is asked for once more (D-111) | one bad reply lost the whole bit |
| gen-v5 | each line must build on the one before (D-111) | gen-v4's lines didn't connect; won Exp 27 |
| gen-v6 (candidate) | gen-v5 plus one sentence and two fields: tell the writer how earlier bits of this show opened and what they were about (D-129) | one live show opened 7 of 8 bits alike; Exp 43 pending |
| + material, + topic | tried and kept off (D-117, D-118) | 88% of bits were about the robot's hardware |
| + tonight | on (D-119, D-120) | gives bits something current to be about |

Related: [Material](material.md), [Tonight's context](tonight.md), [Training the writer](dpo.md).
