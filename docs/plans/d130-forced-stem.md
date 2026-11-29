# D-130 plan: forced opening stem (handoff)

Written 2026-11-28 for the session that takes this over. Agent working record; the human-facing text goes in
`docs/decisions.md` and the report when the work is done.

## Ground rules (from the user, do not break)

- **Branch `feat/forced-stem`, worktree `.claude/worktrees/forced-stem`, cut from `origin/main` at 560562a.**
- **Never merge, never push to `main`.** Open the PR as a **draft**. The user shows it to the professor first and asks
  whether it counts as a valid RL improvement. Only the user decides if it ever merges.
- `main` is frozen for demo week. Nothing in this work may change `main`, including the local working tree of the main
  checkout (it has an uncommitted `reports/metrics/show_ledger.json`; leave it alone).
- The user runs every experiment on this branch; results go in the same PR (memory: results-in-decision-pr).
- PR standard: one small task per PR, Sonnet builds, Opus reviews and fixes before the user sees it. PR title
  `feat(writer): :sparkles: ...`. No attribution lines. GPG signing: see memory gpg-signing-setup.
- Laptop: at most 4 workers, BLAS threads 1 (memory laptop-memory-limits). Backend tests use `backend/.venv`.
- Scope is the forced stem **only**. Show summary, an opening-move bandit and comic-derived moves are **future work**
  (section "Future work" below), not this PR.

## Why (the problem, measured)

- Exp 43 / D-129: writer B (`humor-qwen3-B`, SFT then DPO) reused an earlier bit's first three words in 74% of bits 2
  to 8 (gen-v5) and still 60% with gen-v6 (show memory and the distinct pick). Bar was 25%. Not adopted.
- Opener first two words across Exp 43's 160 played bits (`data/repeat_check/run-7f90b6e6/bits/`): "i was" 40 (A) /
  54 (B) of 80, "i just" 36 / 19. About 95% of bits open with one of two templates.
- Real comics, for scale (`data/processed/laugh_labeled/bits.jsonl` + `lines.jsonl`, 195 bits, 6 specials): 128
  distinct first-two-word pairs; the most common opens 7 bits (under 4%). Counts only; never commit transcript text.
- Cause: B ignores instructions about openings. SFT is the step that narrowed it (Exp 38 eval bits: "I was built to"
  opens 9 of 59 of A's bits, 20 of 60 of S's, 19 of 58 of B's, 4 of 59 of C's). Asking does not work; the start of
  line 1 has to be fixed by the code.

## What was found before this plan (2026-11-28, one-off curl tests, Ollama 0.40.19, `humor-qwen3-B`)

Ollama's `format` JSON schema is turned into a llama.cpp grammar, and string `pattern` is enforced while sampling.

| Try | Result |
|---|---|
| `jokes` array with `prefixItems: [{pattern: "^Nobody tells you .*$"}]` | **Ignored.** Line 1 did not start with the stem |
| Separate `opener` string field, `pattern: "^Nobody tells you .*$"` | **Fails:** `prediction aborted, token repeat limit reached` (`.*` never lets the string close) |
| Same with `[^"\\]{10,160}` | **Rejected** by the converter: "unterminated character class" (escaping) |
| Same with `^Nobody tells you [a-z][a-zA-Z0-9 ,.'?!:;-]{10,160}$` | **Works:** 4 of 4 openers started with the stem, 3.6 to 4.8 s per call (first call 11.9 s, model load) |

Caveats seen in that test:
1. The test prompt did not mention the stem, so B just continued the words with no plan ("Nobody tells you what to do
   at a club, but I..."). **The stem must also be named in the system prompt** so the premise is built for it.
2. `{10,160}` cut one opener mid-word ("t-"). Use a higher cap (about 220 characters; the rules say under 30 words).
3. The allowed-character class drops curly quotes, em dashes and digits-with-symbols. Check what the class does to
   the safety rules (D-125 curly apostrophe fix) and to TTS; widen it only with characters the converter accepts.
4. The grammar cannot easily ban a phrase later in the line (no lookahead). "So last week I was built to..." is still
   possible, so `parse` checks it (below).

## Design

### 1. The stems (an action list)

- About 10 fixed opening stems, each one opening *move*, written for the robot (not copied from comics). Draft for the
  user to edit and approve before the experiment (the user may want to write them):
  "Nobody tells you", "So last week", "Can we talk about", "People keep asking me", "Here's what bothers me",
  "My owner", "The worst part of", "Have you ever noticed", "I have a confession", "Every morning".
- Each stem is at least 3 words or is distinct in its first 3 words from every other, so two bits can never share a
  three-word opener.
- Stored in `backend/app/generate.py` (or a small `backend/app/openings.py`) with a version id (`stems-v1`) and a
  hash pinned in a test, like the prompts.

### 2. The draw (with a logged probability)

- Per bit, draw uniformly from the stems **not yet used in this show** (without replacement): probability 1/10 for
  bit 1, 1/9 for bit 2, and so on. This guarantees no repeated stem within an 8-bit show; a plain uniform draw over 10
  would repeat a stem in most shows (birthday effect).
- Log on each bit: `opening_stem`, `opening_prob` (1/len(unused)), `opening_set` (`stems-v1`), and the draw seed in
  `show_start`. A log without these fields reads as "no stem". This logged probability is what makes later off-policy
  evaluation possible (see RL framing).
- Seeded RNG per show (logged), like the bridge-line shuffle (D-112).
- **Guessed bits (D-115):** draw the stem when the bit is prepared, keyed by bit, and spend it only when a thread of
  that bit is played. A discarded guess must not use up a stem, and an adopted guess keeps the stem it was written
  with. Mirror how material does it (`_draw`, `_drawn`, `_spec_drawn`, `_spent` in `ThreadGenerator`).
- The K=3 calls of one bit share the same stem (D-110: one identical prompt per bit).

### 3. The prompt: gen-v7

- `gen-v7` = gen-v5's text plus one sentence: line 1 must start with the given words (`opening`), and the premise
  should be one those words lead into naturally. The user message gets `"opening": "<stem>"`.
- gen-v4, gen-v5 and gen-v6 stay byte-identical (hashes pinned in `tests/test_repeat_fix.py`; add gen-v7's).
- Distinct pick (D-129) stays off; do not combine (Exp 43 lesson: two changes at once cannot say which worked).

### 4. The grammar (Ollama path)

- For gen-v7 on Ollama, the reply schema becomes `{"premise", "opener", "jokes"}` with `opener` carrying
  `pattern: "^<escaped stem> [a-z...][<allowed class>]{10,220}$"` and `jokes` exactly 4 lines (`minItems`/`maxItems`).
  `parse` returns the 5 lines as `[opener, *jokes]`, so everything downstream (selector, safety, logs) is unchanged.
- Regex-escape the stem (the apostrophe in "Here's" must survive the converter: test it with a live call).
- Claude and Gemini paths: no grammar. Stem in the prompt plus the same `parse` check, re-asked once (the existing
  `validate=parse` mechanism). Claude structured output does not take `pattern` the same way; do not rely on it.
- **Shape risk:** B was trained on the `{"premise", "jokes"}` shape. Adding `opener` may change its writing. Only the
  vote (bar e) catches that; note it in the write-up.

### 5. The habit check in `parse`

- Reject a thread whose line 1, within the first 8 words after the stem, contains "I was built" or starts a new clause
  with "I just" (exact rule to fix in code and tests). Rejection costs one re-ask inside the call's deadline; a second
  failure loses only that thread (same as a bad shape today). Count these losses; they are bar (b).

### 6. Toggle and logging

- "Writer version" on the setup form gains gen-v7 (D-127 / D-129 pattern); default stays gen-v5. Env `PROMPT_ID`
  still sets the form's default. `generator_id` carries `gen-v7` and `+stems-v1`.
- Replay: the logged stem and probability are enough to rebuild the prompt (invariant 6, log everything).

## Exp 44 (bars fixed before data; the user runs it)

- New harness `sim/stem_check.py`, copied from `sim/repeat_check.py` (Exp 43), run through `sim.cache.run_or_load`.
  Use "condition", not "arm", for experiment groups from now on (in this project "arm" means the bandit's actions;
  the user asked for this). Exp 43's write-up keeps its own wording.
- **Condition 1** = today (gen-v5, uniform pick). **Condition 2** = gen-v7 with forced stems. 10 shows x 8 bits each,
  writer `humor-qwen3-B`, live safety check, same seeded modes, venue, energy, age per show index (reuse
  `repeat_check.plans()` with the same seed so condition 1 matches Exp 43's arm A plan). Cache under
  `data/stem_check/`, resumable.
  - Optional time saver: condition 1 equals Exp 43 arm A if plan, prompt, model digest and safety rules are identical.
    Only reuse those cached bits after checking that in code; otherwise rerun (about 10 minutes).
- **Name the numbers before running** (CLAUDE.md "Measure before cut"). Proposed bars; the user confirms them in the PR:
  - (a) **Habit after the stem:** among condition 2's played bits, line 1 contains "I was built" or "I just" in at most
    10% (by construction the stem itself is 100% followed; this checks the habit did not move one clause later).
  - (b) **Threads lost:** at most 5% of condition 2's threads lost to the grammar, the habit check or time.
  - (c) **No slower:** condition 2's p95 bit time inside the 12 s budget.
  - (d) **Theme repeats** (Claude Haiku, per pair of bits, cached, as Exp 43): reported with the paired bootstrap CI;
    no bar (related subjects are fine; the show summary that would aim for "related, not the same" is future work).
  - (e) **Funniness guard:** the user votes 10 blind pairs (same show index and bit, condition 1 vs 2) with
    `sim/blind.py`; condition 2 wins or ties at least 5. State plainly that 10 votes only catch a large drop (power);
    the vote is noisy (Exp 37 re-rank: the user repeats their own pick 60% of the time).
  - Primary number for the report: opener repeats per show, condition 1 vs 2, paired difference with a bootstrap 95% CI.
    Condition 2 is near 0 by construction; say so, the interesting results are (a), (b) and (e).
- Record `reports/metrics/stem_check.json`: counts and rates only. Played generated lines may go in the show ledger
  style files (memory generated-jokes-committable); never rJokes, transcripts or audience speech.
- **What is made up:** nothing from `audience.yaml`; no room is simulated, only the writer. The stem list and the 10%
  / 5% / 5-of-10 bars are judgment calls; write "judgment call, not measured" in decisions-detail.md.

## RL framing for the professor (put in the PR description and the D-130 entry)

- The opening stem is a **second action dimension** next to the mode the director already picks: each bit is now
  (mode, opening). D-130 adds the action and **exploration with a known probability** (uniform without replacement),
  logged per bit. It does not learn which openings work yet.
- Why the probability matters: logged propensities let a future policy be scored on old shows without re-running them
  (inverse propensity scoring, off-policy evaluation), the same reason D-129 logs `pick_prob`.
- Why it cannot learn by Dec 8: real per-bit reward noise is 0.121 (Exp 22). Telling apart two openings 0.05 laughs
  apart needs about 2 x (1.96 + 0.84)^2 x 0.121^2 / 0.05^2 ~ 92 bits per opening, about 900 bits (over 100 shows)
  for 10 openings. The 0.05 gap is a guess (judgment call, not measured). The demo has about 5 shows.
- The 35 logged shows cannot train it either: almost every bit opened "I was" / "I just", so there is no variety to
  learn from. Exploration has to come first, which is what D-130 is.
- The honest claim: D-130 fixes a visible generation flaw with constrained decoding and builds the exploration and
  logging an opening bandit would need. Whether that is an "RL improvement" is the professor's call.

## Records in the same PR (repo rules)

- `docs/agent/decisions-detail.md`: D-130 entry (next ID; never renumber), options considered: instruction only
  (failed, Exp 43), rewrite line 1 with a second call (1 to 2 s extra), token bans (Ollama API has no logit bias),
  grammar-forced stem (chosen), switch to writer C (fewer "I was built" but lost the funniness vote). Mechanism,
  Exp 44 bars, result.
- `docs/decisions.md`: one plain row, same ID (`tests/test_docs.py` checks).
- `notebooks/decisions-live.ipynb`: Exp 44 section with claim checks; index row in `notebooks/decisions.ipynb`.
- `notebooks/decision-plot.ipynb`: `COVERAGE` entry for Exp 44 (chart or a stated reason). Use the shared colour key;
  give gen-v7 its own colour there (PR #98 did the same for gen-v6).
- `docs/wiki/glossary.md`: plain beginner definitions for **opening stem**, **constrained decoding (grammar)**,
  **propensity / logged probability**, **off-policy evaluation**, **condition (experiment group)** (memory
  plain-vocabulary).
- `docs/dev-log.md`: the grammar pitfalls above (`prefixItems` ignored, `.*` loops, escaped class rejected).
- `docs/metrics.md`: Exp 44 table. `docs/status.md`: on this branch only.
- Run `python scripts/run_notebook.py` (all notebooks) before committing.

## Tests (synthetic data only)

- Stems: no two share their first 3 words; hash pinned.
- Draw: never repeats in a show; probability is 1/len(unused); seeded and reproducible; a discarded guess does not
  spend a stem; an adopted guess keeps its stem.
- Schema: the generated `pattern` contains no construct the converter rejects (no `.*`, no backslash inside a class),
  stems with apostrophes escaped; `parse` joins `opener` + 4 jokes into 5 lines; wrong count still rejected.
- Habit check: rejects "So last week I was built to..." and passes "So last week my toaster...".
- gen-v4/v5/v6 byte-identical; gen-v7 only when chosen; logs carry stem, probability and set id.
- One opt-in live test (skipped without Ollama) that a forced stem comes back on `humor-qwen3-B`.

## Order of work

1. User approves or rewrites the stem list (ask first; it changes everything after).
2. Draw + logging + gen-v7 prompt + schema + parse check + toggle, with tests. Draft PR.
3. Opus review and fixes.
4. `sim/stem_check.py` + notebook section + plot coverage entry; user confirms the bars in the PR.
5. User runs Exp 44 and votes; record results, D-130 outcome, docs, in the same PR.
6. Leave the PR as a draft for the professor. Do not merge.

## Future work (report section 9, not this PR)

- **Opening-move bandit:** learn which openings land in which rooms from the per-bit laugh reward, using D-130's
  logged probabilities; needs about 100+ shows.
- **Show summary ("attention"):** give the writer a short summary of the show so far so the next bit is related but not
  the same. Base rate from comics: 26 of 195 bits (13%) continue the previous thread. Its own decision and experiment.
- **Opening moves from transcripts:** label the first line of each comic bit with an abstract move (Haiku, user checks
  20) to propose the move list; form transfers to a robot, content does not, so stems stay hand-written.
- **Writer choice:** S (SFT only) after Exp 41, or C, open with "I was built" less often.

## Answered (2026-11-28)

- Q1 stem list: **the draft above is stems-v1.** The user may still edit it in the PR before Exp 44 (re-pin the hash).
- Q4 third condition: **yes.** Condition 3 = gen-v7 prompt names the stem, **no grammar** (plain `{"premise","jokes"}`
   schema, the habit check in `parse` still on). Needs a toggle that turns the grammar off while keeping gen-v7
   (for example `stem_mode: "grammar" | "prompt"`). Report condition 3's stem-follow rate; if it is high, the grammar
   was not needed, and that is a result too. Votes: condition 3 vs 1 only if condition 3 passes (a) and (b).

- Q2 bars (a) to (e): **confirmed by the user as proposed.**
- Q3 condition 1: **reuse Exp 43 arm A only if plan, prompt, model digest and safety rules match, checked in code;
  otherwise rerun.**

## Unresolved questions

None.

## Step 2 review (2026-11-29, Opus): live probe before Exp 44

One-off probe, not Exp 44: writer B, gen-v7, 20 bits x 3 parallel calls per mode (all 10 stems twice, modes rotated),
num_predict 600, laptop RTX 4060, no safety check or TTS.

| Mode | Median bit wall | Max | Threads ok | Lost |
|---|---|---|---|---|
| grammar | 8.5 s | 13.8 s | 52 / 60 | 8 run on in a `jokes` line to the token cap |
| prompt | 5.5 s | 6.5 s | 59 / 60 | 1 habit; stem followed 60 / 60 |

- Token rate is the same with or without the `pattern` (about 65 tok/s sequential), and the bounded `{10,220}` vs `+`
  makes no difference. The extra time appears only with 3 calls in parallel.
- Runaways are in the unconstrained joke lines, not the opener. Fixing the prompt/schema mismatch (gen-v7 grammar mode
  now describes `opener` + 4 jokes, `SYSTEM_OPENING_GRAMMAR`, hash pinned) did not remove them; kept because the
  prompt should describe the shape the grammar forces.
- Prediction for Exp 44: condition 2 likely fails bars (b) and (c); condition 3 likely passes (a) to (c). That would mean
  a concrete stem in the prompt is enough, where Exp 43's vague "open differently" was not. Exp 44 decides, not this probe.
- Not tried: `maxLength` on joke strings to make a runaway fail fast instead of eating the deadline.
