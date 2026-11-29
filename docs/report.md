# humor-me: a stand-up agent that reads the room (report)

Status: **results in through Exp 43** (Exp 23, 41 and 42 are pending). Sim results (Exp 1 to 16, 18) decide the
director. Live-system results (Exp 19 to 40, 43) cover safety, timing, the writer and the judges. Each claim cites a
row in [metrics.md](metrics.md) or a decision in [decisions.md](decisions.md). Terms (bit, mode, prior, regret, …) are
used as defined in the [glossary](wiki/glossary.md); the background behind each section is in the
[project wiki](wiki/README.md). Sections marked *(user)* are written by the author in their own voice; the rest are
drafted by the AI (Claude) and edited by the author.

## 1. Overview *(user)*

LLM can do almost anything. Models are intelligent enough to reason, implement, plan a trip, write code and many more. There's something that's still relevant and where we humans prefer a human touch. Writing, Illustration, Design anything that has a "taste". You can argue that LLM does generate joke, what's different? Give it a list of jokes, or add a RAG and it will fetch a similar joke. But that restricts humor to known set of stale one liner jokes. This is also one of the reasons that though LLM can write stories, but readers notice. In 2026 two novels were pulled by their publishers after readers flagged the prose as machine-like ([1](https://www.nytimes.com/2026/03/19/books/shy-girl-book-ai.html), [2](https://www.chroniclejournal.com/news/national/quebec/publisher-cuts-ties-with-quebec-author-after-saying-it-found-evidence-of-ai-use/article_41f60777-6d02-5670-8ce7-aee3546f7bee.html)). Both authors deny it and AI detectors are unreliable, but people sensed something was off before anyone proved anything. We can easily make out the monotonous language and the lack of depth. I think humor is something very close to this.

LLM lacks taste, Humor needs it. If we observe, the way LLMs generate jokes is sometimes just retrieval. Same list of dad jokes, that fall flat. But, how does a comedian acquire this taste? What sets them apart from a generic one-liner punchlines? How can they come up with "new bits/jokes" spontaneously? That's the million dollar question this project is trying to find.

This repo tries to relate comic generation with RL topics and see if we can mimic a stand-up comedian on a set. The goal is ambitious and this is just an exploratory interest. I believe LLMs can't do stand up. At least, not any good ones. I'm just trying to find evidence how bad it can get.

A new stand-up comedian is not a writer telling a lengthy story. They write [bits](wiki/glossary.md) - short relevant scenes that are funny. They collect these, perform at couple of venues, measure which bits did well, and which ones fell flat. It's an iterative process.

That loop is reinforcement learning. A comedian tries a bit (an action), the room laughs or
doesn't (a reward), and next time they choose differently. They don't learn it in one night
either: it takes many shows, in many rooms, to know that the cynical stuff kills at a bar and
dies at a company party. Taste, at least part of it, is what that loop leaves behind.

So that's what this project builds: a voice-only stand-up agent, a slightly anxious robot,
that performs a set one bit at a time. Before each bit a **director** picks one of six comedic
**modes** (Neurotic, Cynic, Observer, Wordsmith, Optimist, Absurdist, from
[HumorGen](wiki/llm-humor-vs-standup.md)) based on the room (venue, energy, age) and how the
last bit landed, and it carries what it learned into the next show
([glossary](wiki/glossary.md)). The question: **does adapting to the room beat performing one
fixed persona?**

In [simulation](wiki/simulated-audience.md), it does. After a few hundred shows the adaptive
director ([LinUCB](wiki/contextual-bandits.md)) gets 97% of the laughs of a director that knows
exactly what the room likes, and 18% more than always performing as Neurotic, the persona an
LLM judge rates funniest. What made the difference wasn't the starting guess; it was carrying
lessons from one room to similar rooms ([results](metrics.md)).

That's not proof an LLM can do stand-up. The simulated room's tastes are made up, and the
director only picks the attitude; it doesn't make a joke any funnier. What it shows is that the
comedian's loop, the part that builds taste, can be learned. Whether the jokes underneath are
any good, and how bad it gets in front of real people, is what the live sessions are for.

## 2. Why LLM jokes differ from a stand-up comedian

- Claim: one-shot LLM humor is generic, deaf to the room, untimed and unstructured.
- Evidence: HumorGen mode collapse and persona win rates; rJokes noise ceiling (repost spread).
- Wiki: [LLM humor vs stand-up](wiki/llm-humor-vs-standup.md) (the five gaps, HumorGen, LoL);
  [rJokes dataset](wiki/rjokes-dataset.md) (why upvotes cap how well any joke scorer can do).

## 3. How a comedian writes, and how that maps onto an agent

- Premise → setup/punch → tags → bit → set → callback.
- Mapping: bit ↔ mode choice; tag-or-move-on ↔ director; callback ↔ delayed reward;
  show-to-show rewriting ↔ learning across episodes.
- Evidence: transcript pipeline (bits F1 0.80 vs 0.21 baseline on the tuning set; held-out
  Birbiglia score if run).
- Wiki: [Stand-up structure](wiki/standup-structure.md) (comedian's decisions ↔ agent's decisions);
  [Glossary: comedy units](wiki/glossary.md#comedy-units-of-material-smallest-to-largest) (line → joke → bit → set,
  with Bargatze bit sizes); pipeline background in [beats, bits, sets](../pipeline/wiki/beats-bits-sets.md).

## 4. From bits to a contextual bandit (and where it stops being one)

- The director picks a **mode once per bit** (not per joke): a comedian commits to an attitude
  for a whole bit and varies between bits. Per joke, the sim rewarded rotation over fit
  (decisions-detail.md 2026-10-27; metrics.md #1 v1 vs v2).
- Arms = 6 modes; context = venue/energy/age + last bit's mode and reward; reward = mean laugh
  level of the bit's jokes ÷ 3.
- Why a bandit first; why fatigue and callbacks push toward an MDP.
- Wiki: [Contextual bandits](wiki/contextual-bandits.md) ("where the bandit view breaks" is this
  section's argument); [Glossary: learning](wiki/glossary.md#learning-how-the-director-chooses).

## 5. Method

5.1 Simulated audience: the room's hidden truth (`sim/audience.yaml`, made up except `base`,
    stated plainly), 8 bits × 5 jokes, fatigue, novelty, exact oracle.
    Wiki: [Simulated audience](wiki/simulated-audience.md).
5.2 Policies: fixed, random, ε-greedy, LinUCB, Thompson (LinTS). Director's prior: HumorGen,
    uniform, or wrong (shuffled). No switching penalty: per-bit decisions keep the voice coherent.
    Wiki: [Contextual bandits](wiki/contextual-bandits.md); [Glossary: prior](wiki/glossary.md#learning-how-the-director-chooses).
5.3 Bit generation: the writer writes one bit at a time, so the show can change live (D-23); a bit is an opener,
    tags and a closer that calls back (D-76).
    Wiki: [Stand-up structure](wiki/standup-structure.md); design: [the writer](design.md#the-writer).
5.4 Data: rJokes prep and mode labels; what transcripts were (and weren't) used for.
    Wiki: [rJokes dataset](wiki/rjokes-dataset.md); [Explorer HPC](wiki/explorer-hpc.md) (where labeling runs);
    pipeline: [pipeline wiki](../pipeline/wiki/README.md).
5.5 Live show system and writer training (below).

### The live show system

![Architecture of the live show system](figures/architecture.png)

Per bit, the show does this:

1. **Director.** LinUCB (ε = 0.2, rebuilt by replay from earlier live shows) picks one of six modes (D-56, D-58).
2. **Writer.** Three parallel calls on one prompt, each writing one thread of 5 jokes (D-110). The prompt carries
   tonight's context: the market's last move and approved news summaries (D-119, D-120; [wiki](wiki/tonight.md)).
3. **Safety.** Word rules first, then a Claude Haiku check. If the check cannot confirm a line, the line is blocked, so
   the filter fails closed (D-70, D-100; [wiki](wiki/safety-filter.md)).
4. **Play.** One safe thread plays. If none is safe, a hand-written bank bit plays instead (D-74, D-75).
5. **Voice.** Kokoro speaks on the CPU, one line ahead (D-43).
6. **Next-bit guess.** After joke 3 the show guesses the next mode and writes that bit while jokes 4 and 5 play. The
   director still decides at the end of the bit, so choices and rewards do not change (D-115).
7. **Waits.** Bridge lines cover any wait, and lines the listener already heard are skipped (D-112). A show opens with
   the best bits of earlier live shows (D-91).

The reward is one operator's key press per joke (W, K, Space, D; D-57). At the end the operator logs a 1 to 5 rating of
the set, which is the reported outcome. Every row needed to replay a show goes into a session log (D-55, D-77). Room
audio is recorded for later use, only with a consent tick: browser microphone, WAV aligned to the show clock (D-59,
D-79). No laugh detector runs yet.

### Writer training

The writer is `qwen3:4b-instruct`, trained on the Explorer cluster and served by Ollama on the laptop (D-124). Three
writers share that base (D-123; [wiki](wiki/dpo.md)):

- **A:** the base model, untrained.
- **B:** SFT on Claude Haiku's favourite threads, then DPO toward Haiku's picks. This is DPO toward an AI judge's
  taste, not the audience's.
- **C:** DPO on the author's 120 ranked pairs.

## 6. Key decisions and trade-offs

One row per decision that changed the result. Options and trade-offs are in
[decisions-detail.md](agent/decisions-detail.md); the one-line log is [decisions.md](decisions.md).

| Decision | Status | Evidence | Background |
|---|---|---|---|
| Pause transcripts; rJokes + simulator first | Decided 2026-10-26 | decisions-detail.md | [rJokes](wiki/rjokes-dataset.md) |
| Plan a set bit by bit, not as one long text, so the show can change live (the full planner was not built) | Decided 2026-10-26 | D-23 | [Stand-up structure](wiki/standup-structure.md) |
| Reward = laugh level 0–3, scaled to [0, 1] | Decided 2026-10-27 | sim/README.md | [Glossary: laugh level](wiki/glossary.md#comedy-units-of-material-smallest-to-largest) |
| Director decides per bit, not per joke | Decided 2026-10-27 | metrics.md #1 v1 vs v2 | [Simulated audience](wiki/simulated-audience.md) |
| Director policy: LinUCB + uniform prior | Decided 2026-10-27 | metrics.md #4 | [Contextual bandits](wiki/contextual-bandits.md) |
| Learn across shows (one show is too short) | Decided 2026-10-27 | metrics.md #1: 14–177 shows to separate top modes | [Contextual bandits](wiki/contextual-bandits.md) |
| Explorer for GPU jobs only | Decided 2026-10-26 | decisions-detail.md | [Explorer HPC](wiki/explorer-hpc.md) |
| rJokes for mode statistics only, never joke material (judge safety flags unreliable) | Decided 2026-10-31 | notebook Exp 9; metrics.md "Hand check of R2 labels" | [rJokes](wiki/rjokes-dataset.md) |
| Human mode preference: compare same-year, similar-length jokes; keep both tastes for the sim | Decided 2026-11-01 | notebook Exp 10; metrics.md "Human vs judge mode ranking" | [rJokes](wiki/rjokes-dataset.md) |
| Show-long planning (C1) not adopted: it reads a turn better but loses in steady shows; the demo keeps LinUCB | Not adopted 2026-11-01 | D-47 to D-50; notebook Exp 14, 15 | [Contextual bandits](wiki/contextual-bandits.md) |
| The operator's key press per joke is the live reward | Decided 2026-11-08 | D-57 | [Glossary: reward](wiki/glossary.md#learning-how-the-director-chooses) |
| The director picks a random mode 20% of the time, so logs can test other directors later | Decided 2026-11-08 | D-58, D-67, D-68; notebook Exp 18 | [Contextual bandits](wiki/contextual-bandits.md) |
| Safety: word rules, then an AI check that fails closed; bar is 75% of new indirect lines; check moved to Claude Haiku | Decided 2026-11-08, Haiku 2026-11-25 | D-63 to D-73, D-100; notebook Exp 19 | [Safety filter](wiki/safety-filter.md) |
| Generator: one call per bit, next line prepared early, filler lines, hand-written backup | Decided 2026-11-14 | D-74 to D-78; notebook Exp 20 | [Writer context](wiki/writer-context.md) |
| Each bit is 3 parallel calls, one 5-joke thread each, and a bit keeps one storyline | Decided 2026-11-25 | D-110, D-111; notebook Exp 26, 27 | [Writer context](wiki/writer-context.md) |
| Live writer starts as a small local model (bonsai-2:4b); Claude Haiku is slightly funnier but cannot be trained | Decided 2026-11-25 | D-107; notebook Exp 24 | [Explorer HPC](wiki/explorer-hpc.md) |
| Guess the next bit's mode after joke 3 and write it early; deciding at joke 3 was rejected | Decided 2026-11-26 | D-115; notebook Exp 31 | [Contextual bandits](wiki/contextual-bandits.md) |
| Give each bit a topic and robot facts, or a topic alone, to cut hardware jokes: not adopted | Not adopted 2026-11-26 | D-117, D-118; notebook Exp 33, 34 | [Material](wiki/material.md) |
| The writer gets tonight's context (market move, approved news summaries, nameable public figures) | Decided 2026-11-26 | D-119, D-120; notebook Exp 35 | [Tonight](wiki/tonight.md) |
| An AI judge cannot stand in for the author's taste on same-writer pairs (Haiku, then Opus) | Negative result 2026-11-27 | D-121, D-122; notebook Exp 36, 37 | [DPO](wiki/dpo.md) |
| Train anyway: three writers, B toward Haiku's picks, C on the author's pairs; say plainly what B is | Decided 2026-11-27 | D-123; notebook Exp 38 | [DPO](wiki/dpo.md) |
| Train `qwen3:4b-instruct`, since bonsai cannot be trained on Explorer's GPUs | Decided 2026-11-27 | D-124 | [Explorer HPC](wiki/explorer-hpc.md) |
| The operator picks the live writer per show; B is the default | Decided 2026-11-28 | D-127; notebook Exp 38 | [DPO](wiki/dpo.md) |
| Telling the writer to vary its openings did not work | Not adopted 2026-11-28 | D-129; notebook Exp 43 | [Writer context](wiki/writer-context.md) |

## 7. Results

How to read the numbers (laughs per show, laughs lost vs oracle, cold start, CI):
[Glossary: evaluation](wiki/glossary.md#evaluation-how-we-measure). Career figure:
[laughs lost across shows](../reports/figures/laughs_lost_across_shows.png).

### Director in simulation

| Experiment | Metric | Status | Headline so far |
|---|---|---|---|
| Is there anything to learn? | Oracle vs best fixed vs random, laughs/show | Done (#1) | Oracle 47–50, best fixed 43–47, random 38–41 |
| Policies × priors across a career | Laughs lost vs oracle over 300 shows; cold start; experienced | Done (#4) | LinUCB: 97% of oracle, +18% vs always-Neurotic; ε-greedy loses 3.4× more; prior makes no significant difference |
| Mid-set preference shift | Laughs after the shift (% of oracle); bits to recover | Done (shift PR) | Learners fall from 95% to 80–83% of oracle and recover no faster than random; a bandit reads rooms, not turns → needs show state (MDP) |
| Set length vs shift | Choice quality after the shift, 8–52-bit sets | Done (notebook Exp 6) | Longer sets don't help: quality stays ~0.15 below steady even 26 bits after the turn |
| Show state A: tonight's record as features | Choice quality after shift / in steady shows | Done (notebook Exp 7) | Fails pre-set criteria (+0.01–0.05 after a turn, −0.01–0.03 when steady): hedges, doesn't read the turn |
| Show state B: career + tonight's correction (κ sweep) | Choice quality after shift / steady; repeat and hurt-pick rates | Done (notebook Exp 8) | No κ passes: win-stay meets fatigue (repeats 29% → 54%) and untried modes are never tested → C needs in-show exploration + fatigue planning |
| Show state C1: show-long planning (linear Q-learning) | Choice quality after shift / steady | Done, negative (notebook Exp 14, 15) | Fails in all three runs, also after a bug fix: gain after a shift +0.029 (need +0.05), steady quality 0.930 → 0.766. The demo keeps LinUCB |
| Hand check of R2 judge labels | Mode precision vs 105 hand labels; safety-flag misses | Done (notebook Exp 9) | Modes 92% precise at the labeled mode mix, misses lean to puns; safety flags caught 0 of 16 hand-flagged jokes. Examples: [metrics.md](metrics.md#hand-check-of-r2-labels-2026-10-31) |
| Human vs LLM-judge mode ranking | Spearman ρ, side of the field, wordsmith last; rJokes upvotes vs HumorGen | Done (notebook Exp 10) | Agree only in part: neurotic up, wordsmith down, optimist clearly disagrees (ρ +0.20 to +0.37). Mode makes a small difference in upvotes (win rates 0.480–0.527), about half of length's effect; upvote noise means this doesn't show people care less about mode |
| rJokes correlation map | Spearman ρ of each feature with `pct`, raw and within year and length group | Done (notebook Exp 12) | No flag or safety label needs an extra adjustment, so the ranking stands. Length is a weak link (ρ +0.13) but halves wordsmith's raw link; a little length remains within groups |
| Room's `base` from human data | Change in policy ranking | Done (notebook Exp 13) | The director choice holds under human taste: 96% of oracle, clearly above the best fixed mode, not beaten by the other learners. Venue offsets are still made up, so this doesn't show how much learning helps in a real room |
| Oracle vs planning optimum | Expected laughs per room, exact; share of each | Done (notebook Exp 16) | The oracle isn't the ceiling: planning scores 50.03 vs 49.20. LinUCB is 97% of the oracle, about 95% of the true best |
| Cost of exploring at ε = 0.2 | Laughs per show lost vs ε = 0, paired, 5 shows | Done (notebook Exp 18) | Costs 0.16 to 0.48 laughs per show in 5 of 6 rooms (bar: under 1). The extreme room (doubled judge gaps) loses 1.00 ± 0.14. Exploring stays at 20% (D-68) |
| Next-bit timing in sim | Laughs per show: deciding at joke 3 vs at the bit's end; guess hit rate | Done (notebook Exp 31) | Deciding at joke 3 loses about 1.3 laughs per show (bar missed in 8 of 10 rooms), so it is not shipped. Guessing the next mode is right about 7 times in 10 in every room (bar: lower end at least 0.5) |
| Callbacks: greedy vs sequential | Late-set laugh rate, laughs lost | Planned (C2, after the demo) | |
| Prior strength sweep | Laughs lost vs prior weight | Planned (explore-next #7) | |

### Writer, judges and training

| Experiment | Metric | Status | Headline so far |
|---|---|---|---|
| Which model writes bits | Failures, speed, line pass rate, blind rank of 30 prompts | Done (notebook Exp 24) | All three pass the speed and failure bars. Claude Haiku leads bonsai-2:4b by 0.50 ranks, but the range (0.00 to 1.00) touches 0. Bonsai is picked: free, local, trainable |
| Room labels for rJokes | Share of the top label per venue, energy, age | Done, check failed (notebook Exp 25) | 94.6% showcase, 84.6% high energy, 95.9% young adults: the labels barely vary, so they are not used (D-89) |
| Three threads at once | Bits that lost a thread; bit time | Done (notebook Exp 26) | 0 of 20 bits lost a thread; bit time p50 3.53 s, p95 5.12 s |
| Connected-bit prompt (gen-v5) | Connected-line rate, new prompt minus old, judge v2 | Done (notebook Exp 27, 30) | +0.206 on the 80 new prompts (range +0.117 to +0.298): adopted. Judge v2 agrees with the author on 15 of 20 threads (v1: 14 of 20) |
| Topic and robot facts per bit | Hardware-joke share; blind funnier pairs | Done, not adopted (notebook Exp 33, 34) | Hardware bits fell from 88% to 12%, but the author found the new bit funnier in only 6 of 20 pairs (bar 10). Topic alone left 17.5% on hardware (bar 15%) |
| Tonight's context | Summaries the author rejects; blind pairs | Done, adopted (notebook Exp 35) | Second run: 2 of 23 summaries rejected (9%, range 2% to 27%), funnier in 5 of 10 pairs (bar 5). First run: 9 of 10 bits felt like tonight. One day of headlines, so thin evidence |
| Can an AI judge label DPO pairs? | Judge picks the author's bit on same-writer pairs | Done, failed (notebook Exp 36, 37) | Claude Haiku 24 of 46 (52%, range 38% to 66%); Claude Opus 25 of 53 (47%, range 33% to 62%). The two judges agree with each other on 78% of 41 pairs. DPO does not run on either judge's labels |
| Do other people pick like the author? | Agreement of one friend with the author and the judges | Reported only (notebook Exp 39) | Friend agrees with the author on 10 of 23 (43%, range 26% to 63%). Everyone is near a coin flip except the two judges with each other |
| Is a trained writer funnier? | Author's blind votes against base A; bit time; safety pass rate | Done (notebook Exp 38) | B beat A 11 of 15 (bar 10); C tied A, 5 of 15. Both are fast enough. B's bits are longer and the longer bit won 17 of 24 votes, and B's threads pass the safety filter less often (78% vs 87%) |
| SFT step alone vs DPO step | Blind votes: SFT-only vs base, B vs SFT-only | Pending (Exp 41) | |
| Name check on ordinary words | Real names still caught; freed threads with a real name | Done, adopted (notebook Exp 40) | 21 of 21 must-reject lines still rejected; 0 of 50 freed threads flagged on the second check. Rejects fell from 24.1% to 12.1% of qwen3 training threads |
| Name check on tonight's news | | Pending (Exp 42) | |
| Repeated openers within a show | Bits 2 to 8 reusing an earlier opener | Done, not adopted (notebook Exp 43) | 74% today, 60% with show memory and the distinct pick (bar 25%). The writer keeps "I was built..." as an opener whatever it is told |

### Live show

| Experiment | Metric | Status | Headline so far |
|---|---|---|---|
| Safety filter | Hard-rule lines caught (held out); fresh indirect lines; clean lines rejected; time | Done (notebook Exp 19) | Rules plus an AI check caught 71 of 71 held-out lines; on a fresh second set 29 of 30 (97%). Clean bank lines rejected: 3.3% (bar 10%). On Claude Haiku (thinking off) p95 3.61 s against the new 7 s bar |
| Generated show timing | Dead air within and between bits; requests per show | Done (notebook Exp 20) | Within-bit p95 0.003 s, between-bit max 0.033 s (bars 1 s and 2 s). Bank share 0%, 0% and 12.5% |
| Audio clock alignment | Beeps matched; spread; drift | Done (notebook Exp 21) | 30 of 30 beeps matched, spread p95 20 ms, drift −2 ms over 294 s. A steady +241 ms delay is reported, not barred (D-80) |
| Acceptance run | 3 simulated shows + 1 live show | Done (notebook Exp 22) | All pass. Real per-bit reward noise 0.121 (range 0.092 to 0.151) from one live show, inside the sim's band of 0.075 to 0.225. Third simulated show used 75% bank jokes after the safety call timed out (fixed in D-88) |
| Cached opening bits | Silence at the start of a show | Pending (Exp 23) | |
| Bridge lines | Cached and filler lines already heard | Done (notebook Exp 28) | All 10 filler lines have been heard by the one listener, so new filler lines are needed |
| Where a bit's wait goes | Share of the wait by stage | Done, inconclusive (notebook Exp 29) | Writer 34%, voice 28%, safety 22%, overhang 17%: no stage leads clearly |
| Next-bit guess, live | Guesses right; median and total wait per show | Done (notebook Exp 31) | Right 23 of 28 (range 0.64 to 0.92). Median wait 13.7 s → 0.0 s; total wait per show 108.7 s → 21.6 s (different shows, so an indication) |
| Show ledger | Author's 1 to 5 rating per setup; delivery numbers | Done (notebook Exp 32) | Ratings stayed between 1 and 4 in every setup and there are too few (1 to 4 per setup) to tell setups apart. Total wait per show fell from 115 s to 22 s |
| Demo voice | Time to render a line vs audio length | First slice done | 1.9–3.7 s per line for 5–8 s of audio on the CPU: faster than real time, but lines must be prepared ahead to meet the 1 s target |
| Laugh detector and live pilots | Detector vs operator agreement | Not built | Room audio is recorded; the detector is future work. Operator keys are the reward (D-57) |

Dropped: switching-penalty ablation (per-bit decisions made it unnecessary); long-form set metrics (word budget,
closer present): the live generator (D-74, D-76) replaced them and they were not run.

## 8. Limitations

- **The simulated room is made up.** Its taste comes from hand-set HumorGen judge scores or from Reddit upvotes, and
  humans and the judge agree only weakly (Exp 10). Exp 13 shows the director still holds under the Reddit taste, but
  upvotes are not laughs in a room. The only real-room check is Exp 22: the reward noise of one live show (0.121)
  fell inside the sim's band.
- **One test listener.** Most live shows had one listener, the author, so there is no audience sample. Ratings per
  setup are 1 to 4 and cannot separate setups (Exp 32).
- **Preference labels are noisy.** The AI judges pick the author's bit about half the time (Exp 36, 37), and the author
  repeats their own pick on 60% of re-ranked pairs (12 of 20). The writer's win over the base (Exp 38) is one rater,
  15 pairs, and may partly be length.
- **Operator keys, not a detector.** The live reward is one person's key press per joke. The room audio is recorded
  but nothing reads it yet.
- **The director picks the attitude, not joke quality.** It chooses a mode per bit; it does not make a joke funnier.
  The writer's quality is a separate question, and only one blind-vote comparison covers it (Exp 38).

Background: [Simulated audience](wiki/simulated-audience.md) (what the sim can't answer);
[rJokes](wiki/rjokes-dataset.md) ("what it can and can't tell us").

## 9. Future work

- A laugh detector on the recorded room audio, then laugh-aware turn-taking.
- A reward model learned from logged shows.
- More live shows with real audiences, enough for confidence intervals.
- Callbacks (step C2).

## 10. Acknowledgements and AI use

Stand-up transcripts came from Scraps from the Loft (scrapsfromtheloft.com), used with the site admin's permission as a local research corpus for studying comedic structure. They were not redistributed or published.


Overview: paragraphs 1–4 written by the author; paragraphs 5–8 (RL loop → what was built →
result → limits) drafted by the AI (Claude) at the author's request, then edited by the author.
The AI (Claude) drafted this report apart from section 1 (the author's own words), the Overview paragraphs listed
above, and the experiment write-ups in [metrics.md](metrics.md). It also wrote the code (simulator, policies, live
show backend and frontend, training and evaluation scripts), the docs, the wiki pages and the notebooks. A second AI
reviewed each pull request. The author made every architecture call and logged it as a decision, ran the Explorer
jobs and the live shows, pressed the reward keys, and ranked the 120 preference pairs and the blind votes. Cited
sources: datasets (rJokes), papers (HumorGen, LoL, Christiano et al. 2017, LinUCB, Thompson tutorial) and the Explorer
cluster (NURC).

## References

Numbered in order of first use. Notes say what each source does and doesn't support.

1. Alter, A. (2026, March 19). Horror novel "Shy Girl" canceled over suspected A.I. use.
   *The New York Times*. https://www.nytimes.com/2026/03/19/books/shy-girl-book-ai.html
   Note: readers flagged the prose first (Reddit, Jan 2026; a YouTube essay with 1.2M views);
   Hachette cancelled the US edition and discontinued the UK one. The author denies using AI
   (blames a freelance editor); the AI-detector evidence was later disputed. Article not read
   directly (paywall); details cross-checked with Wikipedia ("Shy Girl") and Publishers
   Marketplace (2026-03).
2. Glorieux-Stryckman, M. (2026, October 21). Publisher cuts ties with Quebec author after
   saying it found evidence of AI use. *The Canadian Press* (via The Chronicle-Journal).
   https://www.chroniclejournal.com/news/national/quebec/publisher-cuts-ties-with-quebec-author-after-saying-it-found-evidence-of-ai-use/article_41f60777-6d02-5670-8ce7-aee3546f7bee.html
   Note: suspicion began on social media; Boréal cited document metadata and an external
   manuscript analysis, won't reprint. The author denies it; the publisher says it "will likely
   never have a definitive answer."
3. Ajayi, E., & Mitra, P. (2026). HumorGen: Cognitive synergy for humor generation in large language models via
   persona-based distillation. arXiv:2604.09629. https://arxiv.org/abs/2604.09629
   Note: the six comedic personas used as the director's modes, and the judge win rates behind the simulated room's
   `base` taste.
4. Wang, H., et al. (2025). Innovative thinking, infinite humor: Humor research of large language models through
   structured thought leaps. ICLR 2025. arXiv:2410.10370. https://arxiv.org/abs/2410.10370
   Note: thought-leap reasoning and a frozen pairwise judge for online DPO; it does not classify personas.
5. Christiano, P., Leike, J., Brown, T., Martic, M., Legg, S., & Amodei, D. (2017). Deep reinforcement learning from
   human preferences. NeurIPS 2017. arXiv:1706.03741. https://arxiv.org/abs/1706.03741
   Note: learning a reward from pairwise human preferences, the basis for the preference-pair design.
6. Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010). A contextual-bandit approach to personalized news article
   recommendation. WWW 2010. arXiv:1003.0146. https://arxiv.org/abs/1003.0146
   Note: LinUCB, the director's algorithm.
7. Russo, D., Van Roy, B., Kazerouni, A., Osband, I., & Wen, Z. (2018). A tutorial on Thompson sampling. Foundations
   and Trends in Machine Learning. arXiv:1707.02038. https://arxiv.org/abs/1707.02038
   Note: Thompson sampling (LinTS), compared against LinUCB in simulation.
8. Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023). Direct preference
   optimization: Your language model is secretly a reward model. NeurIPS 2023. arXiv:2305.18290.
   https://arxiv.org/abs/2305.18290
   Note: DPO, used to train writers B and C.
9. Weller, O., & Seppi, K. (2020). The rJokes dataset: A large scale humor collection. LREC 2020, 6136–6141.
   https://aclanthology.org/2020.lrec-1.753 (data: https://github.com/orionw/rJokesData)
   Note: used for mode statistics only, never as joke text.
10. Goel, et al. (2024). Automating humor: Joke generation using template extraction and infilling. ICON 2024.
    https://aclanthology.org/2024.icon-1.51/
11. Qwen Team (2025). Qwen3-4B-Instruct-2507 [model]. https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
    Note: the base model of all three writers.
12. hexgrad (2025). Kokoro-82M [text-to-speech model]. https://huggingface.co/hexgrad/Kokoro-82M
    Note: the robot's voice, run locally on the CPU.
13. Scraps from the Loft. Stand-up comedy transcripts. https://scrapsfromtheloft.com
    Note: used locally with the site's permission to study structure; not redistributed.
