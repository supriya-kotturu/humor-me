# Judge redo: summary

Following the plan to redo the judge the HumorGen way (paper App. B and §6.5).
Code: `judge_redo/`. Data (not committed): `data/judge_redo/` on the laptop, `/scratch/tingyu.z/humorgen/data/judge_redo/` on Explorer.

| Step | What | Status |
|---|---|---|
| 0 | Check data sizes | Done |
| 1 | People's pairs and voting form | Pairs and form built; **waiting for voters** |
| 2 | Five judges try the same pairs | **Queued on Explorer** |
| 3 | Pick training and evaluation judges | Waits for steps 1 and 2 |
| 4–7 | Re-rank, rebuild data, retrain, evaluate | Not started (the plan says not before step 3) |

## Step 0: data sizes

**SFT already follows the paper. DPO has 5 extra pairs per 10 prompts, for a stated reason.**

- There are **2,630** prompts, not 1,915: 1,200 SemEval + 715 robot openers + 715 robot tags and closers.
  2 prompts have fewer than 24 jokes (18 and 16); all others have 24.
- **SFT:** exactly 10 rows per prompt. 24,890 train + 1,410 held out = 26,300 = 2,630 × 10. One duplicate row.
- **DPO:** 14,578 pairs (13,804 + 774).
  - SemEval prompts: 5 pairs each, top 5 vs bottom 5, as in the paper (6,000).
  - Robot prompts: best vs worst joke **within each persona**, so 6 pairs each (8,578).
    The cluster's code says why: a robot prompt names the persona, so the chosen and rejected joke must share it.
  - This is the only change from the paper. Keep it, or switch robot prompts to the paper's rule in step 5.
- 5% of prompts are held out to stop training early, in every set.

## Step 1: people's pairs

**How the pairs were drawn** (`judge_redo/make_pairs.py`):
- 200 pairs, each from a different prompt's 24-joke pool: 100 SemEval, 50 robot openers, 50 robot tags or closers.
  The first 150 go to people; all 200 go to the judges.
- The two jokes are picked **at random**, not by Llama's current ranking, so no judge gets pairs it chose itself.
  Close and clear-cut pairs both appear: Llama's rating gap ranges widely (middle half 133–548 points).
- Half the pairs mix the two writer models (Qwen2.5-32B and Qwen3-Next-80B), half don't. That is what the
  self-family check needs.
- Both jokes pass the show's offline safety rules. Which joke is shown first is random.

**The form** (`judge_redo/make_form.py` → `data/judge_redo/form.gs`):
- Three blind Google Forms of 50 pairs each, every part mixing the three kinds. No model, persona or writer names.
- Answers: Joke A, Joke B, Both equal. About 15 minutes per part.
- To make the forms: paste `form.gs` into a new project at script.google.com and run `makeForms`.
- **Needed:** at least 3 voters per part (one person can do several parts).
  Put each part's response CSV in `data/judge_redo/votes/`.

## Step 2: judge tryout

- Judges (all on Explorer already): Llama-3.3-70B, Qwen2.5-72B, Qwen3-235B, Qwen3-Next-80B, Qwen2.5-32B.
- Each judges all 200 pairs in both orders: 400 calls per judge, 2,000 in total.
  Same judge prompt as the cluster's ranking run, ties allowed.
- Jobs `hg_jr_four` (four judges one after another, 1 GPU) and `hg_jr_qwen235` (2 GPUs) are queued.
  The account can queue 8 jobs and run 4; the queue is long and your 3 waiting jobs from Dec 6 come first.

## Judging criteria (the full list, Dec 8)

The full criteria (judge checks J1–J6, agreement between judges K1–K2, match with the paper P1–P3, outcome M1–M4)
are computed by `judge_redo/criteria.py`, tested by `tests/test_judging_criteria.py` (21 tests, all pass), and reported in
`results/judging_criteria_report.md` (numbers in `results/judging_criteria.json`).
Rerun after new data: `python3 -m judge_redo.criteria`.

**Now: 1 pass, 1 report-only, 32 not run.**
- **P1 persona order: pass, but only just** (τ = 0.07). Llama ranks Observer first and Optimist last; the paper has
  Neurotic first and Wordsmith last.
- **P3 O-GRPO scores:** 48.9% below zero (paper 50.5%), middle value +0.03 (paper −0.48).
  The spread of strength scores within a prompt is **1,606 points, against the paper's 107**: our Llama verdicts are far
  more one-sided than the paper's. Worth finding out why before any re-ranking.
- **Qwen3-235B can't run:** it needs two GPUs in one job, and the account allows one (the multi-GPU queue has only old
  V100s). Its checks stay NOT RUN.
- Everything else waits for the judge jobs or the votes.

## Earlier criteria (Dec 8 morning, replaced by the list above)

| # | Criterion | Pass mark | Result |
|---|---|---|---|
| a | Agrees with the people's majority, judge read one order at a time | Low end of the 95% range above 50% | Waits for votes |
| b | Same verdict in both orders (tie rate shown beside it) | ≥ 80% | Waits for step 2 |
| c | Picks the longer joke when people picked the shorter one | No more often than people pick the longer joke | Waits for steps 1 and 2 |
| d | Self-family: on the 100 mixed pairs, share won by the Qwen2.5-32B writer | Qwen2.5 and Qwen3 judges within the range of Llama's and the people's share | Waits for step 2 |

**Choosing (step 3):** keep the judges that pass (a); among them, the best on (b) trains, with (c) and (d) acceptable.
The evaluation judge must be a different model, ideally a different family.

**Limits to keep in mind:**
- At 150 pairs, (a) is uncertain by about ±8 points, so it can rule judges out but rarely rank them.
- Every writer is a Qwen model, and four of the five judges are Qwen. Llama is the only outside check for (d).
- If Llama wins step 3, steps 4–6 aren't needed: its full ranking (about 726,000 matches) already exists.
