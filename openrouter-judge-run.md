# Judge tryout on OpenRouter (Dec 8)

## The problem

- We are redoing the joke judge the way the HumorGen paper does (`references/md/2604-09629v3.md`, App. B).
  The paper ranks training jokes with **Llama-3.3-70B** and checks the ranking with **Qwen2.5-72B**.
- Before trusting a judge, we test it on 200 joke pairs, each shown in both orders (the "tryout").
  The checks and pass marks are fixed in advance (`judge_redo/criteria.py`):
  - **J1:** picks the same joke when the two swap places, at least 80% of pairs.
  - **J2:** picks the joke shown second 40–60% of the time.
  - **J3, J4:** length bias and agreement with people (need the human votes).
  - **J6:** doesn't favor jokes from its own model family (within 5 points of Llama).
- The cluster queue was days long, so the tryout moved to OpenRouter, a paid service that runs the same models.

## What was done

1. **OpenRouter judge** (`judge_redo/openrouter_judge.py`):
   - The cluster judge's exact prompt, temperature 0, answers A / B / T.
   - Both orders for every pair; the same output format as the cluster.
   - Retries when the service is slow or the connection drops, and resumes without paying twice.
2. **Spending guard** (`judge_redo/cost_guard.py`): stops at $5.00 in total.
3. **Tests:** 15 tests with a fake OpenRouter (`tests/test_cost_guard.py`), all pass.
4. **Models and providers** (`results/judge_redo/openrouter_models.md`), all FP8 like the cluster:

   | Judge | Provider used | Probabilities |
   |---|---|---|
   | Llama-3.3-70B | AkashML, Parasail | Yes |
   | Qwen2.5-72B | DeepInfra (the only one) | No: the answer letter decides |
   | Qwen3-Next-80B | Parasail | Yes |
   | Qwen2.5-32B | Not on OpenRouter | Still on the cluster |

   Cloudflare was excluded: it claims to return probabilities but returned none.
5. **Ran 400 calls for each of the three judges** (1,200 in total). The run stopped once when the laptop went offline
   and resumed later. Every pair has both orders.
6. **Checked OpenRouter against the cluster:** the cluster's own Llama job finished too. The two Llama copies gave the
   same answer on **392 of 400** calls, so OpenRouter's copy behaves like the one that ranked our training jokes.
7. **Scored everything** with `python3 -m judge_redo.criteria`.

**Cost: $0.06** in total.

## Results

| Check | Pass mark | Llama-3.3-70B (paper's main judge) | Qwen2.5-72B (paper's second judge) | Qwen3-Next-80B |
|---|---|---|---|---|
| J1: same pick in both orders | ≥ 80% | **58.5%** (51.5–65.5%) FAIL | **83.0%** (77.5–88.0%) PASS | **52.5%** (45.0–60.0%) FAIL |
| J2: picks the joke shown second | 40–60% | **69.8%** FAIL | **53.5%** PASS | **73.8%** FAIL |
| J6: favors its own family | within 5 points | PASS (no Llama-written jokes) | PASS (0 points) | PASS (0.5 points) |
| J3, J4: length and agreement with people | — | NOT RUN: no votes yet | NOT RUN | NOT RUN |
| For reference: picks the longer joke | — | 56% | 71% | 52% |

Ranges in brackets are 95% ranges. Qwen3-235B can't run on our cluster account, and Qwen2.5-32B is still in the cluster
queue: both NOT RUN. Full table: `results/judging_criteria_report.md`.

### What it means

1. **The paper's main judge fails the order checks.** Llama changes its pick in 4 of 10 pairs just because the order
   flips, and favors whichever joke comes second. Qwen3-Next-80B is worse.
2. **The paper's second judge passes them.** Qwen2.5-72B keeps its pick in 83% of pairs and shows no position lean.
   But it picks the longer joke 71% of the time. Whether that's a fault depends on the votes (check J3).
3. **No judge favors its own family.** All three judges prefer jokes from the Qwen3-Next-80B writer about 75% of the
   time, whatever their own family.
4. **Nothing is chosen yet.** The rule is: Llama trains and Qwen2.5-72B evaluates, if both pass. Llama already fails
   J1 and J2, and J3 and J4 wait for the votes. So we stop before re-ranking, as the criteria say.

## Decisions for you

1. **Llama fails the order checks.** Follow the paper anyway (its full ranking already exists, so nothing needs
   re-ranking), or treat this as a finding and stop?
2. **Votes:** send the form (`data/judge_redo/form.gs`) to unlock J3 and J4.
3. **Leftover cluster jobs:** Llama is done, and Qwen2.5-72B and Qwen3-Next-80B are done on OpenRouter. Cancel their
   remaining cluster copies? Keep the Qwen2.5-32B jobs, since it isn't on OpenRouter.

## Note for the paper

The tryout used OpenRouter's hosted FP8 copies; the training ranking used the cluster's FP8 copy. For Llama the two
agree on 392 of 400 calls.
