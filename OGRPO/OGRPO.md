# O-GRPO

Source: HumorGen paper (`PaperRefer.pdf`), §4.3, §5.3 and Appendix H.

## 1. Goal

Make the writer model tell funnier jokes. It learns from jokes we already have and their judge scores. No new jokes are written or judged during training.

## 2. The algorithm

### 2.1 Collect a group

For one context, gather many candidate jokes. The paper uses 24 per prompt.

### 2.2 Rank the group once

The judge compares the jokes two at a time. A Bradley-Terry model turns those wins and losses into one score $r_i$ per joke, reported on the Elo scale.

$$P(A \text{ beats } B) = \frac{1}{1 + 10^{(R_B - R_A)/400}}$$

### 2.3 Score each joke against its own group

$$A_i = \frac{r_i - \mu_{\text{group}}}{\sigma_{\text{group}} + \epsilon}, \qquad \epsilon = 10^{-6}$$

- $A_i > 0$: better than the other jokes for the same context.
- $A_i < 0$: worse than them.
- This makes scores comparable across contexts, even if the judge was harsher on some contexts than others.

### 2.4 Turn scores into weights

$$w_i = \frac{e^{A_i/T}}{\sum_{j=1}^{G} e^{A_j/T}}, \qquad T = 1$$

Better jokes get bigger weights. The weights in one group add up to 1.

### 2.5 Train with the weights

$$\mathcal{L}(\theta) = \sum_{i=1}^{G} w_i \big(-\log \pi_\theta(y_i \mid x)\big)$$

This is ordinary fine-tuning, but each joke counts by its weight. The model learns more from good jokes and less from bad ones.

## 3. Worked example (8 jokes, one prompt)

Prompt: "Denzel Washington reveals he doesn't watch movies anymore"

| Joke | Description | $r_i$ |
| --- | --- | --- |
| 1 | Oscar whispering spoilers | 1053.4 |
| 2 | Plot twists feel like a personal failure | 1053.3 |
| 3 | "I'll gush about _Flight_…" | 1053.1 |
| 4 | GPS that doesn't do directions | 1019.2 |
| 5 | Spoilers for your own life | 981.0 |
| 6 | Saving money on movie tickets | 947.0 |
| 7 | Tired of seeing Denzel on a screen | 946.6 |
| 8 | "film-ing his own life" | 946.5 |

Average:

$$\mu_{\text{group}} = \frac{8000.1}{8} = 1000.01$$

Spread (dividing by $G$; the paper doesn't say whether it uses $G$ or $G-1$):

$$\sigma_{\text{group}} = \sqrt{\frac{17764.5}{8}} = 47.12$$

## 4. How the paper uses it

### 4.1 Data

1,200 prompts × 24 candidates = 28,800 examples. Every candidate is kept, so the model sees good and bad jokes for the same prompt.

### 4.2 Training

- Starts from the SFT model.
- LoRA, r = 16.
- Up to 5 epochs, early stopping with patience 2.

### 4.3 Result

O-GRPO scored **below** both SFT and DPO.

- The paper's reason: most jokes get a negative $A_i$ (median −0.479).
- A likelier reason: every $w_i$ is positive, so bad jokes are never pushed down, only learned less. With $T = 1$, the best joke gets at most about 55× the weight of the worst.

## 5. How to use it in humor-me

### 5.1 Decisions to make first

| Question | Why it matters |
| --- | --- |
| Is a group made of threads or single jokes? | Our generator writes threads of 5 jokes, and one thread is one DPO example (D-110). |
| How many candidates per context do we have? | With too few, "better than average" means little. |
| Which judge does the ranking? | Exp 36 and 37: AI judges don't match your taste, so the model would learn the judge's taste. |
| How many judge calls will it take? | 24 candidates means 276 pairs per context, ×2 if both orders are judged. |

### 5.2 Steps

1. Build groups of candidates per context from the existing pools.
2. Rank each group with the judge and fit Bradley-Terry scores $r_i$.
3. Compute $A_i$ and $w_i$ for each joke.
4. Train from the SFT model with the weighted loss.
5. Compare against writer B in blind votes, with the same bar as Exp 38 (10 of 15).

### 5.3 Existing code

`explorer/build_sets.py` → `ogrpo_rows` on the `model-pipeline` branch already does steps 3 and 4 of 5.2. It is not merged into this branch.

### 5.4 Variants to try (one at a time, after the baseline)

| Variant | Change | Effect |
| --- | --- | --- |
| Lower $T$ | e.g. $T = 0.5$ | Puts more weight on the best jokes. |
| Keep only $A_i > 0$ | Drop below-average jokes | Stops training on bad jokes. |
| Add KL | $+\beta \sum_i \sum_k \mathrm{KL}\big(\pi_\theta \,\|\, \pi_{\text{ref}}\big)$ | Keeps the model close to the start; with LoRA, the reference is just the adapter turned off. |
| Signed advantage | Use $A_i$ instead of $w_i$ as the weight | Actually pushes bad jokes down, like real GRPO. |

## 6. Notes

### 6.1 Why rank in pairs instead of scoring 1–10

A judge answers "which is funnier?" more reliably than "score this joke." Adding the same shift $b$ to every score cancels once you compute $A_i$, so that shift alone is not what makes Elo special.

### 6.2 Time

The trained model speaks on Dec 8.
