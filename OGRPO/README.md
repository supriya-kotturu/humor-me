# OGRPO folder

| File | What it is |
| --- | --- |
| `OGRPO.md` | The method: goal, algorithm, how to use it in humor-me |
| `analyze.py` | Checks 1 and 2 on the existing outputs |
| `results.json` | The numbers `analyze.py` printed (no joke text) |

## 1. What was tested

The O-GRPO model already trained on Explorer on Nov 30 (`/scratch/tingyu.z/humorgen/runs/grpo`).

- Base model: Qwen2.5-7B-Instruct. SFT trains on top of it. DPO and O-GRPO each start from SFT.
- Learning rates match the paper (Table 19): SFT 2e-4, DPO 5e-7, O-GRPO 1e-6.
- Test outputs were already written: 450 one-line jokes and 60 robot bits per model.
- Two AI judges had already compared every pair of models on every prompt, in both orders:
  - Llama-70B, which also ranked the training jokes.
  - Qwen-72B, which did not.

No new jokes were written and no new judge calls were made.

## 2. Results

### 2.1 Check 1: basic checks (no taste needed)

| Model | Words per joke | Passes safety rules | Different openers (of 450) | Words per bit | Bits passing safety |
| --- | --- | --- | --- | --- | --- |
| base | 20 | 79% | 86 | 109 | 62% |
| SFT | 47 | 66% | 284 | 150 | 57% |
| DPO | 59 | 60% | 296 | 166 | 45% |
| O-GRPO | 47 | 71% | 284 | 157 | 57% |

- "Passes safety rules" uses only the show's offline rules (rules-v4). The live show also runs an AI check, which isn't included here.
- Every trained model fails the safety rules more often than base.
- O-GRPO passes more often than SFT and DPO.

### 2.2 Check 2: AI judges, O-GRPO against each model

Win rate: 0.5 means a tie. The range is a 95% interval over prompts.

| O-GRPO vs | Llama-70B, jokes | Qwen-72B, jokes | Qwen-72B, bits |
| --- | --- | --- | --- |
| base | 0.82 (0.79–0.85) better | 0.88 (0.85–0.90) better | 0.89 (0.83–0.95) better |
| SFT | 0.49 (0.46–0.52) no difference | 0.50 (0.46–0.53) no difference | 0.54 (0.47–0.61) no difference |
| DPO | 0.30 (0.27–0.33) worse | 0.27 (0.24–0.30) worse | 0.42 (0.35–0.48) worse |
| paper's O-GRPO | 0.65 (0.62–0.68) better | 0.71 (0.68–0.75) better | not tested |

### 2.3 How much to trust the judges

| Judge | Same pick in both orders | Picks joke B |
| --- | --- | --- |
| Llama-70B | 68% | 65% |
| Qwen-72B | 85% | 51% |

- Llama-70B leans toward whichever joke comes second, so trust Qwen-72B more.
- Both judges agree on every verdict in the jokes column.

## 3. What it means

1. **O-GRPO did nothing beyond SFT.** Both judges call it a tie. That matches the paper, where O-GRPO also failed to beat SFT.
2. **DPO is the funniest by the judges, but it is also the longest.** DPO jokes are 59 words against 47. Judges tend to prefer longer jokes, as Exp 38 found, so part of DPO's win may be length.
3. **O-GRPO's one advantage is safety:** 71% of its jokes pass the rules, against 60% for DPO.
4. **None of this is human taste.** Exp 36 and 37 found that AI judges match the user's picks at about a coin flip.

## 4. How to rerun

```
rsync -e "ssh -i ~/.ssh/tingyu.z-20261027T140545Z" -a \
  tingyu.z@login.explorer.northeastern.edu:/scratch/tingyu.z/humorgen/data/eval/gen \
  "tingyu.z@login.explorer.northeastern.edu:/scratch/tingyu.z/humorgen/data/matches/eval_*" \
  "tingyu.z@login.explorer.northeastern.edu:/scratch/tingyu.z/humorgen/data/matches/bits_*" \
  data/ogrpo/
backend/.venv/bin/python -m OGRPO.analyze
```

| Part | Meaning |
| --- | --- |
| `rsync -a` | Copy files, keeping their structure |
| `-e "ssh -i …"` | Log in to the cluster with your Explorer key |
| `…/eval/gen` | The models' test outputs |
| `…/matches/eval_*`, `bits_*` | The judges' pairwise answers |
| `data/ogrpo/` | Where the files go on the laptop (not committed) |
| `backend/.venv/bin/python` | The backend's Python, which has what the safety rules need |
| `-m OGRPO.analyze` | Run `OGRPO/analyze.py` as a module from the repo root |

## 5. Not done yet

This is not recorded as a numbered experiment. It has no decision-log entry and no notebook section.
