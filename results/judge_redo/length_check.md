# Length check on the Dec 6 leaderboard

Judge Qwen2.5-72B (Llama-3.3-70B in column 5). 450 prompts, 9 models, 16200 pairs, each judged in both orders; 2517 pairs split or tied (half a win each). 95% ranges: 1,000 resamples of prompts, seed 0. Code: `judge_redo/length_check.py`.

## Summary

| Model | Words (mean, median) | Original | Length-matched (≤ 5 words apart) | Length-adjusted | Llama judge |
|---|---|---|---|---|---|
| ours_dpo | 61.4, 59 | 1322 (1301–1345) | 1167 (1128–1206) | 1202 (1179–1225) | 1204 (1188–1221) |
| ours_sft | 48.0, 47 | 1112 (1094–1132) | 1039 (1010–1067) | 1058 (1038–1076) | 1061 (1046–1076) |
| ours_grpo | 47.7, 47 | 1110 (1090–1131) | 1039 (1008–1070) | 1056 (1036–1075) | 1048 (1032–1064) |
| qwen80n | 25.9, 24 | 1092 (1076–1108) | 1276 (1241–1311) | 1211 (1190–1231) | 1251 (1234–1267) |
| paper_dpo | 45.3, 44 | 974 (957–991) | 895 (865–921) | 910 (891–928) | 930 (915–945) |
| paper_sft | 44.5, 41 | 949 (931–965) | 868 (840–892) | 889 (869–908) | 907 (892–921) |
| paper_grpo | 40.3, 38 | 927 (910–946) | 893 (865–918) | 900 (881–918) | 927 (912–944) |
| qwen32 | 19.5, 19 | 795 (777–814) | 974 (947–1005) | 933 (912–954) | 900 (885–915) |
| base | 20.7, 20 | 720 (697–741) | 850 (816–881) | 843 (822–866) | 771 (754–788) |

- Length-matched pairs: 2845 of 16200.
- Length term: gamma = 0.0492 per word (95% range 0.0446 to 0.0542), in log-odds: each extra word in a joke changes its odds of winning by this much.
- Kendall tau between the Llama and Qwen2.5-72B rankings: 0.778.

**Original: overlapping ranges** (5 of 36 model pairs; all others are separated): ours_sft ~ ours_grpo, ours_sft ~ qwen80n, ours_grpo ~ qwen80n, paper_dpo ~ paper_sft, paper_sft ~ paper_grpo.

**Length-matched: overlapping ranges** (7 of 36 model pairs; all others are separated): ours_grpo ~ ours_sft, paper_dpo ~ paper_grpo, paper_dpo ~ paper_sft, paper_dpo ~ base, paper_grpo ~ paper_sft, paper_grpo ~ base, paper_sft ~ base.

**Length-adjusted: overlapping ranges** (7 of 36 model pairs; all others are separated): qwen80n ~ ours_dpo, ours_sft ~ ours_grpo, qwen32 ~ paper_dpo, qwen32 ~ paper_grpo, paper_dpo ~ paper_grpo, paper_dpo ~ paper_sft, paper_grpo ~ paper_sft.

**Llama judge: overlapping ranges** (7 of 36 model pairs; all others are separated): ours_sft ~ ours_grpo, paper_dpo ~ paper_grpo, paper_dpo ~ paper_sft, paper_dpo ~ qwen32, paper_grpo ~ paper_sft, paper_grpo ~ qwen32, paper_sft ~ qwen32.

## Pairs per model pair after length matching

| Model pair | Pairs |
|---|---|
| base vs ours_dpo | 14 |
| base vs ours_grpo | 43 |
| base vs ours_sft | 44 |
| base vs paper_dpo | 34 |
| base vs paper_grpo | 84 |
| base vs paper_sft | 33 |
| base vs qwen32 | 242 |
| base vs qwen80n | 203 |
| ours_dpo vs ours_grpo | 67 |
| ours_dpo vs ours_sft | 69 |
| ours_dpo vs paper_dpo | 60 |
| ours_dpo vs paper_grpo | 44 |
| ours_dpo vs paper_sft | 54 |
| ours_dpo vs qwen32 | 14 |
| ours_dpo vs qwen80n | 23 |
| ours_grpo vs ours_sft | 121 |
| ours_grpo vs paper_dpo | 88 |
| ours_grpo vs paper_grpo | 75 |
| ours_grpo vs paper_sft | 92 |
| ours_grpo vs qwen32 | 45 |
| ours_grpo vs qwen80n | 69 |
| ours_sft vs paper_dpo | 95 |
| ours_sft vs paper_grpo | 72 |
| ours_sft vs paper_sft | 73 |
| ours_sft vs qwen32 | 39 |
| ours_sft vs qwen80n | 59 |
| paper_dpo vs paper_grpo | 129 |
| paper_dpo vs paper_sft | 192 |
| paper_dpo vs qwen32 | 28 |
| paper_dpo vs qwen80n | 61 |
| paper_grpo vs paper_sft | 126 |
| paper_grpo vs qwen32 | 71 |
| paper_grpo vs qwen80n | 100 |
| paper_sft vs qwen32 | 28 |
| paper_sft vs qwen80n | 70 |
| qwen32 vs qwen80n | 184 |
