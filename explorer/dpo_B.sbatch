#!/bin/bash
# Writer B, step 2 (D-123): DPO on Haiku's labelled pairs, starting from the SFT model. After sft_B.sbatch has finished:
#   sbatch explorer/dpo_B.sbatch
# First it merges the SFT adapter into the base (fp16, on the GPU, about a minute) so the DPO adapter sits on the SFT model and
# its reference (adapter off) is the SFT model. Interrupted? Submit the same command again: the merge is skipped when done and
# DPO resumes from its last checkpoint.
# Another writer, same recipe (S2e1D, D-137): ADAPTER=$RUNS/sft_S2_4ep/checkpoint-109 MERGED=$RUNS/merged_S2e1 DATA=data/dpo/train/dpo_S2e1.jsonl OUT=$RUNS/dpo_S2e1 sbatch --job-name=humor-dpo-S2e1 explorer/dpo_B.sbatch
# With a validation file and an epoch curve (D-137): add VAL=data/dpo/train/dpo_S2e1_val.jsonl EPOCHS=3 (eval loss, reward accuracy/margins and
# logps at the end of every epoch; every epoch's checkpoint-N is kept, merge one with ADAPTER=$OUT/checkpoint-N in merge_gguf.sbatch).
# 3 epochs of about 3,700 pairs is about 4.5 h (estimate) inside the 8 h limit and train_dpo's 7.5 h stop; if a job is cut, submit the same
# command again and it resumes from the last epoch checkpoint.
# Unset, every variable keeps B's value, so B's command above is unchanged.
#SBATCH --job-name=humor-dpo-B
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source explorer/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
RUNS=data/dpo/train/runs
ADAPTER="${ADAPTER:-$RUNS/sft_B}"
MERGED="${MERGED:-$RUNS/merged_sft_B}"
[ -f "$MERGED/config.json" ] || python -m explorer.merge_lora --adapter "$ADAPTER" --out "$MERGED" --device cuda
python -m explorer.train_dpo --data "${DATA:-data/dpo/train/dpo_B.jsonl}" --base "$MERGED" --out "${OUT:-$RUNS/dpo_B}" ${VAL:+--val "$VAL"} ${EPOCHS:+--epochs "$EPOCHS"} ${LR:+--lr "$LR"} ${DTYPE:+--dtype "$DTYPE"}
