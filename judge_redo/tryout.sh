#!/bin/bash
# Step 2 of the judge redo: four judges each judge the 200 pairs in both orders (400 calls each), on Explorer.
# Uses the cluster's own judge (~/humorgen/train/judge.py: same prompt as the ranking run, temperature 0, A / B / tie).
# Each pair is its own two-joke group, so the judge's "every pair in the group" is exactly that one pair.
# One short job per judge (45 minutes), so the scheduler can fit them into gaps sooner.
# Qwen3-235B is left out: it needs two GPUs in one job, and the account's GPU queue allows one.
#   bash tryout.sh            (run on the login node from /scratch/$USER/humorgen/data/judge_redo/)
cd ~/humorgen
D=/scratch/$USER/humorgen/data/judge_redo
for spec in "llama70 RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic" "qwen72 RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic" \
            "qn80 Qwen/Qwen3-Next-80B-A3B-Instruct-FP8" "q32 Qwen/Qwen2.5-32B-Instruct"; do
  set -- $spec
  sbatch --parsable -p gpu --gres=gpu:h200:1 --time=00:45:00 -J hg_jr_$1 train/slurm/run.sbatch \
    "python -m train.judge --model $2 --judge $1 --prompts $D/tryout_prompts.jsonl --cands $D/tryout_cands.jsonl --both_orders --out $D/tryout_$1.jsonl"
done
