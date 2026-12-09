#!/bin/bash
# O-GRPO variants on Explorer (run from ~/humorgen on the login node). Each variant trains 2 epochs on one H200,
# then writes the same 450 jokes and 60 bits as the other models (same seed), then Qwen-72B judges every pair of
#   ours_sft, ours_dpo, ours_grpo and the three variants, both orders.
#
#   grpo_stack       SFT -> DPO -> O-GRPO   (paper weights, T = 1; starts from the DPO model)
#   grpo_sharp       SFT -> O-GRPO, T = 0.5 (87% of weight on each group's top quarter, against 61% at T = 1)
#   grpo_stack_sharp SFT -> DPO -> O-GRPO, T = 0.5
# All other settings are the paper's O-GRPO settings (lr 1e-6 constant, 10 warmup steps, weight decay 0, LoRA r 16).
set -eo pipefail
cd ~/humorgen
D=/scratch/$USER/humorgen/data; P=$D/prompts; R=/scratch/$USER/humorgen/runs; G=$D/eval/gen
python3 -m train.ogrpo_reweight --src $D/sets/grpo --dst $D/sets/grpo_T05 --T 0.5

COMMON="--weighted --lr 1e-6 --scheduler constant_with_warmup --epochs 2 --warmup_steps 10 --weight_decay 0"
train() { sbatch --parsable --time=08:00:00 -J hg_$1 train/slurm/run.sbatch \
  "python -m train.sft --data $2 --base $3 --out $R/$1 $COMMON"; }
t1=$(train grpo_stack       $D/sets/grpo      $R/dpo/merged)
t2=$(train grpo_sharp       $D/sets/grpo_T05 $R/sft/merged)
t3=$(train grpo_stack_sharp $D/sets/grpo_T05 $R/dpo/merged)

EV="--prompts $P/htb.jsonl $P/semeval_test50.jsonl --out $G --bits $P/robot_eval.jsonl"
gen() { sbatch --parsable -J hg_gen_$1 --dependency=afterok:$2 train/slurm/run.sbatch \
  "python -m train.eval_generate --name $1 --model $R/$1/merged $EV"; }
g1=$(gen grpo_stack $t1); g2=$(gen grpo_sharp $t2); g3=$(gen grpo_stack_sharp $t3)

M=RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic
SYS="ours_sft ours_dpo ours_grpo grpo_stack grpo_sharp grpo_stack_sharp"
J=$(for s in $SYS; do printf "$G/$s.jsonl "; done); JB=$(for s in $SYS; do printf "$G/$s.bits.jsonl "; done)
judge() { sbatch --parsable -p gpu --time=04:00:00 -J hg_judge_$1 --array=0-$(($2-1)) --dependency=afterok:$g1:$g2:$g3 \
  train/slurm/run.sbatch "python -m train.judge --model $M --judge qwen72 --both_orders --prompts $3 --cands $4 \
  --shard \$SHARD --nshards \$NSHARDS --out $D/matches/$1_qwen72_\$SHARD.jsonl"; }
j1=$(judge variants 2 "$P/htb.jsonl $P/semeval_test50.jsonl" "$J")
j2=$(judge variants_bits 1 "$P/robot_eval_bits.jsonl" "$JB")
echo "train $t1 $t2 $t3 | gen $g1 $g2 $g3 | judge $j1 $j2"
