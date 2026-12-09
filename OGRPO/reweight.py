"""Rebuild the O-GRPO training set with a different temperature T (cluster, ~/humorgen, login node is fine).

    python -m train.ogrpo_reweight --src /scratch/$USER/humorgen/data/sets/grpo --T 0.5 \
        --dst /scratch/$USER/humorgen/data/sets/grpo_T05

Each row keeps its stored advantage A (the group z-score of its Elo rating). The weight is recomputed within its
prompt group as G * softmax(A / T), the same form as the original set (T = 1), so the mean weight stays 1.
Smaller T puts more of each group's weight on its best jokes: at T = 0.5 a joke one standard deviation above
another gets e^2 = 7.4 times its weight, against e^1 = 2.7 at T = 1.
"""
import argparse
import collections
import json
import math


def reweight(rows: list[dict], T: float) -> list[dict]:
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["prompt_id"]].append(r)
    for g in groups.values():
        top = max(r["advantage"] for r in g)
        e = [math.exp((r["advantage"] - top) / T) for r in g]
        s = sum(e)
        for r, x in zip(g, e):
            r["weight"] = round(len(g) * x / s, 6)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="prefix of <src>_train.jsonl and <src>_eval.jsonl")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--T", type=float, required=True)
    a = ap.parse_args()
    for split in ("train", "eval"):
        rows = reweight([json.loads(l) for l in open(f"{a.src}_{split}.jsonl")], a.T)
        with open(f"{a.dst}_{split}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        w = sorted(r["weight"] for r in rows)
        print(split, len(rows), "weight median", w[len(w) // 2], "max", w[-1],
              "share of weight on top quarter", round(sum(w[-len(w) // 4:]) / sum(w), 3))


if __name__ == "__main__":
    main()
