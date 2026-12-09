"""Step 1 of the judge redo: draw the pairs people vote on and the judges try out.

200 pairs, each from a different prompt's 24-joke pool (data/judge_redo/ranked.jsonl, copied from Explorer):
100 SemEval (headlines and word pairs), 50 robot openers, 50 robot tags or closers. The first 150 (75 / 38 / 37) go to people; all 200 go to the judges.
- The two jokes are picked at random, NOT by the current Llama ranking, so no judge gets pairs chosen by itself.
  Llama's rating gap is stored only to check afterwards that close and clear-cut pairs are both present.
- Half the pairs mix the two writer models (Qwen2.5-32B and Qwen3-Next-80B), half don't: that is what the
  self-family check needs (two of the five judges are those same writer models).
- Both jokes pass the show's offline safety rules, so people never see a joke the show would block.
- Which joke is shown first is random.

Usage (repo root):
    backend/.venv/bin/python -m judge_redo.make_pairs     # -> data/judge_redo/pairs.jsonl (refuses to redraw)
"""
import json
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
DATA = ROOT / "data" / "judge_redo"
OUT = DATA / "pairs.jsonl"
SEED = "judge-redo-v1"
QUOTA = {"semeval": 100, "opener": 50, "tag": 50}  # judges see all
HUMAN = {"semeval": 75, "opener": 38, "tag": 37}  # people see these (the first ones drawn of each kind)
AGE = "young_adults"


def kind_of(item: dict) -> str:
    if item["kind"] != "robot":
        return "semeval"
    return "opener" if item["role"] == "opener" else "tag"  # "tag" also holds the closers: both continue a bit


def load(name):
    return [json.loads(x) for x in open(DATA / name)]


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; the pairs are fixed once drawn (delete it by hand to redraw)")
    from app import safety

    items = {it["id"]: it for f in ("semeval_train.jsonl", "robot_train.jsonl", "robot_tags.jsonl") for it in load(f)}
    pools = {r["prompt_id"]: r["ranked"] for r in load("ranked.jsonl")}
    rng = random.Random(SEED)
    by_kind = {k: [] for k in QUOTA}
    for pid in sorted(pools):
        if len(pools[pid]) == 24:
            by_kind[kind_of(items[pid])].append(pid)

    pairs = []
    for kind, n in QUOTA.items():
        pids = rng.sample(by_kind[kind], len(by_kind[kind]))
        made = 0
        for pid in pids:
            if made == n:
                break
            cross = made % 2 == 0  # alternate: mixed writer models, then same model
            safe = [c for c in pools[pid] if safety.check_rules(c["joke"], AGE).ok]
            elo = {c["cand_id"]: c["elo"] for c in pools[pid]}
            options = [(x, y) for i, x in enumerate(safe) for y in safe[i + 1:] if (x["teacher"] != y["teacher"]) == cross]
            if not options:
                continue
            x, y = rng.choice(options)
            if rng.random() < 0.5:
                x, y = y, x
            made += 1
            pairs.append({"pair_id": f"{kind[0]}{made:03d}", "kind": kind, "human": made <= HUMAN[kind], "prompt_id": pid,
                          "item": items[pid], "a": {k: x[k] for k in ("cand_id", "persona", "teacher", "joke")},
                          "b": {k: y[k] for k in ("cand_id", "persona", "teacher", "joke")},
                          "cross_writer": cross, "llama_gap": round(abs(elo[x["cand_id"]] - elo[y["cand_id"]]), 1),
                          "words": [len(x["joke"].split()), len(y["joke"].split())]})
        if made < n:
            raise SystemExit(f"only {made} usable {kind} prompts")
    with open(OUT, "w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    hum = [p for p in pairs if p["human"]]
    gaps = sorted(p["llama_gap"] for p in hum)
    print(f"{len(pairs)} pairs ({len(hum)} for people) -> {OUT}")
    print(f"Llama gap for people's pairs: quarter points {gaps[len(gaps)//4]}, {gaps[len(gaps)//2]}, {gaps[3*len(gaps)//4]}")


if __name__ == "__main__":
    main()
