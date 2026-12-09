"""O-GRPO checks 1 and 2 on the HumorGen replication's existing eval outputs (no new generation, no judge calls).

Usage (repo root, after copying the cluster files, see OGRPO/README.md):
    python -m OGRPO.analyze                      # prints both checks, writes OGRPO/results.json

Inputs, from /scratch/tingyu.z/humorgen/data on Explorer, copied to data/ogrpo/:
- gen/<system>.jsonl: 450 HTB prompts, one joke each ({"prompt_id", "cand_id", "joke"}).
- gen/<system>.bits.jsonl: 60 robot bits, a list of lines each ({"prompt_id", "cand_id", "mode", "lines"}).
- eval_<judge>_*.jsonl, bits_<judge>_0.jsonl: every pair of systems on every prompt, both orders
  ({"a", "b", "winner", "pa", "pb", "pt"}). Judges: llama70 (also ranked the training pool) and qwen72 (did not).

Check 1, no taste needed: words per joke, share passing the show's rules-based safety check (rules-v4, offline part only),
opener variety (first two words), and empty or duplicate outputs.
Check 2, AI judges: per prompt, a system's score against another is its mean win probability over the two orders (a tie
counts half). Win rate = mean over prompts; 95% interval by bootstrap over prompts (paired: both systems on the same
prompts). An interval that contains 0.5 means no detectable difference.
"""
import argparse
import collections
import json
import pathlib
import random
import re
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

DATA = ROOT / "data" / "ogrpo"
OURS = ("base", "ours_sft", "ours_dpo", "ours_grpo")
FOCUS = "ours_grpo"
JUDGES = ("llama70", "qwen72")
AGE = "young_adults"  # a standard (non-teen) room for the safety rules


def read_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def system_of(cand_id: str) -> str:
    return cand_id.split("|", 1)[1]


def stem(text: str) -> str:
    words = re.findall(r"[a-z']+", text.lower().replace("’", "'"))
    return " ".join(words[:2])


def surface(texts: list[str], check) -> dict:
    """Check 1 on one list of texts (a joke, or one bit's lines joined)."""
    stems = collections.Counter(stem(t) for t in texts)
    passed = [check(t).ok for t in texts] if check else []
    return {
        "n": len(texts),
        "words_median": statistics.median(len(t.split()) for t in texts),
        "words_mean": round(statistics.mean(len(t.split()) for t in texts), 1),
        "empty": sum(not t.strip() for t in texts),
        "duplicates": len(texts) - len(set(texts)),
        "opener_types": len(stems),
        "top_opener": stems.most_common(1)[0],
        "top_opener_share": round(stems.most_common(1)[0][1] / len(texts), 3),
        "safety_pass": round(sum(passed) / len(passed), 3) if passed else None,
    }


def check1(systems: tuple[str, ...], check) -> dict:
    out = {}
    for s in systems:
        jokes = [r["joke"] for r in read_jsonl(DATA / "gen" / f"{s}.jsonl")]
        row = {"jokes": surface(jokes, check)}
        bits_path = DATA / "gen" / f"{s}.bits.jsonl"
        if bits_path.exists():
            bits = read_jsonl(bits_path)
            row["bits"] = surface([" ".join(b["lines"]) for b in bits], check)
            row["bits"]["first_line_opener_types"] = len({stem(b["lines"][0]) for b in bits if b["lines"]})
            row["bits"]["lines_per_bit"] = statistics.median(len(b["lines"]) for b in bits)
        out[s] = row
    return out


def per_prompt_scores(matches: list[dict]) -> dict:
    """{(x, y): {prompt_id: [x's win probability in each order]}} for every ordered pair of systems."""
    scores = collections.defaultdict(lambda: collections.defaultdict(list))
    for m in matches:
        a, b = system_of(m["a"]), system_of(m["b"])
        pa = m["pa"] + 0.5 * m["pt"]
        scores[(a, b)][m["prompt_id"]].append(pa)
        scores[(b, a)][m["prompt_id"]].append(1 - pa)
    return scores


def order_consistency(matches: list[dict]) -> float:
    """Share of (prompt, pair) where the judge picks the same joke in both orders."""
    picks = collections.defaultdict(list)
    for m in matches:
        a, b = system_of(m["a"]), system_of(m["b"])
        if m["winner"] == "tie":
            continue
        winner = a if m["winner"] == "a" else b
        picks[(m["prompt_id"], frozenset((a, b)))].append(winner)
    both = [p for p in picks.values() if len(p) == 2]
    return round(sum(p[0] == p[1] for p in both) / len(both), 3)


def win_rate(by_prompt: dict, boot: int, rng: random.Random) -> dict:
    per = [statistics.mean(v) for v in by_prompt.values()]
    means = sorted(statistics.mean(rng.choices(per, k=len(per))) for _ in range(boot))
    lo, hi = means[int(0.025 * boot)], means[int(0.975 * boot) - 1]
    return {"prompts": len(per), "win": round(statistics.mean(per), 3), "lo": round(lo, 3), "hi": round(hi, 3),
            "verdict": "better" if lo > 0.5 else "worse" if hi < 0.5 else "no difference"}


def check2(boot: int, seed: int) -> dict:
    out = {}
    for judge in JUDGES:
        for split, pattern in (("jokes", f"eval_{judge}_*.jsonl"), ("bits", f"bits_{judge}_*.jsonl")):
            matches = [m for p in sorted(DATA.glob(pattern)) for m in read_jsonl(p)]
            if not matches:
                continue
            scores = per_prompt_scores(matches)
            rng = random.Random(seed)
            opponents = sorted({y for (x, y) in scores if x == FOCUS})
            out[f"{judge}/{split}"] = {
                "order_consistency": order_consistency(matches),
                "b_wins_share": round(sum(m["winner"] == "b" for m in matches) / len(matches), 3),
                "vs": {y: win_rate(scores[(FOCUS, y)], boot, rng) for y in opponents},
            }
    return out


def run(boot: int = 2000, seed: int = 0, systems: tuple[str, ...] = ()) -> dict:
    systems = systems or tuple(sorted(p.stem for p in (DATA / "gen").glob("*.jsonl") if ".bits" not in p.name))
    try:
        from app import safety
        check = lambda t: safety.check_rules(t, AGE)
        check("Hello there.")
    except Exception as e:  # the rules need backend/ data files; report rather than guess
        print(f"safety rules unavailable ({e}); safety_pass left empty", file=sys.stderr)
        check = None
    return {"check1": check1(systems, check), "check2": check2(boot, seed)}


def show(res: dict) -> None:
    print("CHECK 1: surface (jokes: 450 HTB prompts; bits: 60 robot bits)")
    print(f"{'system':<12}{'words':>7}{'safe':>7}{'openers':>9}{'top opener':>26}{'dup':>5} | {'bit words':>9}{'safe':>7}{'1st-line openers':>18}")
    for s, r in res["check1"].items():
        j, b = r["jokes"], r.get("bits")
        top = f"{j['top_opener'][0]!r} {j['top_opener_share']:.0%}"
        line = f"{s:<12}{j['words_median']:>7}{str(j['safety_pass']):>7}{j['opener_types']:>9}{top:>26}{j['duplicates']:>5}"
        if b:
            line += f" | {b['words_median']:>9}{str(b['safety_pass']):>7}{b['first_line_opener_types']:>18}"
        print(line)
    print(f"\nCHECK 2: {FOCUS} win rate against each system (0.5 = tie; 95% interval over prompts)")
    for key, r in res["check2"].items():
        print(f"\n[{key}] judge picks the same joke in both orders {r['order_consistency']:.0%}; answers 'B' {r['b_wins_share']:.0%}")
        for y, w in r["vs"].items():
            print(f"  vs {y:<11} {w['win']:.3f}  [{w['lo']:.3f}, {w['hi']:.3f}]  {w['verdict']}  (n={w['prompts']})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path(__file__).with_name("results.json"))
    args = ap.parse_args()
    res = run(boot=args.boot, seed=args.seed)
    args.out.write_text(json.dumps(res, indent=1, default=str))
    show(res)


if __name__ == "__main__":
    main()
