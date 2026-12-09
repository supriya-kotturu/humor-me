"""Exp 51 (D-142): do people pick S2-with-one-epoch-then-DPO or B? Blind written pairs in a Google Form, sent to classmates.
The form is built outside the repo (D-142, like Exp 39's); this module freezes the pairs and scores the answers.

12 pairs, each one eval prompt written by both writers (their first clean thread, the tournament's rule): 9 everyday topics and
3 headlines, from prompts where neither bit mentions hardware or a percentage, in a seeded order; which writer is "Bit 1" is seeded per pair. Answers: Bit 1, Bit 2, or Both equal.
The bar is fixed before the first vote (D-142): S2-with-one-epoch-then-DPO replaces B as the default writer when it wins at least 60% of the votes that
are not ties. Fewer than MIN_VOTES decided votes: no verdict, B stays.

Usage (laptop):
    python -m sim.writer_vote make     # -> local/forms/writer-vote-B-S2-with-one-epoch-then-DPO-key.json; refuses to redo a made plan
    python -m sim.writer_vote score --csv <A.csv> --csv <B.csv> [--record]   # -> reports/metrics/writer_vote.json (counts only)
"""
import argparse
import csv
import datetime
import hashlib
import json
import math
import pathlib
import random
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from sim import cache  # noqa: E402
from sim import dpo_pairs as dp  # noqa: E402
from sim import s2_data as s2  # noqa: E402
from sim import s2_eval as se  # noqa: E402
from sim.evaluate_safety import wilson  # noqa: E402
from sim.material import HARDWARE_WORDS  # noqa: E402

NAME = "writer_vote"
WRITERS = {"B": "humor-qwen3-B", "S2-with-one-epoch-then-DPO": "humor-qwen3-S2-with-one-epoch-then-DPO"}
CHALLENGER, DEFAULT = "S2-with-one-epoch-then-DPO", "B"
N_PAIRS = 12
HALVES = {"topic": 9, "headline": 3}  # a live show with everyday material has headlines on 2 of 8 bits (D-134); the user, 2026-12-05
SEED = "vote-B-S2-with-one-epoch-then-DPO-v2"  # v1 (8 headlines, no topic filter) was redrawn before anyone saw it
PERCENT = re.compile(r"\d+(?:\.\d+)?\s*%|\bpercent\b", re.I)
BAR = 0.60  # share of decided votes S2-with-one-epoch-then-DPO needs (D-142, fixed 2026-12-05 before any vote)
MIN_VOTES = 60  # decided votes below this: no verdict (D-142)
# The form contract scoring relies on: one question per pair titled COLUMN; version A answers CHOICES with the bits in key order,
# version B answers CHOICES_FLIPPED with each pair's bits swapped. Both equal is a tie.
CHOICES = ("Bit 1", "Bit 2", "Both equal")  # version A: bits shown in key order
CHOICES_FLIPPED = ("Bit A", "Bit B", "Both equal")  # version B: each pair's bits swapped, so each writer is first in one version
SIDE_OF = {"Bit 1": "side1", "Bit 2": "side2", "Bit A": "side2", "Bit B": "side1"}  # the label says which version it came from
COLUMN = "Pair {n}: which is funnier?"


FORMS = ROOT / "local" / "forms"  # the form and its key stay local, not in the repo (the user, 2026-12-05)
KEY_NAME = "writer-vote-B-S2-with-one-epoch-then-DPO-key.json"
SKIP_NAME = "writer-vote-skip-names.txt"  # names whose entries don't count (the user's own: not blind, D-142)


# --- the plan ------------------------------------------------------------------------------------------------------------

def on_topic(lines: list[str]) -> bool:
    """No line with a hardware word (Exp 33's list, an upper bound: "data" in any sense counts) or a percentage."""
    return not any(HARDWARE_WORDS.search(x) or PERCENT.search(x) for x in lines)


def eligible(root: pathlib.Path, prompts: list[dict]) -> tuple[list[tuple[dict, dict]], dict]:
    """Prompts where both writers have a clean thread that stays on topic, and each writer's off-topic rate over the
    prompts where both have a clean thread. The filter hides that difference from the vote, so it is reported beside it."""
    usable, off, both = [], {k: 0 for k in WRITERS}, 0
    for p in sorted(prompts, key=lambda p: p["id"]):
        lines = {k: se.first_thread(se.bit_of(root, w, p)) for k, w in WRITERS.items()}
        if not all(lines.values()):
            continue
        both += 1
        ok = {k: on_topic(v) for k, v in lines.items()}
        for k, v in ok.items():
            off[k] += not v
        if all(ok.values()):
            usable.append((p, lines))
    return usable, {"clean_both": both, "off_topic": off}


def plan(root: pathlib.Path, prompts: list[dict], halves: dict = HALVES, seed: str = SEED) -> list[dict]:
    """The pairs: per half (everyday topic, headline), on-topic prompts in a seeded order, first k; then the pairs in a
    seeded order and each pair's sides seeded."""
    usable, _ = eligible(root, prompts)
    rng = random.Random(seed)
    picked = []
    for half, k in halves.items():
        pool = [(p["id"], lines) for p, lines in usable if p.get("half") == half]
        rng.shuffle(pool)
        picked += [(half, pid, lines) for pid, lines in pool[:k]]
    rng.shuffle(picked)
    out = []
    for i, (half, pid, lines) in enumerate(picked, 1):
        side1 = rng.choice(sorted(WRITERS))
        side2 = next(k for k in WRITERS if k != side1)
        out.append({"pair": i, "id": pid, "half": half, "side1": side1, "side2": side2, "bit1": lines[side1], "bit2": lines[side2]})
    return out


def make(root: pathlib.Path, prompts: list[dict], out=print, forms: pathlib.Path = FORMS) -> pathlib.Path:
    key_path = forms / KEY_NAME
    if key_path.exists():
        raise SystemExit(f"{key_path} exists: the plan is frozen once made (D-142). Delete it only if no one has seen the form")
    pairs = plan(root, prompts)
    if len(pairs) < N_PAIRS:
        raise SystemExit(f"only {len(pairs)} prompts have an on-topic clean thread from both writers; need {HALVES}")
    forms.mkdir(parents=True, exist_ok=True)
    key = {"seed": SEED, "bar": BAR, "min_votes": MIN_VOTES, "prompts_sha8": se.eval_sha(prompts), "halves": HALVES,
           "filter": "no line with a hardware word or a percentage, in either bit", "rates": eligible(root, prompts)[1],
           "pairs": [{k: p[k] for k in ("pair", "id", "half", "side1", "side2")} for p in pairs]}
    key_path.write_text(json.dumps(key, indent=1), encoding="utf-8")
    out(f"{len(pairs)} pairs; S2-with-one-epoch-then-DPO is Bit 1 in {sum(p['side1'] == CHALLENGER for p in pairs)}. Wrote {key_path}")
    return key_path


# --- the numbers ---------------------------------------------------------------------------------------------------------

def name_key(row: dict) -> str:
    """The optional name, normalised (case, spaces), or "" when blank or the column is missing. Any column with "name" in
    its header counts, so the editor's exact wording doesn't matter."""
    col = next((c for c in row if c and "name" in c.lower() and not c.startswith("Pair ")), None)
    return norm(row.get(col) or "") if col else ""


def stamp(row: dict) -> datetime.datetime | None:
    try:
        return datetime.datetime.strptime((row.get("Timestamp") or "").strip(), "%m/%d/%Y %H:%M:%S")
    except ValueError:
        return None


def norm(name: str) -> str:
    return " ".join(name.split()).casefold()


def skip_names(path: pathlib.Path) -> set[str]:
    """Names left out of the count, one per line (# comments allowed). Kept local: names never enter the repo."""
    if not path.exists():
        return set()
    return {norm(x.split("#")[0]) for x in path.read_text(encoding="utf-8").splitlines() if norm(x.split("#")[0])}


def responses(csv_paths, n_pairs: int, skip: set[str] = frozenset()) -> tuple[list[dict[int, str]], int, int]:
    """One dict per person (pair -> choice), how many repeat entries were dropped and how many entries were skipped by
    name. A name seen before, in either version's sheet, keeps only its earliest entry (D-142); blank names are never
    merged. Entries whose name is in `skip` are left out (the user's own vote: not blind, D-142). Blank answers are left
    out. Names stay in the sheets: nothing here returns them."""
    rows = []
    for path in [csv_paths] if isinstance(csv_paths, (str, pathlib.Path)) else csv_paths:
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows += list(csv.DictReader(f))
    if all(stamp(r) for r in rows):
        rows.sort(key=stamp)  # stable: file order breaks ties
    skip = {norm(x) for x in skip}
    skipped = sum(name_key(r) in skip for r in rows if name_key(r))
    rows = [r for r in rows if not (name_key(r) and name_key(r) in skip)]
    seen, kept = set(), []
    for r in rows:
        k = name_key(r)
        if k and k in seen:
            continue
        seen.add(k) if k else None
        kept.append(r)
    answers = [{n: r[COLUMN.format(n=n)].strip() for n in range(1, n_pairs + 1) if (r.get(COLUMN.format(n=n)) or "").strip()} for r in kept]
    return answers, len(rows) - len(kept), skipped


def read_answers(csv_paths, n_pairs: int, skip: set[str] = frozenset()) -> list[dict[int, str]]:
    return responses(csv_paths, n_pairs, skip)[0]


def p_meets_bar(p: float, n: int, bar: float = BAR) -> float:
    """Chance that n decided votes from a writer truly preferred with probability p reach the bar."""
    k0 = math.ceil(bar * n - 1e-9)
    return sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(k0, n + 1))


def score(csv_paths, key: dict, skip: set[str] = frozenset()) -> dict:
    pairs = {p["pair"]: p for p in key["pairs"]}
    raters, dropped, skipped = responses(csv_paths, len(pairs), skip)
    wins = losses = ties = 0
    per_rater = []
    for ans in raters:
        w = l = t = 0
        for n, choice in ans.items():
            if choice == "Both equal":
                t += 1
                continue
            side = SIDE_OF.get(choice)
            if side is None:
                raise SystemExit(f"unknown answer {choice!r} for pair {n}")
            if pairs[n][side] == CHALLENGER:
                w += 1
            else:
                l += 1
        wins, losses, ties = wins + w, losses + l, ties + t
        per_rater.append({"S2-with-one-epoch-then-DPO": w, "B": l, "equal": t})
    n = wins + losses
    share = wins / n if n else None
    verdict = ("too few votes: B stays" if n < key["min_votes"] else
               "bar met: S2-with-one-epoch-then-DPO becomes the default" if share >= key["bar"] else "bar not met: B stays")
    raters_lean = sum(r["S2-with-one-epoch-then-DPO"] > r["B"] for r in per_rater), sum(r["B"] > r["S2-with-one-epoch-then-DPO"] for r in per_rater)
    return {"raters": len(raters), "votes": n + ties, "decided": n, "S2-with-one-epoch-then-DPO_wins": wins, "B_wins": losses, "equal": ties,
            "S2-with-one-epoch-then-DPO_share": round(share, 4) if share is not None else None, "ci95": [round(x, 4) for x in wilson(wins, n)] if n else None,
            "bar": key["bar"], "min_votes": key["min_votes"], "verdict": verdict,
            "raters_leaning": {"S2-with-one-epoch-then-DPO": raters_lean[0], "B": raters_lean[1], "even": len(per_rater) - sum(raters_lean)},
            "per_rater": per_rater, "pairs": len(pairs), "repeats_dropped": dropped, "skipped_by_name": skipped,
            "note": "Votes from one person are alike, so the interval treats them as independent and is too narrow; read raters_leaning beside it."}


def digest(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()[:8]


def run(key_digest: str = "", answers_digest: str = "") -> dict:
    return score(SOURCE["csv"], SOURCE["key"], SOURCE["skip"])


SOURCE: dict = {}  # set by the CLI: a path is not a param, it changes with the machine


def stored() -> dict | None:
    path = cache.METRICS / f"{NAME}.json"
    return json.loads(path.read_text(encoding="utf-8"))["results"] if path.exists() else None


def table(r: dict) -> str:
    ci = "n/a" if not r["ci95"] else f"{r['ci95'][0]:.0%} to {r['ci95'][1]:.0%}"
    share = "n/a" if r["S2-with-one-epoch-then-DPO_share"] is None else f"{r['S2-with-one-epoch-then-DPO_share']:.0%}"
    lean = r["raters_leaning"]
    return (f"{r['raters']} people ({r.get('repeats_dropped', 0)} repeat entries dropped, {r.get('skipped_by_name', 0)} skipped by name), {r['votes']} votes: S2-with-one-epoch-then-DPO {r['S2-with-one-epoch-then-DPO_wins']}, B {r['B_wins']}, equal {r['equal']}.\n"
            f"S2-with-one-epoch-then-DPO's share of decided votes: {share} (95% Wilson {ci}); bar {r['bar']:.0%} of at least {r['min_votes']} decided votes.\n"
            f"People leaning S2-with-one-epoch-then-DPO / B / even: {lean['S2-with-one-epoch-then-DPO']} / {lean['B']} / {lean['even']}.\n"
            f"Verdict: {r['verdict']}.")


def main(argv=None, root: pathlib.Path | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m sim.writer_vote", description=__doc__.split("\n")[0])
    ap.add_argument("sub", choices=("make", "score", "power"))
    ap.add_argument("--csv", action="append", help="one per form version")
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args(argv)
    root = root or s2.DATA
    if a.sub == "power":
        for n in (36, 60, 85, 120):
            print(f"{n} decided votes: reach the bar {', '.join(f'p={p}: {p_meets_bar(p, n):.0%}' for p in (0.5, 0.6, 0.65, 0.7))}")
        return
    if a.sub == "make":
        make(root, se.pool_eval(root))
        return
    if not a.csv:
        raise SystemExit("score needs --csv (the form's responses, downloaded as CSV)")
    key = json.loads((FORMS / KEY_NAME).read_text(encoding="utf-8"))
    SOURCE.update(csv=[pathlib.Path(c) for c in a.csv], key=key, skip=skip_names(FORMS / SKIP_NAME))
    if a.record:
        answers = read_answers(SOURCE["csv"], len(key["pairs"]), SOURCE["skip"])
        res = cache.run_or_load(NAME, run, rerun=True, key_digest=digest(key), answers_digest=digest(answers))
    else:
        res = score(SOURCE["csv"], key, SOURCE["skip"])
    print(table(res))


if __name__ == "__main__":
    main()
