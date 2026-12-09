"""Exp 49 (D-139): rank S2e1 against every other writer with a Claude judge, since the user dropped all human votes (2026-12-04).

A star tournament: S2e1 against each of A, B, C, S, S2, S2e4 (and S2e1D and S2-with-one-epoch-then-DPO, DPO epochs 1 and 2, once their bits exist) on S2's 60 eval prompts. Per prompt each
writer's first clean thread (the bench's rule, `s2_eval.first_thread`); a prompt where either writer has none is skipped and counted.
The judge is Exp 37's, call for call: the same system prompt, the 60 teach pairs from the user's ranking, the same schema and the same
digest, both orders. A pair counts only when both orders name the same writer; the rest are "inconsistent". Reported results, no
adoption gate: the demo writer is the user's call.

Usage (laptop; the bench's eval bits for every writer must exist first, see `sim/s2_eval.py`; `data/dpo` is the ranking, `data/dpo-s2` the bits):
    python -m sim.writer_tourney judge --model opus --env-file backend/.env          # prints calls and cost, spends nothing
    python -m sim.writer_tourney judge --model opus --yes --env-file backend/.env    # spends; resumable, cached, at most 4 calls at once
    python -m sim.writer_tourney judge --model haiku --yes --env-file backend/.env   # circular: B was DPO'd toward Haiku's picks, S2's SFT data was chosen by Haiku
    python -m sim.writer_tourney score [--model opus|haiku] [--record]               # -> reports/metrics/writer_tourney[_haiku].json (counts only, no text)

Caveats (D-139, also in the record): this judge failed the user-taste gate (Haiku 52%, Opus 47% on the user's pairs, Exp 36 and 37), so the
ranking is Claude's taste, not the user's. Opus and Haiku agree with each other on 78%. Judges may favour length: the record carries each
writer's mean words per thread and how often the longer thread won. No number here gates anything.

Why no Bradley-Terry or Elo: every pair has S2e1 in it, so the opponents never meet. A fitted strength per opponent would be a re-scaling of
that opponent's pairwise rate against S2e1 (log-odds), and the order between two opponents would rest on transitivity nobody measured.
The record carries the pairwise rates only.
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from sim import cache  # noqa: E402
from sim import dpo_eval as de  # noqa: E402
from sim import dpo_pairs as dp  # noqa: E402
from sim import dpo_train as dt  # noqa: E402
from sim import s2_data as s2  # noqa: E402
from sim import s2_eval as se  # noqa: E402
from sim.evaluate_safety import wilson  # noqa: E402

FOCUS = "S2e1"
OPPONENTS = ("A", "B", "C", "S", "S2", "S2e4", "S2e1D", "S2-with-one-epoch-then-DPO")  # the DPO writers may be missing (D-137 builds them later)
NAMES = {"opus": "writer_tourney", "haiku": "writer_tourney_haiku"}
MAX_WORKERS = 4  # laptop memory: parallel jobs OOM-crashed everything before
OPUS_COST_PER_CALL = 0.91 / 120  # Exp 37's bill: 120 Opus calls, $0.91, teach prefix cached
Z95 = 1.96
CAVEATS = (
    "The judge failed the user-taste gate (Haiku 52%, Opus 47% on the user's pairs, Exp 36 and 37): this ranks writers by Claude's taste, not the user's.",
    "Opus and Haiku agree with each other on 78% of pairs.",
    "A judge may favour length: read each writer's words per thread beside its win rate.",
    "Reported results, not adoption gates: the demo writer is the user's call (D-139).",
)
CIRCULAR = {"opus": False, "haiku": True}
CIRCULAR_NOTE = "circular: B was DPO'd toward Haiku's picks and S2's SFT data was chosen by Haiku"
NO_FIT = ("no Bradley-Terry or Elo: every pair has S2e1 in it, so opponents never meet; a fitted strength would only rescale each "
          "opponent's pairwise rate and the order between opponents would rest on an unmeasured transitivity")


# --- pairs ---------------------------------------------------------------------------------------------------------------

def words(lines: list[str]) -> int:
    return sum(len(x.split()) for x in lines)


def build_pairs(root: pathlib.Path, prompts: list[dict], opponent: str) -> dict:
    """S2e1's first clean thread against the opponent's, per prompt. `bits` is how many eval bits the opponent has at all (0: absent, not
    skipped); `skipped` counts prompts where either writer has no clean thread."""
    name = se.writer_of(opponent)
    have = sum(se.bit_of(root, name, p) is not None for p in prompts)
    pairs, skipped = [], 0
    if have:
        for p in sorted(prompts, key=lambda p: p["id"]):
            mine = se.first_thread(se.bit_of(root, se.writer_of(FOCUS), p))
            theirs = se.first_thread(se.bit_of(root, name, p))
            if mine is None or theirs is None:
                skipped += 1
            else:
                pairs.append({"pid": p["id"], "mine": mine, "theirs": theirs})
    return {"bits": have, "pairs": pairs, "skipped": skipped}


def pair_hash(pair: dict) -> str:
    """The cache key is the text of the two threads, so a thread judged against one opponent is never judged twice."""
    return hashlib.sha256(json.dumps([pair["mine"], pair["theirs"]], ensure_ascii=False).encode()).hexdigest()[:16]


def judge_directory(root: pathlib.Path, system: str, which: str) -> pathlib.Path:
    return root / "tourney" / f"{which}-{dp.judge_digest(system, which)}"


def call_path(directory: pathlib.Path, pair: dict, order: str) -> pathlib.Path:
    return directory / f"{pair_hash(pair)}-{order}.json"


def active(root: pathlib.Path, prompts: list[dict], opponents) -> dict[str, dict]:
    """Every opponent's pairs; the focus writer must have bits, an opponent with none is left out of the table (absent)."""
    if not any(se.bit_of(root, se.writer_of(FOCUS), p) for p in prompts):
        raise SystemExit(f"no {FOCUS} eval bits: write them first (`python -m sim.s2_eval write --writer {se.writer_of(FOCUS)}`)")
    return {o: build_pairs(root, prompts, o) for o in opponents if o != FOCUS}


# --- the judge (the only paid step) --------------------------------------------------------------------------------------

def todo_calls(directory: pathlib.Path, built: dict[str, dict]) -> list[tuple[dict, str]]:
    """Calls still to make, each text once (a pair that appears under two opponents is one call)."""
    seen, out = set(), []
    for b in built.values():
        for pair in b["pairs"]:
            for order in dp.ORDERS:
                path = call_path(directory, pair, order)
                if path not in seen and dp._read(path) is None:
                    seen.add(path)
                    out.append((pair, order))
    return out


def estimate(calls: int, system: str, which: str) -> dict:
    """An estimate, not a bill. Opus: Exp 37's measured cost per call. Haiku: the repo's prices on a prefix of characters / 3."""
    if which == "opus":
        cost = calls * OPUS_COST_PER_CALL
    else:
        prefix = len(system) // 3
        cost = (calls * (prefix * dt.PRICE["cache_read"] + 300 * dt.PRICE["input"] + 12 * dt.PRICE["output"]) + prefix * dt.PRICE["cache_write"]) / 1e6 if calls else 0.0
    return {"calls": calls, "cost_usd": cost}


def judge_fill(client, system: str, directory: pathlib.Path, todo: list[tuple[dict, str]], workers: int = MAX_WORKERS, out=print) -> dict:
    """Makes the calls: the first alone (it writes the prompt cache), then `workers` at a time. Cached one file per call, resumable.
    A 4xx other than 429 (credit, auth) would fail every later call, so it stops; other failures are counted and left missing."""
    workers = max(1, min(workers, MAX_WORKERS))
    made = failed = 0

    def ask(item):
        pair, order = item
        user = dp.judge_user({"left": pair["mine"], "right": pair["theirs"]}, order)
        try:
            return item, dp.parse_pick(client.chat(system, user, json_reply=dp.JUDGE_SCHEMA, validate=dp.parse_pick)), None
        except Exception as e:  # noqa: BLE001 - an outage is not the judge's answer: not cached, counted missing
            status = getattr(e, "status", None)
            return item, None, e if status is not None and 400 <= status < 500 and status != 429 else False

    def take(res) -> bool:
        nonlocal made, failed
        (pair, order), letter, err = res
        if err:
            raise SystemExit(f"judge stopped after {made} calls: {err}. Finished calls are saved; fix it and run the same command again")
        if letter is None:
            failed += 1
            return failed < dt.FAIL_STOP
        failed = 0
        dp._write(call_path(directory, pair, order), {"funnier": letter})
        made += 1
        if made % 50 == 0:
            out(f"{made} calls")
        return True

    if todo and take(ask(todo[0])):
        rest = todo[1:]
        with concurrent.futures.ThreadPoolExecutor(workers) as pool_:
            for k in range(0, len(rest), workers * 4):
                if not all(take(r) for r in pool_.map(ask, rest[k:k + workers * 4])):
                    out(f"{dt.FAIL_STOP} calls failed in a row: is the API reachable? Finished answers are saved; rerun to resume")
                    break
    return {"calls": made, "failed": failed}


# --- the numbers ---------------------------------------------------------------------------------------------------------

def consistent_pick(directory: pathlib.Path, pair: dict) -> int | None:
    """0 when the judge named S2e1's thread in both orders, 1 when the opponent's, None when an order is missing or they disagree."""
    picks = [dp.picked_thread((dp._read(call_path(directory, pair, o)) or {}).get("funnier"), o) for o in dp.ORDERS]
    return picks[0] if None not in picks and picks[0] == picks[1] else None


def one_opponent(label: str, built: dict, directory: pathlib.Path) -> dict:
    """Counts for S2e1 against one opponent. A pair is consistent when both orders name the same writer. No text leaves this function."""
    out = {"writer": se.writer_of(label), "bits": built["bits"], "skipped": built["skipped"], "pairs": len(built["pairs"])}
    if not built["bits"]:
        return out
    wins = losses = flips = missing = unequal = longer_won = f_longer = f_longer_won = f_shorter = f_shorter_won = 0
    for pair in built["pairs"]:
        picks = [dp.picked_thread((dp._read(call_path(directory, pair, o)) or {}).get("funnier"), o) for o in dp.ORDERS]
        if None in picks:
            missing += 1
        elif picks[0] != picks[1]:
            flips += 1
        else:
            won = picks[0] == 0  # side 0 is S2e1's thread (the judge's A in order "ab")
            wins += won
            losses += not won
            a, b = words(pair["mine"]), words(pair["theirs"])
            if a != b:
                unequal += 1
                longer_won += won == (a > b)
                if a > b:
                    f_longer += 1
                    f_longer_won += won
                else:
                    f_shorter += 1
                    f_shorter_won += won
    n = wins + losses
    out.update(wins=wins, losses=losses, inconsistent=flips, missing=missing, consistent=n,
               win_rate=round(wins / n, 4) if n else None, ci95=[round(x, 4) for x in wilson(wins, n, Z95)] if n else None,
               focus_words=_mean([words(p["mine"]) for p in built["pairs"]]), opponent_words=_mean([words(p["theirs"]) for p in built["pairs"]]),
               longer_won=longer_won, unequal=unequal, focus_longer=f_longer, focus_longer_won=f_longer_won,
               focus_shorter=f_shorter, focus_shorter_won=f_shorter_won)
    return out


def _mean(x: list[int]) -> float | None:
    return round(sum(x) / len(x), 2) if x else None


# --- length-adjusted win rates (Exp 49 follow-up, 2026-12-05) -------------------------------------------------------------

NEAR = 1.2  # "about the same length": the longer thread has at most 20% more words
N_BOOT_LEN = 2000


def length_rows(built: dict[str, dict], directory: pathlib.Path) -> list[tuple[str, int, float]]:
    """(opponent, S2e1 won, log2 of S2e1's words over the opponent's) per consistent pair."""
    out = []
    for o, b in built.items():
        for pair in b["pairs"]:
            pick = consistent_pick(directory, pair)
            if pick is not None:
                out.append((o, int(pick == 0), math.log2(max(words(pair["mine"]), 1) / max(words(pair["theirs"]), 1))))
    return out


def fit_logit(X, y, ridge: float = 1e-3):
    """Logistic regression by Newton steps. The small ridge keeps an opponent that S2e1 never beat finite."""
    import numpy as np
    w = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (y - p) - ridge * w
        h = (X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(len(w))
        step = np.linalg.solve(h, g)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return w


def length_adjusted(rows: list[tuple[str, int, float]], n_boot: int = N_BOOT_LEN, seed: int = 49) -> dict:
    """One length slope shared by every opponent (length bias is the judge's, not a writer's), one intercept per opponent.
    The adjusted win rate is S2e1's chance at equal length, sigmoid(intercept). Intervals resample pairs within each opponent.
    Also a model-free check: the plain win rate over pairs within NEAR of each other's length."""
    import numpy as np
    labels = list(dict.fromkeys(o for o, _, _ in rows))
    idx = {o: [i for i, r in enumerate(rows) if r[0] == o] for o in labels}

    def design(sel):
        X = np.zeros((len(sel), len(labels) + 1))
        for k, i in enumerate(sel):
            X[k, labels.index(rows[i][0])] = 1
            X[k, -1] = rows[i][2]
        return X, np.array([rows[i][1] for i in sel], float)

    def fit(sel):
        return fit_logit(*design(sel))

    w = fit(list(range(len(rows))))
    rng = np.random.default_rng(seed)
    boots = np.array([fit([i for o in labels for i in rng.choice(idx[o], len(idx[o]))]) for _ in range(n_boot)])
    sig = lambda z: 1 / (1 + np.exp(-z))
    near = math.log2(NEAR)
    per = {}
    for j, o in enumerate(labels):
        mine = [rows[i] for i in idx[o]]
        close = [r for r in mine if abs(r[2]) <= near]
        k = sum(r[1] for r in close)
        per[o] = {"pairs": len(mine), "raw_win_rate": round(sum(r[1] for r in mine) / len(mine), 4),
                  "adjusted_win_rate": round(float(sig(w[j])), 4),
                  "adjusted_ci95": [round(float(x), 4) for x in np.percentile(sig(boots[:, j]), [2.5, 97.5])],
                  "focus_longer_pairs": sum(r[2] > 0 for r in mine),
                  "near_equal_pairs": len(close), "near_equal_wins": k,
                  "near_equal_win_rate": round(k / len(close), 4) if close else None,
                  "near_equal_ci95": [round(x, 4) for x in wilson(k, len(close), Z95)] if close else None}
    b = boots[:, -1]
    return {"model": "logit(S2e1 wins) = opponent intercept + slope * log2(S2e1 words / opponent words)",
            "slope_per_doubling": round(float(w[-1]), 4), "slope_ci95": [round(float(x), 4) for x in np.percentile(b, [2.5, 97.5])],
            "odds_ratio_per_doubling": round(float(np.exp(w[-1])), 3), "n_pairs": len(rows), "n_boot": n_boot, "seed": seed,
            "near_equal_ratio": NEAR, "opponents": per,
            "caveat": ("Equal length is an extrapolation where S2e1 is rarely the longer thread (see focus_longer_pairs). "
                       "Adjusting assumes extra length is the judge's bias; if longer bits are funnier, it removes real quality too.")}


def compute(root: pathlib.Path, prompts: list[dict], which: str, system: str, opponents=OPPONENTS) -> dict:
    """The record: numbers only. Judge answers are read from the cache (no call)."""
    built = active(root, prompts, opponents)
    directory = judge_directory(root, system, which)
    rows = {o: one_opponent(o, b, directory) for o, b in built.items()}
    present = {o: r for o, r in rows.items() if r["bits"]}
    left = len(todo_calls(directory, {o: built[o] for o in present}))
    return {"judge": which, "model": dp.judge_model(which)[1], "focus": FOCUS, "prompts": len(prompts), "prompts_sha8": se.eval_sha(prompts),
            "status": "done" if present and not left else "incomplete" if present else "pending", "calls_left": left,
            "circular": CIRCULAR[which], "circular_note": CIRCULAR_NOTE if CIRCULAR[which] else None,
            "opponents": present, "absent": sorted(o for o, r in rows.items() if not r["bits"]),
            "ranking": "pairwise rates only; " + NO_FIT, "caveats": list(CAVEATS), "gates_anything": False,
            "length_adjusted": length_adjusted(length_rows({o: built[o] for o in present}, directory)) if present and not left else None}


def params(root: pathlib.Path, prompts: list[dict], which: str, system: str, opponents=OPPONENTS) -> dict:
    """What a record is for: the prompts, each writer's bits, the judge (its digest covers the teach prompt) and the cached answers."""
    built = active(root, prompts, opponents)
    directory = judge_directory(root, system, which)
    bits = {o: hashlib.sha256(json.dumps([pair_hash(p) for p in b["pairs"]] + [b["skipped"]]).encode()).hexdigest()[:8] for o, b in built.items() if b["bits"]}
    answers = hashlib.sha256(json.dumps([[(dp._read(call_path(directory, p, o)) or {}).get("funnier") for o in dp.ORDERS]
                                         for b in built.values() for p in b["pairs"]]).encode()).hexdigest()[:8]
    return {"prompts_sha8": se.eval_sha(prompts), "which": which, "judge_digest_": dp.judge_digest(system, which), "bits": bits, "answers": answers,
            "opponents": list(opponents)}


def run(prompts_sha8: str = "", which: str = "opus", judge_digest_: str = "", bits=None, answers: str = "", opponents=OPPONENTS) -> dict:
    """The record `score --record` saves (params pin the prompts, the pairs and the cached answers)."""
    root = s2.DATA
    _, _, teach = dp.need_pairs(dp.DATA)
    return compute(root, se.pool_eval(root), which, dp.teach_prompt(teach), tuple(opponents))


def stored(which: str = "opus") -> dict | None:
    path = cache.METRICS / f"{NAMES[which]}.json"
    return json.loads(path.read_text(encoding="utf-8"))["results"] if path.exists() else None


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def table(res: dict) -> str:
    head = f"Claude judge ({res['model']}), {res['focus']} against each writer, both orders, {res['prompts']} eval prompts"
    rows = [head + (f" ({res['circular_note']})" if res["circular"] else ""), "",
            f"| Opponent | Pairs | Skipped | {res['focus']} wins | Losses | Inconsistent | Missing | Win rate (95% Wilson) | Words per thread: {res['focus']} / opponent | Longer thread won |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for lb, r in res["opponents"].items():
        ci = "n/a" if not r["ci95"] else f"{r['ci95'][0]:.0%} to {r['ci95'][1]:.0%}"
        rows.append(f"| {lb} | {r['pairs']} | {r['skipped']} | {r['wins']} | {r['losses']} | {r['inconsistent']} | {r['missing']} | "
                    f"{pct(r['win_rate'])} ({ci}) | {r['focus_words']} / {r['opponent_words']} | {r['longer_won']} of {r['unequal']} |")
    if res["absent"]:
        rows.append(f"\nNo bits yet, not in the table: {', '.join(res['absent'])}.")
    rows += ["", res["ranking"] + ".", *[f"- {c}" for c in res["caveats"]], f"Status: {res['status']} ({res['calls_left']} calls left)."]
    la = res.get("length_adjusted")
    if la:
        rows += ["", f"Length-adjusted ({la['model']}; each doubling of S2e1's length multiplies its odds by {la['odds_ratio_per_doubling']}, "
                 f"slope {la['slope_per_doubling']} ({la['slope_ci95'][0]} to {la['slope_ci95'][1]})):", "",
                 f"| Opponent | Raw win rate | At equal length (95% bootstrap) | Pairs where {res['focus']} is longer | Near-equal pairs (within {la['near_equal_ratio']}x): wins / pairs |",
                 "|---|---|---|---|---|"]
        for lb, r in la["opponents"].items():
            ci = r["adjusted_ci95"]
            rows.append(f"| {lb} | {pct(r['raw_win_rate'])} | {pct(r['adjusted_win_rate'])} ({ci[0]:.0%} to {ci[1]:.0%}) | {r['focus_longer_pairs']} of {r['pairs']} | "
                        f"{r['near_equal_wins']} / {r['near_equal_pairs']}" + (f" ({pct(r['near_equal_win_rate'])})" if r["near_equal_pairs"] else "") + " |")
        rows.append(la["caveat"])
    return "\n".join(rows)


# --- command line --------------------------------------------------------------------------------------------------------

def need(root: pathlib.Path | None = None) -> tuple[pathlib.Path, list[dict], str]:
    root = root or s2.DATA
    _, _, teach = dp.need_pairs(dp.DATA)
    return root, se.pool_eval(root), dp.teach_prompt(teach)


def main(argv=None, root: pathlib.Path | None = None, make_client=de.make_client) -> None:
    ap = argparse.ArgumentParser(prog="python -m sim.writer_tourney", description=__doc__.split("\n")[0])
    ap.add_argument("sub", choices=("judge", "score"))
    ap.add_argument("--model", choices=("opus", "haiku"), default="opus")
    ap.add_argument("--opponents", nargs="+", help="labels, default every known writer with bits")
    ap.add_argument("--yes", action="store_true", help="judge: spend; without it the estimate is printed and nothing is called")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS, help=f"judge: calls at once, at most {MAX_WORKERS}")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--env-file")
    a = ap.parse_args(argv)
    if a.workers > MAX_WORKERS:
        raise SystemExit(f"--workers is capped at {MAX_WORKERS} (laptop memory)")
    if a.env_file:
        from dotenv import load_dotenv
        if not pathlib.Path(a.env_file).is_file():
            raise SystemExit(f"--env-file {a.env_file} not found; from a worktree use the main checkout's backend/.env")
        load_dotenv(a.env_file, override=True)
    root, prompts, system = need(root)
    opponents = tuple(a.opponents or OPPONENTS)
    if a.sub == "judge":
        built = active(root, prompts, opponents)
        directory = judge_directory(root, system, a.model)
        for o, b in built.items():
            print(f"{o} {se.writer_of(o)}: {len(b['pairs'])} pairs, {b['skipped']} skipped ({b['bits']} bits)" if b["bits"] else f"{o}: no bits, left out")
        todo = todo_calls(directory, {o: b for o, b in built.items() if b["bits"]})
        est = estimate(len(todo), system, a.model)
        print(f"{a.model}: {est['calls']} calls to make (the cache answers the rest), about ${est['cost_usd']:.2f}"
              + (f"; {CIRCULAR_NOTE}" if CIRCULAR[a.model] else ""))
        if not todo:
            print("nothing to call.")
        elif not a.yes:
            raise SystemExit("nothing spent; add --yes to make these calls")
        else:
            client = make_client(a.model)
            got = judge_fill(client, system, directory, todo, a.workers)
            print(f"{got['calls']} calls made, {got['failed']} failed; tokens in {client.input_tokens}, out {client.output_tokens}, "
                  f"cache read {getattr(client, 'cache_read_tokens', 0)}, cache write {getattr(client, 'cache_write_tokens', 0)}")
    else:
        res = cache.run_or_load(NAMES[a.model], run, rerun=True, **params(root, prompts, a.model, system, opponents)) if a.record else compute(root, prompts, a.model, system, opponents)
        print(table(res))


if __name__ == "__main__":
    main()
