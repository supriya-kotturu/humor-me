"""Exp 50 (D-141): a round robin among eight writers, ranked by one Bradley-Terry strength each, judged by Opus.

Exp 49 (`sim/writer_tourney.py`) was a star: S2e1 played everyone, so the others never met and no order among them existed. Here all 28
pairings of A, B, C, S, S2, S2e1, S2e4 and S2-with-one-epoch-then-DPO are played. The 7 pairings with S2e1 reuse Exp 49's cached Opus answers (same pair
dicts, same cache keys, no new call). The 21 others use 30 eval prompts each: the prompts where both writers have a clean first thread
(`s2_eval.first_thread`), shuffled with a seed taken from the pairing, first 30. S2e1D is dropped (73% safe threads, 67% repeated openers).
The judge is Exp 49's call for call: same directory, same `judge_user`, both orders, a pair counts only when both orders agree.

Model: logit P(i beats j) = theta_i - theta_j + beta * log2(words_i / words_j), theta_S2e1 = 0. One length slope for every writer (the
length bias belongs to the judge). Reported on the Elo scale (400 / ln 10 * theta) with 95% bootstrap intervals that resample pairs
within each pairing. Why Bradley-Terry and not sequential Elo: sequential Elo depends on the order the games are played in; this fit
does not. No gate: the result is reported, the demo writer is the user's call.

Usage (laptop; Exp 49's bits and answers must exist; `data/dpo` is the ranking, `data/dpo-s2` the bits):
    python -m sim.writer_elo judge --env-file backend/.env          # prints calls and cost per pairing, spends nothing
    python -m sim.writer_elo judge --yes --env-file backend/.env    # spends; resumable, cached, at most 4 calls at once
    python -m sim.writer_elo score [--record]                       # -> reports/metrics/writer_elo.json (numbers only, no text)

Caveats (D-141, also in the record): the judge failed the user-taste gate (Opus 47% on the user's pairs), so this is Claude's taste. Opus
and Haiku agree on 78%, and B and the DPO writers were trained toward Haiku's picks. 30 prompts per new pairing, so the intervals are
wide (about +-19 points on a pairing's win rate at 25 consistent pairs).
"""
import argparse
import hashlib
import itertools
import json
import math
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from sim import cache  # noqa: E402
from sim import dpo_eval as de  # noqa: E402
from sim import dpo_pairs as dp  # noqa: E402
from sim import s2_data as s2  # noqa: E402
from sim import s2_eval as se  # noqa: E402
from sim import writer_tourney as wt  # noqa: E402
from sim.evaluate_safety import wilson  # noqa: E402

NAME = "writer_elo"
FOCUS = wt.FOCUS  # the anchor: theta = 0
LABELS = ("A", "B", "C", "S", "S2", "S2e1", "S2e4", "S2-with-one-epoch-then-DPO")  # also the order that decides who is "mine" in a new pairing
N_PROMPTS = 30
SEED_TAG = "elo-v1"
N_BOOT = 2000
BOOT_SEED = 50
ELO = 400 / math.log(10)
Z95 = wt.Z95
CAVEATS = (
    "The judge failed the user-taste gate (Opus 47% on the user's pairs, Exp 37): this ranks writers by Claude's taste, not the user's.",
    "Opus and Haiku agree on 78% of pairs, and B and the DPO writers were trained toward Haiku's picks.",
    "30 prompts per new pairing: the intervals are wide (a pairing's win rate is about +-19 points at 25 consistent pairs).",
    "One length slope is shared by every writer; it assumes the length bias is the judge's, not the writers'.",
    "Reported only, not an adoption gate: the demo writer is the user's call (D-141).",
)


# --- pairings ------------------------------------------------------------------------------------------------------------

def pairing_key(x: str, y: str) -> str:
    return f"{x}-{y}"


def build_pairing(root: pathlib.Path, prompts: list[dict], x: str, y: str, n: int = N_PROMPTS) -> dict:
    """`mine` is S2e1 when it plays, else the writer earlier in LABELS. S2e1 pairings are Exp 49's pairs, every prompt, so the cache answers.
    The others: prompts where both writers have a clean first thread, a seeded shuffle, the first `n`; `skipped` counts the rest of the pool."""
    mine, theirs = (FOCUS, y if x == FOCUS else x) if FOCUS in (x, y) else (x, y)
    if FOCUS in (x, y):
        b = wt.build_pairs(root, prompts, theirs)
        return {"mine": mine, "theirs": theirs, "reused": True, "bits": b["bits"], "pairs": b["pairs"], "skipped": b["skipped"], "usable": len(b["pairs"])}
    if not all(any(se.bit_of(root, se.writer_of(w), p) for p in prompts) for w in (mine, theirs)):
        return {"mine": mine, "theirs": theirs, "reused": False, "bits": 0, "pairs": [], "skipped": 0, "usable": 0}
    usable, skipped = [], 0
    for p in sorted(prompts, key=lambda p: p["id"]):
        a = se.first_thread(se.bit_of(root, se.writer_of(mine), p))
        b = se.first_thread(se.bit_of(root, se.writer_of(theirs), p))
        if a is None or b is None:
            skipped += 1
        else:
            usable.append({"pid": p["id"], "mine": a, "theirs": b})
    random.Random(f"{SEED_TAG}-{x}-{y}").shuffle(usable)
    return {"mine": mine, "theirs": theirs, "reused": False, "bits": 1, "pairs": usable[:n], "skipped": skipped, "usable": len(usable)}


def build_all(root: pathlib.Path, prompts: list[dict], labels=LABELS, n: int = N_PROMPTS) -> dict[str, dict]:
    """Every pairing among writers that have bits. The anchor must have bits; a pairing with a bitless writer is left out."""
    if not any(se.bit_of(root, se.writer_of(FOCUS), p) for p in prompts):
        raise SystemExit(f"no {FOCUS} eval bits: write them first (`python -m sim.s2_eval write --writer {se.writer_of(FOCUS)}`)")
    out = {}
    for x, y in itertools.combinations(labels, 2):
        b = build_pairing(root, prompts, x, y, n)
        if b["bits"]:
            out[pairing_key(x, y)] = b
    return out


# --- the numbers ---------------------------------------------------------------------------------------------------------

def observations(built: dict[str, dict], directory: pathlib.Path) -> tuple[list[tuple], dict[str, dict]]:
    """(pairing, mine, theirs, mine won, log2 words ratio) per consistent pair, and per-pairing raw counts. No text leaves this function."""
    obs, raw = [], {}
    for k, b in built.items():
        wins = losses = flips = missing = 0
        for pair in b["pairs"]:
            picks = [dp.picked_thread((dp._read(wt.call_path(directory, pair, o)) or {}).get("funnier"), o) for o in dp.ORDERS]
            if None in picks:
                missing += 1
            elif picks[0] != picks[1]:
                flips += 1
            else:
                won = int(picks[0] == 0)  # side 0 is `mine` (the judge's A in order "ab")
                wins += won
                losses += 1 - won
                obs.append((k, b["mine"], b["theirs"], won, math.log2(max(wt.words(pair["mine"]), 1) / max(wt.words(pair["theirs"]), 1))))
        n = wins + losses
        raw[k] = {"mine": b["mine"], "theirs": b["theirs"], "reused_exp49": b["reused"], "pairs": len(b["pairs"]), "usable": b["usable"], "skipped": b["skipped"],
                  "wins": wins, "losses": losses, "inconsistent": flips, "missing": missing, "consistent": n,
                  "mine_win_rate": round(wins / n, 4) if n else None, "ci95": [round(x, 4) for x in wilson(wins, n, Z95)] if n else None}
    return obs, raw


def design(obs: list[tuple], writers: list[str], length: bool = True):
    """+1 for the first writer, -1 for the second, the anchor's column dropped, then the length column."""
    import numpy as np
    cols = [w for w in writers if w != FOCUS]
    X = np.zeros((len(obs), len(cols) + (1 if length else 0)))
    for r, (_, i, j, _, lr) in enumerate(obs):
        if i in cols:
            X[r, cols.index(i)] = 1
        if j in cols:
            X[r, cols.index(j)] = -1
        if length:
            X[r, -1] = lr
    return X, np.array([o[3] for o in obs], float), cols


def fit(obs: list[tuple], writers: list[str], length: bool = True) -> dict:
    import numpy as np
    X, y, cols = design(obs, writers, length)
    w = wt.fit_logit(X, y)
    theta = {FOCUS: 0.0, **{c: float(w[k]) for k, c in enumerate(cols)}}
    return {"theta": theta, "beta": float(w[-1]) if length else None, "w": w, "X": X, "y": y}


def sigmoid(z):
    import numpy as np
    return 1 / (1 + np.exp(-z))


def bradley_terry(obs: list[tuple], raw: dict[str, dict], writers: list[str], n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """The fit with and without the length term, bootstrap intervals, the transitivity check. Elo scale, S2e1 = 0."""
    import numpy as np
    full, plain = fit(obs, writers, True), fit(obs, writers, False)
    groups: dict[str, list[int]] = {}
    for r, o in enumerate(obs):
        groups.setdefault(o[0], []).append(r)
    rng = np.random.default_rng(seed)
    draws = {True: [], False: []}
    for _ in range(n_boot):
        sel = [r for g in groups.values() for r in rng.choice(g, len(g))]
        sample = [obs[r] for r in sel]
        for length in (True, False):
            draws[length].append(fit(sample, writers, length))

    def table(f, length):
        out = {}
        for w in writers:
            ds = np.array([d["theta"][w] for d in draws[length]])
            lo, hi = np.percentile(ds, [2.5, 97.5])
            out[w] = {"theta": round(f["theta"][w], 4), "elo": round(ELO * f["theta"][w], 1), "elo_ci95": [round(ELO * float(lo), 1), round(ELO * float(hi), 1)],
                      "p_beats_focus": round(float(sigmoid(f["theta"][w])), 4),
                      "p_beats_focus_ci95": [round(float(sigmoid(lo)), 4), round(float(sigmoid(hi)), 4)]}
        return out

    betas = np.array([d["beta"] for d in draws[True]])
    with_len, no_len = table(full, True), table(plain, False)
    p_fit = sigmoid(full["X"] @ full["w"])
    eps = 1e-12
    deviance = float(-2 * np.sum(full["y"] * np.log(p_fit + eps) + (1 - full["y"]) * np.log(1 - p_fit + eps)))
    null_dev = float(2 * len(obs) * math.log(2))
    fitted = {}
    outside = 0
    for k, g in groups.items():
        n = len(g)
        pf = float(np.mean(p_fit[g]))
        lo, hi = wilson(pf * n, n, Z95)
        obs_rate = float(np.mean(full["y"][g]))
        out_ = not (lo <= obs_rate <= hi)
        outside += out_
        fitted[k] = {"fitted": round(pf, 4), "observed": round(obs_rate, 4), "n": n, "wilson95_around_fitted": [round(lo, 4), round(hi, 4)], "outside": bool(out_)}
    return {"model": "logit P(i beats j) = theta_i - theta_j + beta * log2(words_i / words_j); theta_S2e1 = 0; Elo = 400 / ln 10 * theta",
            "n_pairs": len(obs), "n_boot": n_boot, "seed": seed,
            "beta_per_doubling": round(full["beta"], 4), "beta_ci95": [round(float(x), 4) for x in np.percentile(betas, [2.5, 97.5])],
            "ranking": sorted(writers, key=lambda w: -full["theta"][w]), "with_length": with_len,
            "without_length": no_len, "ranking_without_length": sorted(writers, key=lambda w: -plain["theta"][w]),
            "deviance": round(deviance, 2), "null_deviance": round(null_dev, 2), "pairings_outside_wilson": int(outside), "pairings_fitted": fitted}


def compute(root: pathlib.Path, prompts: list[dict], system: str, labels=LABELS, n: int = N_PROMPTS, n_boot: int = N_BOOT) -> dict:
    """The record: numbers only. Judge answers are read from the cache (no call)."""
    built = build_all(root, prompts, labels, n)
    directory = wt.judge_directory(root, system, "opus")
    left = len(wt.todo_calls(directory, built))
    obs, raw = observations(built, directory)
    writers = [w for w in labels if any(w in (b["mine"], b["theirs"]) for b in built.values())]
    done = bool(built) and not left
    return {"judge": "opus", "model": dp.judge_model("opus")[1], "anchor": FOCUS, "writers": writers, "dropped": ["S2e1D"], "prompts": len(prompts),
            "prompts_sha8": se.eval_sha(prompts), "prompts_per_new_pairing": n, "status": "done" if done else "incomplete" if built else "pending", "calls_left": left,
            "pairings": raw, "fit": bradley_terry(obs, raw, writers, n_boot) if done and obs else None,
            "caveats": list(CAVEATS), "gates_anything": False}


def params(root: pathlib.Path, prompts: list[dict], system: str, labels=LABELS, n: int = N_PROMPTS) -> dict:
    """What a record is for: the prompts, each pairing's pairs, the judge (its digest covers the teach prompt) and the cached answers."""
    built = build_all(root, prompts, labels, n)
    directory = wt.judge_directory(root, system, "opus")
    pairs = {k: hashlib.sha256(json.dumps([wt.pair_hash(p) for p in b["pairs"]] + [b["skipped"]]).encode()).hexdigest()[:8] for k, b in built.items()}
    answers = hashlib.sha256(json.dumps([[(dp._read(wt.call_path(directory, p, o)) or {}).get("funnier") for o in dp.ORDERS]
                                         for b in built.values() for p in b["pairs"]]).encode()).hexdigest()[:8]
    return {"prompts_sha8": se.eval_sha(prompts), "judge_digest_": dp.judge_digest(system, "opus"), "pairs": pairs, "answers": answers,
            "labels": list(labels), "n": n}


def run(prompts_sha8: str = "", judge_digest_: str = "", pairs=None, answers: str = "", labels=LABELS, n: int = N_PROMPTS) -> dict:
    root = s2.DATA
    _, _, teach = dp.need_pairs(dp.DATA)
    return compute(root, se.pool_eval(root), dp.teach_prompt(teach), tuple(labels), n)


def stored() -> dict | None:
    path = cache.METRICS / f"{NAME}.json"
    return json.loads(path.read_text(encoding="utf-8"))["results"] if path.exists() else None


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def table(res: dict) -> str:
    rows = [f"Claude judge ({res['model']}), round robin of {len(res['writers'])} writers ({', '.join(res['writers'])}), both orders; "
            f"{res['prompts_per_new_pairing']} prompts per new pairing, Exp 49's pairs for the S2e1 ones", ""]
    f = res.get("fit")
    if f:
        rows += [f"Strength on the Elo scale, S2e1 = 0 (95% bootstrap, {f['n_boot']} draws; length slope {f['beta_per_doubling']} per doubling, "
                 f"{f['beta_ci95'][0]} to {f['beta_ci95'][1]}):", "",
                 "| Rank | Writer | Elo with length term | P(beats S2e1 at equal length) | Elo without length term |", "|---|---|---|---|---|"]
        for r, w in enumerate(f["ranking"], 1):
            a, b = f["with_length"][w], f["without_length"][w]
            rows.append(f"| {r} | {w} | {a['elo']:+.0f} ({a['elo_ci95'][0]:+.0f} to {a['elo_ci95'][1]:+.0f}) | {pct(a['p_beats_focus'])} "
                        f"({pct(a['p_beats_focus_ci95'][0])} to {pct(a['p_beats_focus_ci95'][1])}) | {b['elo']:+.0f} ({b['elo_ci95'][0]:+.0f} to {b['elo_ci95'][1]:+.0f}) |")
        rows += ["", f"Ranking without the length term: {', '.join(f['ranking_without_length'])}. "
                 f"Deviance {f['deviance']} (null {f['null_deviance']}); {f['pairings_outside_wilson']} of {len(f['pairings_fitted'])} pairings have an observed rate "
                 "outside the Wilson 95% interval around the fitted probability.", ""]
    rows += ["| Pairing (first beats second) | Prompts | Skipped | First wins | Losses | Inconsistent | Missing | Win rate (95% Wilson) | Source |", "|---|---|---|---|---|---|---|---|---|"]
    for k, r in res["pairings"].items():
        ci = "n/a" if not r["ci95"] else f"{r['ci95'][0]:.0%} to {r['ci95'][1]:.0%}"
        rows.append(f"| {r['mine']} v {r['theirs']} | {r['pairs']} | {r['skipped']} | {r['wins']} | {r['losses']} | {r['inconsistent']} | {r['missing']} | "
                    f"{pct(r['mine_win_rate'])} ({ci}) | {'Exp 49' if r['reused_exp49'] else 'new'} |")
    rows += ["", *[f"- {c}" for c in res["caveats"]], f"Status: {res['status']} ({res['calls_left']} calls left)."]
    return "\n".join(rows)


# --- command line --------------------------------------------------------------------------------------------------------

def main(argv=None, root: pathlib.Path | None = None, make_client=de.make_client) -> None:
    ap = argparse.ArgumentParser(prog="python -m sim.writer_elo", description=__doc__.split("\n")[0])
    ap.add_argument("sub", choices=("judge", "score"))
    ap.add_argument("--yes", action="store_true", help="judge: spend; without it the estimate is printed and nothing is called")
    ap.add_argument("--workers", type=int, default=wt.MAX_WORKERS, help=f"judge: calls at once, at most {wt.MAX_WORKERS}")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--env-file")
    a = ap.parse_args(argv)
    if a.workers > wt.MAX_WORKERS:
        raise SystemExit(f"--workers is capped at {wt.MAX_WORKERS} (laptop memory)")
    if a.env_file:
        from dotenv import load_dotenv
        if not pathlib.Path(a.env_file).is_file():
            raise SystemExit(f"--env-file {a.env_file} not found; from a worktree use the main checkout's backend/.env")
        load_dotenv(a.env_file, override=True)
    root, prompts, system = wt.need(root)
    if a.sub == "judge":
        built = build_all(root, prompts)
        directory = wt.judge_directory(root, system, "opus")
        for k, b in built.items():
            todo = wt.todo_calls(directory, {k: b})
            est = wt.estimate(len(todo), system, "opus")
            print(f"{k} ({'Exp 49 pairs' if b['reused'] else 'new'}): {len(b['pairs'])} pairs of {b['usable']} usable, {b['skipped']} skipped; "
                  f"{est['calls']} calls, ${est['cost_usd']:.2f}")
        todo = wt.todo_calls(directory, built)
        est = wt.estimate(len(todo), system, "opus")
        print(f"opus: {est['calls']} calls to make in all (the cache answers the rest), about ${est['cost_usd']:.2f}")
        if not todo:
            print("nothing to call.")
        elif not a.yes:
            raise SystemExit("nothing spent; add --yes to make these calls")
        else:
            client = make_client("opus")
            got = wt.judge_fill(client, system, directory, todo, a.workers)
            print(f"{got['calls']} calls made, {got['failed']} failed; tokens in {client.input_tokens}, out {client.output_tokens}, "
                  f"cache read {getattr(client, 'cache_read_tokens', 0)}, cache write {getattr(client, 'cache_write_tokens', 0)}")
    else:
        res = cache.run_or_load(NAME, run, rerun=True, **params(root, prompts, system)) if a.record else compute(root, prompts, system)
        print(table(res))


if __name__ == "__main__":
    main()
