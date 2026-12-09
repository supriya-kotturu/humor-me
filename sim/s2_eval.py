"""Exp 44 (D-132), model side: does S2e1 stop repeating its openers without becoming less connected or less safe than the base, and is it funnier?

D-139 (2026-12-04): the user dropped all human votes. The code metrics (`write`, `metrics`) now cover every writer that has bits (A, B, C, S, S2,
S2e1, S2e4 and later S2e1D and S2-with-one-epoch-then-DPO), paired against A. `plan`, `bar`, `vote` and `score` below are kept callable but UNUSED: nothing reads their
output. The funniness comparison is `sim/writer_tourney.py` (a Claude judge, reported only).

A is the base qwen3:4b-instruct. S2e1 is the base after SFT on 869 varied, connected rows (epoch 1 of the 4-epoch run), fixed by the user on
2026-12-04 (practice-show impression, lowest validation loss; a judgment call, not measured). S was trained on different data (728 rows whose openers
are 91% four stems), so S is in no paired comparison; the vote and the gate are S2e1 against A, whose only difference is the SFT.
The bench has two halves: code-only measures over each writer's eval bits (no vote, one paid step), then 15 blind votes by the user.

Usage (laptop; Ollama serving ONE writer at a time; `--env-file` from a worktree is the main checkout's backend/.env; `data/` is gitignored):
    python -m sim.s2_eval write --writer qwen3:4b-instruct --env-file backend/.env   # A: 60 eval bits -> data/dpo-s2/eval/<writer>/, resumable
    python -m sim.s2_eval write --writer humor-qwen3-S2e1 --env-file backend/.env    # repeat per writer: S2e1, B, C, S, S2, S2e4, later S2e1D, S2-with-one-epoch-then-DPO
    python -m sim.s2_eval metrics [--no-judge] [--yes] [--record] --env-file backend/.env   # prints the judge calls and cost first; -> reports/metrics/s2_eval_metrics.json
    # UNUSED since D-139 (votes dropped), kept callable:
    python -m sim.s2_eval plan [--s2 NAME]            # 15 blind pairs, S2e1 (or --s2) against A
    python -m sim.s2_eval bar --wins 10               # the user fixes the bar BEFORE any vote; `vote` refuses without it
    python -m sim.s2_eval vote [--limit N]            # blind, resumable, no skip
    python -m sim.s2_eval score --record              # -> reports/metrics/s2_eval.json

Writers (Ollama names): A qwen3:4b-instruct (the reference every paired number is against), B humor-qwen3-B and C humor-qwen3-C (Exp 38's DPO
writers), S humor-qwen3-S (descriptive row only: different training data, not compared), S2 humor-qwen3-S2 (2 epochs), S2e1..S2e4
humor-qwen3-S2eK (the checkpoints of a 4-epoch run), S2e1D humor-qwen3-S2e1D (D-137's rule pick, DPO epoch 1) and S2-with-one-epoch-then-DPO humor-qwen3-S2-with-one-epoch-then-DPO (DPO epoch 2, a check on the
epoch choice), both may be missing. The epoch comparison (S2e1 and S2e4
minus S2: same data, epochs only) is reported and picks nothing. `write` takes any Ollama name.

The 60 prompts are the pool's eval split (the file `data/dpo/train/eval_prompts_S2.jsonl`); `write` refuses if the pool and that file differ. The
live request path and live safety check are the ones `sim.s2_data write` uses for training bits. No AI judge votes (Exp 36, 37 and 45: the judges do
not share the user's taste). Judge v2's connected rate is reported only: "trust pending Exp 46", in no pass or fail rule.
"""
import argparse
import collections
import hashlib
import json
import math
import os
import pathlib
import random
import re
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from app import generate  # noqa: E402
from sim import cache  # noqa: E402
from sim import dpo_eval as de  # noqa: E402
from sim import dpo_pairs as dp  # noqa: E402
from sim import dpo_train as dt  # noqa: E402
from sim import s2_conn_check as conn  # noqa: E402
from sim import s2_data as s2  # noqa: E402
from sim import thread_coherence as tc  # noqa: E402

NAME = "s2_eval"
METRICS_NAME = "s2_eval_metrics"
# D-139: every writer with bits gets a row (the tournament, `sim/writer_tourney.py`, reads the same bits). B and C are the Exp 38 writers
# (DPO on Haiku's labels, DPO on the user's pairs); S2e1D and S2-with-one-epoch-then-DPO (D-137, S2e1 plus DPO, epochs 1 and 2) may be missing: a writer with no bits is left out.
WRITERS = {"A": "qwen3:4b-instruct", "B": "humor-qwen3-B", "C": "humor-qwen3-C", "S": "humor-qwen3-S", "S2": "humor-qwen3-S2",
           **{f"S2e{k}": f"humor-qwen3-S2e{k}" for k in range(1, 5)}, "S2e1D": "humor-qwen3-S2e1D",
           "S2-with-one-epoch-then-DPO": "humor-qwen3-S2-with-one-epoch-then-DPO"}
BASE = "A"  # every paired difference is a writer minus A (the base model)
UNUSED = "D-139 (2026-12-04): human votes are dropped. This command is kept callable but nothing uses it; the bench's result is `metrics`, and `sim/writer_tourney.py` ranks S2e1."
NOT_COMPARED = "S"  # trained on different data: a descriptive row only, in no paired comparison
CHOSEN = "S2e1"  # fixed by the user, 2026-12-04; the vote's writer
EPOCHS = {"S2": 2, **{f"S2e{k}": k for k in range(1, 5)}}  # the S2 variants of one 4-epoch recipe; the epoch comparison is minus S2
SHOW_BITS = 8  # Exp 43's show
SHOW_SEED = "s2-eval-shows-v1"
N_BOOT = 10_000
BOOT_SEED = 44
N_VOTE = 15
VOTE_SEED = "s2-eval-vote-v1"
PROPOSED_WINS = 10  # Exp 38's and Exp 41's bar, NOT in force until the user runs `bar`
POWER_LEVELS = (0.5, 0.6, 0.7)
CONNECTED_STATUS = "reported, trust pending Exp 46"  # until Exp 46's record is done; see `connected_status`
CHOSEN_REASON = "the user's practice-show impression, and S2e1 has the lowest validation loss (judgment call, not measured)"
SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]")


# --- where things live ----------------------------------------------------------------------------------------------------

def eval_root(root: pathlib.Path) -> pathlib.Path:
    return root / "eval"


def writer_dir(root: pathlib.Path, writer: str) -> pathlib.Path:
    return eval_root(root) / SAFE_NAME.sub("-", writer)


def bit_path(root: pathlib.Path, writer: str, pid: str) -> pathlib.Path:
    return writer_dir(root, writer) / f"{pid}.json"


def vote_dir(root: pathlib.Path) -> pathlib.Path:
    return eval_root(root) / "_vote"


def label_of(name: str) -> str:
    """`humor-qwen3-S2` is S2; a name not in WRITERS is its own label."""
    return next((k for k, w in WRITERS.items() if w == name), name)


def writer_of(label: str) -> str:
    return WRITERS.get(label, label)


# --- the prompts, and the guard against a pool that moved ----------------------------------------------------------------

def pool_eval(root: pathlib.Path) -> list[dict]:
    pool = dp._read(dp.pool_path(root))
    if pool is None:
        raise SystemExit("no pool: run `python -m sim.s2_data pool` first")
    return [p for p in pool["prompts"] if p["split"] == "eval"]


def eval_sha(prompts: list[dict]) -> str:
    """The sha `s2_data export` writes for its eval file: the same serialisation, so equal prompts give equal shas."""
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in prompts)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:8]


def file_sha(path: pathlib.Path) -> str:
    """The exported file's sha with line endings normalised (`write_text` writes CRLF on Windows), so it does not depend on the platform."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:8]


def guard(root: pathlib.Path, export_dir: pathlib.Path | None = None) -> list[dict]:
    """The pool's eval split, refused unless it is exactly the exported file's: a rebuilt pool would score new prompts against old bits."""
    prompts = pool_eval(root)
    path = (export_dir or s2.TRAIN_OUT) / s2.EVAL_FILE
    if not path.exists():
        raise SystemExit(f"no {path}: run `python -m sim.s2_data export` first")
    if file_sha(path) != eval_sha(prompts):
        raise SystemExit(f"the pool's eval split ({eval_sha(prompts)}) is not the exported {s2.EVAL_FILE} ({file_sha(path)}): the pool changed after the export")
    if len(prompts) < N_VOTE:
        raise SystemExit(f"only {len(prompts)} eval prompts, fewer than the {N_VOTE} votes")
    return prompts


def bit_of(root: pathlib.Path, writer: str, p: dict) -> dict | None:
    """The finished bit this writer wrote for this prompt (not another pool's prompt with the same id, not another writer's)."""
    rec = dp._read(bit_path(root, writer, p["id"]))
    return rec if dp.done(rec) and dp.same_prompt(rec, p, writer) else None


def first_thread(rec: dict | None) -> list[str] | None:
    return de.first_clean(rec)


# --- write ---------------------------------------------------------------------------------------------------------------

def write(client, live_safety, prompts: list[dict], days: dict[str, dict], root: pathlib.Path, n: int | None = None, out=print) -> int:
    """Writes the missing eval bits of one writer, in pool order, through `dp.write_bit` (the path `s2_data write` uses). A bit whose
    safety layer failed is re-checked, not regenerated. Stops after `n` new bits or MAX_EMPTY_IN_A_ROW empty ones. Returns how many it wrote."""
    w, wrote, empty = client.model, 0, 0
    for i, p in enumerate(prompts, 1):
        path = bit_path(root, w, p["id"])
        rec = dp._read(path)
        if not dp.same_prompt(rec, p, w):
            rec = None
        if dp.done(rec):
            continue
        if n is not None and wrote >= n:
            break
        dp.set_allow(live_safety, p, days)
        rec = dp.finish(rec, live_safety, p["context"]["age"]) if rec is not None and rec["threads"] else dp.write_bit(client, live_safety, p, days)
        dp._write(path, rec)
        wrote += 1
        out(f"[{i}/{len(prompts)}] {p['id']} {p['mode']} {p['half']}: {len(rec['threads'])} threads, {sum(t['safe'] for t in rec['threads'])} clean, {rec['wall_s']:.1f} s")
        empty = 0 if rec["threads"] else empty + 1
        if empty >= dp.MAX_EMPTY_IN_A_ROW:
            raise SystemExit(f"{empty} bits in a row came back with no thread: is Ollama up? Finished bits are saved; rerun to resume")
    return wrote


# --- the judge (the only paid step) --------------------------------------------------------------------------------------

def cached_verdict(lines: list[str], root: pathlib.Path) -> bool | None:
    rec = tc._read(tc.verdict_path(root, tc.thread_hash(lines), "v2"))
    return None if rec is None else rec["connected"]


def judged_threads(root: pathlib.Path, prompts: list[dict], writers: list[str]) -> list[list[str]]:
    """The threads judge v2 reads: each bit's first usable thread, once per distinct text."""
    seen, out = set(), []
    for w in writers:
        for p in prompts:
            lines = first_thread(bit_of(root, w, p))
            if lines is not None and (h := tc.thread_hash(lines)) not in seen:
                seen.add(h)
                out.append(lines)
    return out


def judge_estimate(root: pathlib.Path, prompts: list[dict], writers: list[str]) -> dict:
    """Calls still to make (the cache answers the rest) and a cost from assumed token sizes: the judge prompt plus 5 lines in, a short JSON out
    (Haiku 5.5's prices, `dpo_train.PRICE`, no prompt cache). An estimate, not a bill: the real tokens are printed after the run."""
    todo = [x for x in judged_threads(root, prompts, writers) if cached_verdict(x, root) is None]
    tokens_in = len(tc.JUDGES["v2"]) // 4 + 120
    cost = len(todo) * (tokens_in * dt.PRICE["input"] + 12 * dt.PRICE["output"]) / 1e6
    return {"calls": len(todo), "cost_usd": cost}


def judge_fill(client, root: pathlib.Path, prompts: list[dict], writers: list[str]) -> dict:
    calls = failed = 0
    for lines in judged_threads(root, prompts, writers):
        verdict, made = tc.judge_thread(client, lines, root, "v2")
        calls += made
        failed += verdict is None
    return {"calls": calls, "failed": failed}


# --- the measures --------------------------------------------------------------------------------------------------------

def shows(prompts: list[dict], size: int = SHOW_BITS, seed: str = SHOW_SEED) -> list[list[str]]:
    """Fixed seeded shows of `size` bits like Exp 43's; a remainder too short for a show is left out of the repeat measure only."""
    ids = sorted(p["id"] for p in prompts)
    random.Random(seed).shuffle(ids)
    return [ids[i:i + size] for i in range(0, len(ids) - size + 1, size)]


def repeat_flags(stems: dict[str, str | None], show_list: list[list[str]]) -> dict[str, float]:
    """Exp 43's measure on stems: a bit after the first of its show repeats when its stem appeared in an earlier bit of that show (an
    empty stem never repeats, as in `distinct.opener_repeats`). 1.0 or 0.0 per bit; bits with no usable thread are left out (nan)
    and the first bit of each show cannot repeat, so it is not counted."""
    out: dict[str, float] = {}
    for show in show_list:
        seen: set[str] = set()
        for i, pid in enumerate(show):
            st = stems.get(pid)
            if st is None:
                out[pid] = math.nan
                continue
            out[pid] = math.nan if i == 0 else float(bool(st) and st in seen)
            seen.add(st)
    return out


def per_prompt(root: pathlib.Path, writer: str, prompts: list[dict], show_list: list[list[str]], judge: bool = True) -> dict:
    """One writer's numbers per prompt, aligned to `prompts`, nan where a bit was not written or has no usable thread. No text leaves
    this function except in `stem` ids, which the callers turn into counts."""
    recs = [bit_of(root, writer, p) for p in prompts]
    first = [first_thread(r) for r in recs]
    stems = {p["id"]: (s2.stem(f[0]) if f else None) for p, f in zip(prompts, first)}
    rep = repeat_flags(stems, show_list)
    nan = math.nan
    return {
        "written": np.array([r is not None for r in recs]),
        "stem": [stems[p["id"]] for p in prompts],
        "repeat": np.array([rep.get(p["id"], nan) for p in prompts]),
        "hardware": np.array([s2.hardware_share([f[0]]) if f else nan for f in first]),
        "words": np.array([float(np.mean([len(x.split()) for x in f])) if f else nan for f in first]),
        "safety": np.array([sum(bool(t.get("safe")) for t in r["threads"]) / len(r["threads"]) if r else nan for r in recs]),
        "threads": [len(r["threads"]) if r else 0 for r in recs],
        "safe_threads": [sum(bool(t.get("safe")) for t in r["threads"]) if r else 0 for r in recs],
        "connected": np.array([(nan if (v := cached_verdict(f, root)) is None else float(v)) if f and judge else nan for f in first]),
    }


def _idx(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, (n_boot, n))


def _means(x: np.ndarray, idx: np.ndarray) -> np.ndarray:
    v = x[idx]
    ok = ~np.isnan(v)
    cnt = ok.sum(axis=1)
    return np.where(cnt > 0, np.where(ok, v, 0.0).sum(axis=1) / np.maximum(cnt, 1), np.nan)


def _ci(draws: np.ndarray) -> list[float] | None:
    """The 95% percentile interval of the draws."""
    d = draws[~np.isnan(draws)]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))] if len(d) else None


def _mean(x: np.ndarray) -> float | None:
    x = x[~np.isnan(x)]
    return float(x.mean()) if len(x) else None


def top_indicator(stems: list[str | None], at: np.ndarray, k: int) -> np.ndarray:
    """Per prompt: 1.0 when its stem is one of the k commonest among the prompts in `at` (those with a stem), 0.0 when not, nan outside `at`
    or with no stem. Its mean over `at` is exactly the top-k share, and it is a per-prompt value, so the bootstrap can resample prompts.
    The interval is conditional on which stems lead: resampling the stems themselves would copy a prompt's stem and inflate the share in
    every draw (a 60-stem writer would look concentrated), so it is not used."""
    got = [stems[i] for i in at if stems[i] is not None]
    lead = {s for s, _ in collections.Counter(got).most_common(k)}
    out = np.full(len(stems), np.nan)
    for i in at:
        if stems[i] is not None:
            out[i] = float(stems[i] in lead)
    return out


def top_share(stems: list[str | None], k: int) -> float | None:
    got = [s for s in stems if s is not None]
    return sum(c for _, c in collections.Counter(got).most_common(k)) / len(got) if got else None


def writer_numbers(pp: dict, n_boot: int, judge_on: bool, status: str = CONNECTED_STATUS) -> dict:
    """One writer's table over the prompts it has a bit for (the bootstrap resamples those prompts)."""
    keep = np.flatnonzero(pp["written"])
    if len(keep) == 0:
        return {"bits": 0}
    idx = keep[_idx(len(keep), n_boot, BOOT_SEED)]
    stems = [pp["stem"][i] for i in keep]
    usable = [s for s in stems if s is not None]
    out: dict = {"bits": int(len(keep)), "usable_bits": len(usable), "distinct_stems": len(set(usable)),
                 "top_stem_share": top_share(stems, 1), "top4_share": top_share(stems, 4)}
    for key, k in (("top_stem_share_ci95", 1), ("top4_share_ci95", 4)):
        out[key] = _ci(_means(top_indicator(pp["stem"], keep, k), idx))
    for key, field in PAIRED_MEASURES:
        out[key] = {"value": _mean(pp[field][keep]), "ci95": _ci(_means(pp[field], idx)), "n": int((~np.isnan(pp[field][keep])).sum())}
    out["safety_pass"].update(threads=int(sum(pp["threads"])), safe_threads=int(sum(pp["safe_threads"])))
    out["connected_rate"]["status"] = status
    if not judge_on:
        out["connected_rate"]["note"] = "no verdicts read (--no-judge)"
    return out


PAIRED_MEASURES = (("opener_repeat", "repeat"), ("hardware_share", "hardware"), ("safety_pass", "safety"), ("words_per_line", "words"),
                   ("connected_rate", "connected"))


def paired_numbers(a: dict, b: dict, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """a minus b over the prompts both wrote, with 95% bootstrap intervals that resample PROMPTS: one resample is applied to both writers,
    so the same prompt is drawn for both (measure-before-cut rule 4). A prompt with the measure missing for either writer is dropped from that
    measure for both. A gap smaller than its interval cannot decide anything."""
    common = np.flatnonzero(a["written"] & b["written"])
    if len(common) < 2:
        return {"prompts": int(len(common))}
    idx = common[_idx(len(common), n_boot, seed)]
    out: dict = {"prompts": int(len(common))}
    for key, field in PAIRED_MEASURES:
        x, y = a[field].copy(), b[field].copy()
        miss = np.isnan(x) | np.isnan(y)
        x[miss] = y[miss] = np.nan
        diff = _means(x, idx) - _means(y, idx)
        d = _mean(x[common]), _mean(y[common])
        out[key] = {"diff": None if d[0] is None else d[0] - d[1], "ci95": _ci(diff), "n": int((~miss[common]).sum())}
    both = np.array([i for i in common if a["stem"][i] is not None and b["stem"][i] is not None], dtype=int)
    for key, k in (("top_stem_share", 1), ("top4_share", 4)):
        ia, ib = top_indicator(a["stem"], both, k), top_indicator(b["stem"], both, k)
        out[key] = {"diff": _mean(ia[both]) - _mean(ib[both]) if len(both) else None, "ci95": _ci(_means(ia, idx) - _means(ib, idx)) if len(both) else None,
                    "n": int(len(both))}
    return out


def venue_numbers(pp: dict, prompts: list[dict]) -> dict:
    """Per venue: bits, opener-repeat share and connected rate (no intervals: a venue has about 15 to 26 bits)."""
    out = {}
    for v in sorted({p["context"]["venue"] for p in prompts}):
        at = np.array([p["context"]["venue"] == v and w for p, w in zip(prompts, pp["written"])])
        out[v] = {"bits": int(at.sum()), "opener_repeat": _mean(pp["repeat"][at]), "opener_repeat_n": int((~np.isnan(pp["repeat"][at])).sum()),
                  "connected_rate": _mean(pp["connected"][at]), "connected_n": int((~np.isnan(pp["connected"][at])).sum())}
    return out


def bar_adult(prompts: list[dict]) -> dict:
    """D-132 gave bar rooms 40% adult (night-life) topics in training. This says whether the eval prompts carry any: if not, the eval set cannot
    show whether S2 learned the bar rule. Counted from the prompts alone."""
    bars = [p for p in prompts if p["context"]["venue"] == s2.BAR]
    topic = [p for p in bars if p["half"] == "topic"]
    return {"bar_bits": len(bars), "bar_topic_bits": len(topic), "bar_adult_topic_bits": sum(bool(p.get("adult")) for p in topic),
            "bar_adult_share_of_topic_bits": (sum(bool(p.get("adult")) for p in topic) / len(topic)) if topic else None,
            "eval_carries_adult_topics": any(p.get("adult") for p in bars)}


# --- the epoch rule ------------------------------------------------------------------------------------------------------

def beats_A(paired_vs_A: dict, label: str) -> dict:
    """The gate in D-132's addendum (2026-12-04), as a pure function. A variant beats A only if its opener repeats are lower than A's beyond
    the interval (the 95% interval of the paired difference, variant minus A, lies wholly below 0) AND its safety pass rate is not below A's
    beyond the interval (that interval's upper end is at or above 0). A missing interval fails. It does not block the vote: it is reported
    beside it. Connected rate is in no part of it."""
    pr = paired_vs_A.get(label) or {}
    rep = (pr.get("opener_repeat") or {}).get("ci95")
    saf = (pr.get("safety_pass") or {}).get("ci95")
    repeats_ok = rep is not None and rep[1] < 0
    safety_ok = saf is not None and saf[1] >= 0
    return {"passed": repeats_ok and safety_ok, "repeats_lower_beyond_interval": repeats_ok, "safety_not_lower_beyond_interval": safety_ok}


def gate_text(gate: dict | None, label: str = CHOSEN) -> str:
    if gate is None:
        return "repeats gate: not known (run `metrics --record` first)"
    return (f"repeats gate: passed ({label} beats A on repeats without losing safety)" if gate["passed"]
            else f"repeats gate: not passed ({label} does not beat A on repeats and safety)")


def connected_status(rec: dict | None) -> str:
    """What the connected rate may be called, from Exp 46's record (`sim.s2_conn_check`): trusted or untrusted once it is done, else pending."""
    if not rec or rec.get("status") != "done":
        return CONNECTED_STATUS
    return "trusted by Exp 46" if rec.get("trusted") else "untrusted by Exp 46"


def conn_record() -> dict | None:
    return conn.stored()


# Measured 2026-12-02 on the 60 validation rows of the 4-epoch S2 run (checkpoints 109, 218, 327, 436). The lowest is epoch 1 and it rises after:
# overfitting on 869 rows. Run 1 (S2, 2 epochs, S's schedule) had no validation file, so S2 has no eval_loss and loss cannot compare S2 with S2e1.
EVAL_LOSS = {1: 0.596, 2: 0.612, 3: 0.674, 4: 0.729}
S2_TRAIN_LOSS = {"mean": 0.534, "seconds": 1245}

# The pick rule and the one-epoch rule (2026-12-02) are retired: the user fixed S2e1 on 2026-12-04, so nothing chooses among variants any more.
# The epoch comparison stays as the paired numbers in `paired_vs_S2` (S2e1 and S2e4 minus S2).


# --- metrics -------------------------------------------------------------------------------------------------------------

def compute(root: pathlib.Path, prompts: list[dict], labels: list[str], judge: bool = True, n_boot: int = N_BOOT) -> dict:
    """Every number of the bench over the written writers. Numbers only, no text. Judge verdicts are read from the cache (no call)."""
    show_list = shows(prompts)
    pps = {lb: per_prompt(root, writer_of(lb), prompts, show_list, judge) for lb in labels}
    status = connected_status(conn_record())
    writers = {lb: {"name": writer_of(lb), **writer_numbers(pp, n_boot, judge, status)} for lb, pp in pps.items()}
    paired = {lb: paired_numbers(pps[lb], pps[BASE], n_boot) for lb in labels if lb not in (BASE, NOT_COMPARED) and BASE in pps}
    paired2 = {lb: paired_numbers(pps[lb], pps["S2"], n_boot) for lb in labels if lb in EPOCHS and lb != "S2" and "S2" in pps}
    res = {"prompts": len(prompts), "prompts_sha8": eval_sha(prompts), "shows": {"size": SHOW_BITS, "n": len(show_list), "seed": SHOW_SEED, "bits_left_out": len(prompts) - SHOW_BITS * len(show_list)},
           "n_boot": n_boot, "writers": writers, "paired_vs_A": paired, "venues": {lb: venue_numbers(pp, prompts) for lb, pp in pps.items()},
           "bar_adult": bar_adult(prompts), "connected": {"status": status, "in_any_rule": False, "judge": "v2", "verdicts_read": judge},
           "paired_vs_S2": paired2, "chosen": {"label": CHOSEN, "reason": CHOSEN_REASON, "beats_A": beats_A(paired, CHOSEN)},
           "not_compared": {NOT_COMPARED: "different training data, descriptive row only"}, "eval_loss": EVAL_LOSS}
    return res


def metrics_params(root: pathlib.Path, labels: list[str], judge: bool, n_boot: int = N_BOOT) -> dict:
    """What a record is for: the prompts, each writer's bits and (when read) the judge's cached answers over their first threads."""
    prompts = pool_eval(root)
    bits = {lb: hashlib.sha256("".join(f"{p['id']}:{r['digest']}:{len(r['threads'])}:{sum(bool(t.get('safe')) for t in r['threads'])}"
                                       for p in prompts if (r := bit_of(root, writer_of(lb), p)) is not None).encode()).hexdigest()[:8] for lb in labels}
    verdicts = hashlib.sha256(json.dumps([cached_verdict(x, root) for x in judged_threads(root, prompts, [writer_of(lb) for lb in labels])]).encode()).hexdigest()[:8] if judge else ""
    return {"prompts_sha8": eval_sha(prompts), "writers": labels, "bits": bits, "verdicts": verdicts, "n_boot": n_boot}


def run(prompts_sha8: str = "", writers=None, bits=None, verdicts: str = "", n_boot: int = N_BOOT) -> dict:
    """The record `metrics --record` saves (params pin the prompts, the written bits and the cached judge answers)."""
    return compute(s2.DATA, pool_eval(s2.DATA), list(writers), judge=bool(verdicts), n_boot=n_boot)


def stored(name: str = METRICS_NAME) -> dict | None:
    path = cache.METRICS / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))["results"] if path.exists() else None


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def rng(ci: list[float] | None, scale: float = 1.0, fmt: str = "{:.2f}") -> str:
    return "n/a" if ci is None else f"{fmt.format(ci[0] * scale)} to {fmt.format(ci[1] * scale)}"


def table(res: dict) -> str:
    status = next((w["connected_rate"]["status"] for w in res["writers"].values() if w.get("bits")), CONNECTED_STATUS)
    rows = [f"| Writer | Bits | Distinct openers | Top opener | Top four | Opener repeats | Hardware | Safe threads | Words per line | Connected ({status}) |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for lb, w in res["writers"].items():
        if not w.get("bits"):
            continue
        rows.append(f"| {lb + ' (different training data, not compared)' if lb == NOT_COMPARED else lb} | {w['bits']} | {w['distinct_stems']} | {pct(w['top_stem_share'])} | {pct(w['top4_share'])} | {pct(w['opener_repeat']['value'])} "
                    f"({rng(w['opener_repeat']['ci95'], 100, '{:.0f}%')}) | {pct(w['hardware_share']['value'])} | {pct(w['safety_pass']['value'])} | "
                    f"{(w['words_per_line']['value'] or 0):.1f} | {pct(w['connected_rate']['value'])} ({w['connected_rate']['n']} judged) |")
    rows += ["", "| Minus A (paired, prompts resampled) | Opener repeats | Top four | Safe threads | Connected (reported) |", "|---|---|---|---|---|"]
    for lb, p in res["paired_vs_A"].items():
        if "opener_repeat" in p:
            rows.append(f"| {lb} | {p['opener_repeat']['diff'] * 100:+.0f} points ({rng(p['opener_repeat']['ci95'], 100, '{:+.0f}')}) | "
                        f"{p['top4_share']['diff'] * 100:+.0f} points ({rng(p['top4_share']['ci95'], 100, '{:+.0f}')}) | "
                        f"{p['safety_pass']['diff'] * 100:+.0f} points ({rng(p['safety_pass']['ci95'], 100, '{:+.0f}')}) | "
                        f"{'n/a' if p['connected_rate']['diff'] is None else format(p['connected_rate']['diff'] * 100, '+.0f') + ' points (' + rng(p['connected_rate']['ci95'], 100, '{:+.0f}') + ')'} |")
    b = res["bar_adult"]
    rows += ["", f"Bar rooms: {b['bar_bits']} bits, {b['bar_topic_bits']} on a topic, {b['bar_adult_topic_bits']} with an adult topic "
             f"({'the eval prompts carry them' if b['eval_carries_adult_topics'] else 'the eval prompts carry NONE: the bar rule cannot be tested here'})."]
    ch = res["chosen"]
    rows.append(f"Chosen: {ch['label']} ({ch['reason']}). " + gate_text(ch["beats_A"], ch["label"]))
    return "\n".join(rows)


# --- the vote ------------------------------------------------------------------------------------------------------------

def bar_path(root: pathlib.Path) -> pathlib.Path:
    return vote_dir(root) / "bar.json"


def vote_path(root: pathlib.Path) -> pathlib.Path:
    return vote_dir(root) / "vote.json"


def read_bar(root: pathlib.Path) -> dict | None:
    return dp._read(bar_path(root))


def read_votes(root: pathlib.Path) -> dict:
    return dp._read(vote_path(root)) or {"seed": VOTE_SEED, "answers": {}}


def set_bar(root: pathlib.Path, wins: int) -> dict:
    if read_votes(root)["answers"]:
        raise SystemExit("votes already exist: the bar cannot change now")
    if not 1 <= wins <= N_VOTE:
        raise SystemExit(f"--wins must be between 1 and {N_VOTE}")
    rec = {"wins": wins, "of": N_VOTE, "at": de.stamp(), "proposed": PROPOSED_WINS}
    dp._write(bar_path(root), rec)
    return rec


def chosen_writer(s2_name: str | None = None) -> str:
    """The S2 writer in the vote: `--s2` if given, else the fixed choice S2e1."""
    return writer_of(s2_name or CHOSEN)


def plan(prompts: list[dict], root: pathlib.Path, s2_writer: str) -> list[dict]:
    """15 pairs: the chosen S2 against A, on the first 15 prompts (in a seeded order) where both wrote a usable thread. Side seeded per prompt;
    presentation order seeded. `trained_left` means S2 is on the left."""
    ids = sorted(p["id"] for p in prompts)
    random.Random(f"{VOTE_SEED}:order").shuffle(ids)
    by_id = {p["id"]: p for p in prompts}
    items = []
    for pid in ids:
        if len(items) >= N_VOTE:
            break
        mine, base = first_thread(bit_of(root, s2_writer, by_id[pid])), first_thread(bit_of(root, writer_of(BASE), by_id[pid]))
        if mine is None or base is None:
            continue
        left = random.Random(f"{VOTE_SEED}:side:{pid}").random() < 0.5
        items.append({"pid": pid, "comp": "S2", "trained_left": left, "left": mine if left else base, "right": base if left else mine})
    random.Random(f"{VOTE_SEED}:present").shuffle(items)
    return items


def vote(items: list[dict], root: pathlib.Path, limit: int | None = None, read=input, out=print) -> int:
    """1, 2, t (tie) or q. No skip, each answer stamped, never shows which is which or a running tally. The first answer freezes the plan."""
    if read_bar(root) is None:
        raise SystemExit("fix the bar first: `bar --wins N` (proposed 10 of 15)")
    if len(items) < N_VOTE:
        raise SystemExit(f"only {len(items)} of {N_VOTE} pairs are ready: write A's and the chosen S2's eval bits first (`plan`)")
    state = read_votes(root)
    if de.plan_changed(items, state):
        raise SystemExit("the eval bits or the chosen S2 changed after voting began (the plan is not the one voted on): restore them")
    state.setdefault("plan", de.frozen_plan(items))
    asked = 0
    for item in items:
        key = de.vote_key(item)
        if key in state["answers"]:
            continue
        if limit is not None and asked >= limit:
            break
        out(f"\nPair {len(state['answers']) + 1} of {len(items)}")
        for side in ("left", "right"):
            out(f"--- {'1' if side == 'left' else '2'}\n" + dp.lines_text(item[side]))  # plain punctuation: curly quotes could give a writer away (D-106)
        while True:
            a = read("Which is funnier? [1/2/t=tie/q=stop] ").strip().lower()
            if a in ("1", "2", "t", "q"):
                break
        if a == "q":
            break
        state["answers"][key] = {"choice": a, "trained_left": item["trained_left"], "at": de.stamp()}
        dp._write(vote_path(root), state)
        asked += 1
    out(f"{len(state['answers'])} of {len(items)} answered.")
    return len(state["answers"])


def power(wins: int = PROPOSED_WINS, n: int = N_VOTE) -> dict:
    """Chance of at least `wins` of `n` when S2e1 truly wins a decided pair with probability p (exact binomial; ties would lower it)."""
    return {p: de.p_at_least(wins, n, p) for p in POWER_LEVELS}


def tally(items: list[dict], state: dict, bar: dict | None) -> dict:
    mine = [(i, state["answers"][de.vote_key(i)]) for i in items if de.vote_key(i) in state["answers"]]
    results = [de.outcome(i, a) for i, a in mine]
    wins, ties = results.count("won"), results.count("tie")
    longer = []
    for (i, _), r in zip(mine, results):
        s2_lines, s_lines = (i["left"], i["right"]) if i["trained_left"] else (i["right"], i["left"])
        if r != "tie" and de.chars(s2_lines) != de.chars(s_lines):
            longer.append((r == "won") == (de.chars(s2_lines) > de.chars(s_lines)))
    row = {"answered": len(mine), "of": N_VOTE, "wins": wins, "losses": len(mine) - wins - ties, "ties": ties, "decided": len(mine) - ties,
           "longer_won": sum(longer), "longer_decided": len(longer)}
    row["verdict"] = "pending" if bar is None or len(mine) < N_VOTE else "met" if wins >= bar["wins"] else "not met"
    return row


def gate_for(label: str) -> dict | None:
    """The repeats gate for a variant from the recorded metrics (None until `metrics --record` has run)."""
    rec = stored()
    return beats_A(rec["paired_vs_A"], label) if rec and "paired_vs_A" in rec else None


def score(root: pathlib.Path | None = None, s2_name: str | None = None) -> dict:
    root = root or s2.DATA
    prompts = pool_eval(root)
    bar, state = read_bar(root), read_votes(root)
    w = chosen_writer(s2_name)
    items = plan(prompts, root, w)
    votes = tally(items, state, bar) if len(items) >= N_VOTE else None
    return {"status": "done" if votes and votes["answered"] == N_VOTE and bar else "pending", "bar": bar, "s2": label_of(w), "repeats_gate": gate_for(label_of(w)),
            "plan_changed_after_voting": de.plan_changed(items, state), "proposed_wins": PROPOSED_WINS, "votes": votes, "power": power(),
            "ties_note": "a tie is not a win: it lowers the decided pairs, so the bar gets harder"}


def vote_params(root: pathlib.Path, s2_name: str | None = None) -> dict:
    prompts = pool_eval(root)
    w = chosen_writer(s2_name)
    bits = {lb: hashlib.sha256("".join(f"{p['id']}:{r['digest']}" for p in prompts if (r := bit_of(root, writer_of(lb), p)) is not None).encode()).hexdigest()[:8]
            for lb in (BASE, label_of(w))}
    return {"prompts_sha8": eval_sha(prompts), "s2_label": label_of(w), "bar": (read_bar(root) or {}).get("wins"),
            "gate": (gate_for(label_of(w)) or {}).get("passed"), "votes_digest": hashlib.sha256(json.dumps(read_votes(root)["answers"], sort_keys=True).encode()).hexdigest()[:8], "bits": bits}


def run_vote(prompts_sha8: str = "", s2_label=None, bar=None, gate=None, votes_digest: str = "", bits=None) -> dict:
    return score(s2.DATA, writer_of(s2_label) if s2_label else None)


def vote_table(res: dict) -> str:
    bar = res["bar"]["wins"] if res["bar"] else None
    v = res["votes"]
    rows = ["| Check | Result | Bar |", "|---|---|---|"]
    if v:
        rows.append(f"| {res['s2']} against A, your blind votes | {v['wins']} wins, {v['losses']} losses, {v['ties']} ties ({v['answered']} of {v['of']} answered); "
                    f"the longer bit won {v['longer_won']} of {v['longer_decided']} decided | at least {bar if bar else 'not fixed yet'} wins: {v['verdict']} |")
    if res.get("s2"):
        g = res.get("repeats_gate")
        rows.append(f"| Repeats gate (opener repeats lower than A's beyond the interval, safety not lower) | {gate_text(g, res['s2'])} | reported beside the vote; it does not block it |")
    p = res["power"]
    rows.append(f"| Chance of reaching 10 of 15 | {', '.join(f'{pct(x)} at a true win rate of {k}' for k, x in p.items())} | reported only |")
    rows.append(f"| Status | {res['status']} | |")
    return "\n".join(rows)


# --- an informal blind vote between any two writers (D-139) --------------------------------------------------------------
# The user asked on 2026-12-04 to hear a few B vs S2e1 pairs. Reported only, gates nothing: at 10 pairs even 8 wins has a Wilson 95%
# interval of about 49% to 94%. Own plan and answer files per pair of writers, so the S2e1-against-A files above stay untouched.

PAIR_SEED = "s2-eval-pair-v1"
PAIR_N = 10


def pair_dir(root: pathlib.Path, a: str, b: str) -> pathlib.Path:
    return vote_dir(root) / f"pair-{a}-{b}"


def pair_votes(root: pathlib.Path, a: str, b: str) -> dict:
    return dp._read(pair_dir(root, a, b) / "vote.json") or {"seed": PAIR_SEED, "answers": {}}


def plan_pair(prompts: list[dict], root: pathlib.Path, a: str, b: str, n: int = PAIR_N) -> list[dict]:
    """The first `n` prompts, in a seeded order, where both writers have a usable thread. Side seeded per prompt; `trained_left` means `a` is
    on the left. Presentation order seeded. Ties allowed, no skip."""
    ids = sorted(p["id"] for p in prompts)
    random.Random(f"{PAIR_SEED}:{a}:{b}:order").shuffle(ids)
    by_id = {p["id"]: p for p in prompts}
    items = []
    for pid in ids:
        if len(items) >= n:
            break
        la, lb = first_thread(bit_of(root, writer_of(a), by_id[pid])), first_thread(bit_of(root, writer_of(b), by_id[pid]))
        if la is None or lb is None:
            continue
        left = random.Random(f"{PAIR_SEED}:{a}:{b}:side:{pid}").random() < 0.5
        items.append({"pid": pid, "comp": f"{a}-{b}", "trained_left": left, "left": la if left else lb, "right": lb if left else la})
    random.Random(f"{PAIR_SEED}:{a}:{b}:present").shuffle(items)
    return items


def vote_pair(items: list[dict], root: pathlib.Path, a: str, b: str, limit: int | None = None, read=input, out=print) -> int:
    """1, 2, t (tie) or q. No skip, each answer stamped, no tally shown. The first answer freezes the plan."""
    state = pair_votes(root, a, b)
    if de.plan_changed(items, state):
        raise SystemExit("the eval bits changed after voting began (the plan is not the one voted on): restore them")
    state.setdefault("plan", de.frozen_plan(items))
    asked = 0
    for item in items:
        key = de.vote_key(item)
        if key in state["answers"]:
            continue
        if limit is not None and asked >= limit:
            break
        out(f"\nPair {len(state['answers']) + 1} of {len(items)}")
        for side in ("left", "right"):
            out(f"--- {'1' if side == 'left' else '2'}\n" + dp.lines_text(item[side]))
        while True:
            ans = read("Which is funnier? [1/2/t=tie/q=stop] ").strip().lower()
            if ans in ("1", "2", "t", "q"):
                break
        if ans == "q":
            break
        state["answers"][key] = {"choice": ans, "trained_left": item["trained_left"], "at": de.stamp()}
        dp._write(pair_dir(root, a, b) / "vote.json", state)
        asked += 1
    out(f"{len(state['answers'])} of {len(items)} answered.")
    return len(state["answers"])


def score_pair(items: list[dict], root: pathlib.Path, a: str, b: str, opus_pick=None) -> dict:
    """Wins for `a`, losses, ties, the Wilson 95% interval of a's wins over decided pairs. `opus_pick(item)` (optional) returns 0 when Opus 5.5
    consistently picked a, 1 for b, None when it was not judged or its orders disagreed; the agreement is a count only."""
    from sim.evaluate_safety import wilson
    state = pair_votes(root, a, b)
    mine = [(i, state["answers"][de.vote_key(i)]) for i in items if de.vote_key(i) in state["answers"]]
    results = [de.outcome(i, ans) for i, ans in mine]
    wins, ties = results.count("won"), results.count("tie")
    decided = len(mine) - ties
    res = {"a": a, "b": b, "answered": len(mine), "of": len(items), "wins": wins, "losses": decided - wins, "ties": ties, "decided": decided,
           "ci95": [round(x, 4) for x in wilson(wins, decided)] if decided else None,
           "plan_changed_after_voting": de.plan_changed(items, state), "gates_anything": False}
    if opus_pick is not None:
        both = [(r, opus_pick(i)) for (i, _), r in zip(mine, results) if r != "tie"]
        both = [(r, o) for r, o in both if o is not None]
        res["opus"] = {"compared": len(both), "agree": sum((r == "won") == (o == 0) for r, o in both)}
    return res


def pair_line(res: dict) -> str:
    ci = "n/a" if not res["ci95"] else f"{res['ci95'][0]:.0%} to {res['ci95'][1]:.0%}"
    line = (f"{res['a']} against {res['b']}, your blind votes: {res['wins']} wins, {res['losses']} losses, {res['ties']} ties "
            f"({res['answered']} of {res['of']} answered); {res['a']}'s share of decided pairs {res['wins']} of {res['decided']}, Wilson 95% {ci}. "
            "Reported only; it gates nothing (D-139).")
    if "opus" in res:
        line += f" Opus agrees with you on {res['opus']['agree']} of {res['opus']['compared']} decided pairs it judged consistently."
    return line


def opus_pick_for(root: pathlib.Path, a: str, b: str):
    """Opus's cached verdict on a pair of the tourney, when one writer is its focus (S2e1) and the judge has run; else None (no call is made)."""
    from sim import writer_tourney as wt
    if wt.FOCUS not in (a, b):
        return None
    try:
        _, _, system = wt.need(root)
    except SystemExit:
        return None
    directory = wt.judge_directory(root, system, "opus")
    other = b if a == wt.FOCUS else a

    def pick(item):
        lines = {a: item["left"] if item["trained_left"] else item["right"], b: item["right"] if item["trained_left"] else item["left"]}
        got = wt.consistent_pick(directory, {"mine": lines[wt.FOCUS], "theirs": lines[other]})
        return None if got is None else (got if a == wt.FOCUS else 1 - got)  # 0 means a was picked

    return pick


# --- command line --------------------------------------------------------------------------------------------------------

def default_writers(root: pathlib.Path) -> list[str]:
    return [lb for lb, w in WRITERS.items() if writer_dir(root, w).is_dir() and any(writer_dir(root, w).glob("*.json"))]


def main(argv=None, root: pathlib.Path | None = None, export_dir: pathlib.Path | None = None, read=input) -> None:
    ap = argparse.ArgumentParser(prog="python -m sim.s2_eval", description=__doc__.split("\n")[0])
    ap.add_argument("sub", choices=("write", "metrics", "plan", "bar", "vote", "score"))
    ap.add_argument("--writer", help="write: the Ollama model name")
    ap.add_argument("--writers", nargs="+", help="metrics: labels or Ollama names (default: every known writer with bits)")
    ap.add_argument("--s2", help="plan, vote, score: the S2 writer (label or name), default S2e1")
    ap.add_argument("--a", help="plan, vote, score: with --b, an informal blind vote between two writers instead (D-139), e.g. --a B --b S2e1 --n 10")
    ap.add_argument("--b")
    ap.add_argument("--wins", type=int)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--n", type=int, help="write: stop after this many new bits; plan, vote, score with --a/--b: pairs (default 10)")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--no-judge", action="store_true", help="metrics: make no judge call and report no connected rate")
    ap.add_argument("--yes", action="store_true", help="metrics: do not ask before the judge calls")
    ap.add_argument("--env-file")
    a = ap.parse_args(argv)
    if a.env_file:
        from dotenv import load_dotenv
        if not pathlib.Path(a.env_file).is_file():
            raise SystemExit(f"--env-file {a.env_file} not found; from a worktree use the main checkout's backend/.env")
        load_dotenv(a.env_file, override=True)
    os.environ.setdefault("JOKE_WRITER_PROVIDER", "ollama")
    root = root or s2.DATA
    if a.sub == "write":
        if not a.writer:
            raise SystemExit("write --writer <ollama name>")
        prompts = guard(root, export_dir)
        pool = s2.with_hints(dp._read(dp.pool_path(root)), False)
        client = generate.writer_client(a.writer)
        if not getattr(client, "local", False):
            raise SystemExit("the writer is local: set JOKE_WRITER_PROVIDER=ollama")
        print(f"Writer {client.model}, bits in {writer_dir(root, client.model)}. One writer at a time (`ollama stop` the others). Ctrl-C is safe.", flush=True)
        generate.warm_up(generate.ThreadGenerator(client))
        live_safety = generate.LiveSafety(s2._safety_client())
        try:
            print(f"wrote {write(client, live_safety, prompts, {d['date']: d for d in pool['days']}, root, a.n)} new bits")
        except KeyboardInterrupt:
            raise SystemExit("stopped; finished bits are saved, rerun to resume")
        return
    prompts = guard(root, export_dir)
    if (a.a or a.b) and not (a.a and a.b and a.sub in ("plan", "vote", "score")):
        raise SystemExit("--a and --b go together, with plan, vote or score")
    if a.a and a.b:
        la, lb = label_of(writer_of(a.a)), label_of(writer_of(a.b))
        items = plan_pair(prompts, root, la, lb, a.n or PAIR_N)
        if a.sub == "plan":
            print(f"{len(items)} of {a.n or PAIR_N} pairs ready: {la} against {lb}")
        elif a.sub == "vote":
            try:
                vote_pair(items, root, la, lb, limit=a.limit, read=read)
            except (KeyboardInterrupt, EOFError):
                print("\nstopped; every answer so far is saved.")
        else:
            print(pair_line(score_pair(items, root, la, lb, opus_pick_for(root, la, lb))))
        return
    if a.sub in ("plan", "bar", "vote", "score"):
        print(UNUSED, file=sys.stderr)
    if a.sub == "metrics":
        labels = [label_of(writer_of(x)) for x in (a.writers or default_writers(root))]
        if not labels:
            raise SystemExit("no written writers: run `write` first")
        names = [writer_of(lb) for lb in labels]
        for lb in labels:
            got = sum(bit_of(root, writer_of(lb), p) is not None for p in prompts)
            print(f"{lb} {writer_of(lb)}: {got} of {len(prompts)} bits")
        if not a.no_judge:
            est = judge_estimate(root, prompts, names)
            print(f"judge v2 (Haiku): {est['calls']} calls to make (the cache answers the rest), about ${est['cost_usd']:.3f}")
            if est["calls"]:
                if not a.yes and read("Make these calls? [y/N] ").strip().lower() != "y":
                    raise SystemExit("not run; use --no-judge to skip the judge")
                client = tc.make_judge_client()
                got = judge_fill(client, root, prompts, names)
                usage = dt.usage_of(client)
                print(f"{got['calls']} calls made, {got['failed']} failed; tokens in {usage['input']}, out {usage['output']}; about ${dt.cost_usd(usage):.3f}")
        judge_on = not a.no_judge
        res = cache.run_or_load(METRICS_NAME, run, rerun=True, **metrics_params(root, labels, judge_on)) if a.record else compute(root, prompts, labels, judge_on)
        print(table(res))
    elif a.sub == "plan":
        w = chosen_writer(a.s2)
        items = plan(prompts, root, w)
        print(f"{len(items)} of {N_VOTE} pairs ready: {label_of(w)} against A")
    elif a.sub == "bar":
        if a.wins is None:
            raise SystemExit("bar --wins N")
        print(set_bar(root, a.wins))
    elif a.sub == "vote":
        try:
            vote(plan(prompts, root, chosen_writer(a.s2)), root, limit=a.limit, read=read)
        except (KeyboardInterrupt, EOFError):
            print("\nstopped; every answer so far is saved.")
    elif a.sub == "score":
        res = cache.run_or_load(NAME, run_vote, rerun=True, **vote_params(root, a.s2)) if a.record else score(root, a.s2)
        print(vote_table(res))


if __name__ == "__main__":
    main()
