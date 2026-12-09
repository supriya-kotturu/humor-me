"""Does the Dec 6 leaderboard survive controlling for joke length? CPU only, no new judge calls.

Input: the Dec 6 evaluation run (data/ogrpo/eval_<judge>_*.jsonl, every pair judged in both orders, and the jokes in
data/ogrpo/gen/<model>.jsonl): 450 prompts (400 Humor Transfer Bench, 50 SemEval test), 9 models, one joke each.
Each pair's two orders are combined: both pick the same joke = a win; they disagree or either is a tie = half a win each.
Every interval: 1,000 bootstrap resamples over prompts, seed 0, 2.5th and 97.5th percentiles.

1. Words per joke, per model.
2. Length-matched leaderboard: only pairs whose jokes differ by at most 5 words; Bradley-Terry (MM, prior 0.01 per pair,
   as the cluster's bt.py), Elo scale centred on 1000.
3. Bradley-Terry with a length term: P(i beats j) = sigmoid(s_i - s_j + gamma * (L_i - L_j)), L in words, all s and one
   gamma fitted together by maximum likelihood (fractional wins), Newton's method.
4. The original leaderboard with Llama-3.3-70B as the judge, and Kendall tau against Qwen2.5-72B's.

Usage (repo root; numpy needed):
    python -m judge_redo.length_check     # -> results/judge_redo/length_check.md and .json
"""
import collections
import glob
import itertools
import json
import math
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ogrpo"
OUT = ROOT / "results" / "judge_redo"
B, SEED, MAX_GAP = 1000, 0, 5
ELO = 400 / math.log(10)


def model_of(cand_id: str) -> str:
    return cand_id.split("|")[-1]


def load_jokes() -> dict:
    """{(prompt_id, model): words}"""
    out = {}
    for f in sorted((DATA / "gen").glob("*.jsonl")):
        if f.name.endswith(".bits.jsonl"):
            continue
        for r in map(json.loads, open(f)):
            out[(r["prompt_id"], model_of(r["cand_id"]))] = len(r["joke"].split())
    return out


def combined(judge: str) -> list[dict]:
    """One row per (prompt, model pair): x, y (sorted), y_x = x's combined win (1, 0.5 or 0)."""
    by = collections.defaultdict(dict)
    for f in sorted(glob.glob(str(DATA / f"eval_{judge}_*.jsonl"))):
        for m in map(json.loads, open(f)):
            pick = {"a": m["a"], "b": m["b"]}.get(m["winner"])
            by[(m["prompt_id"], frozenset((model_of(m["a"]), model_of(m["b"]))))][model_of(m["a"])] = None if pick is None else model_of(pick)
    rows = []
    for (pid, mp), v in by.items():
        if len(v) != 2:
            continue
        x, y = sorted(mp)
        a, b = v.values()
        win = (1.0 if a == x else 0.0) if a == b and a is not None else 0.5
        rows.append({"prompt_id": pid, "x": x, "y": y, "win_x": win})
    return rows


def bt_mm(W: np.ndarray, prior: float = 0.01, iters: int = 2000) -> np.ndarray:
    n = len(W)
    W = W + prior * (1 - np.eye(n))
    G, tot, p = W + W.T, W.sum(1), np.ones(n)
    for _ in range(iters):
        new = tot / (G / (p[:, None] + p[None, :])).sum(1)
        new *= n / new.sum()
        if np.max(np.abs(new - p)) < 1e-10:
            p = new
            break
        p = new
    r = 400 * np.log10(p)
    return 1000 + r - r.mean()


def per_prompt_wins(rows, models, prompts):
    idx = {m: i for i, m in enumerate(models)}
    P = np.zeros((len(prompts), len(models), len(models)))
    pi = {p: k for k, p in enumerate(prompts)}
    for r in rows:
        k, i, j = pi[r["prompt_id"]], idx[r["x"]], idx[r["y"]]
        P[k, i, j] += r["win_x"]
        P[k, j, i] += 1 - r["win_x"]
    return P


def boot_indices(n_prompts: int):
    rng = np.random.default_rng(SEED)
    return [rng.integers(0, n_prompts, n_prompts) for _ in range(B)]


def leaderboard(rows, models, prompts):
    P = per_prompt_wins(rows, models, prompts)
    point = bt_mm(P.sum(0))
    boots = np.array([bt_mm(P[ix].sum(0)) for ix in boot_indices(len(prompts))])
    return point, np.percentile(boots, 2.5, 0), np.percentile(boots, 97.5, 0)


def fit_length(X: np.ndarray, d: np.ndarray, y: np.ndarray, n_models: int, iters: int = 50):
    """Maximum likelihood for sigmoid(s_i - s_j + gamma * (L_i - L_j)) with fractional outcomes y.
    X: rows' model-difference design (n_rows x n_models), d: length differences. The first model is fixed at 0;
    returns (s centred to mean 0, gamma)."""
    Z = np.hstack([X[:, 1:], d[:, None]])
    w = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Z @ w)))
        g = Z.T @ (y - p)
        H = (Z * (p * (1 - p))[:, None]).T @ Z + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w += step
        if np.max(np.abs(step)) < 1e-10:
            break
    s = np.concatenate([[0.0], w[:-1]])
    return s - s.mean(), w[-1]


def length_model(rows, models, prompts, words):
    idx = {m: i for i, m in enumerate(models)}
    X = np.zeros((len(rows), len(models)))
    d, y, pk = np.zeros(len(rows)), np.zeros(len(rows)), np.zeros(len(rows), dtype=int)
    pi = {p: k for k, p in enumerate(prompts)}
    for n, r in enumerate(rows):
        X[n, idx[r["x"]]], X[n, idx[r["y"]]] = 1, -1
        d[n] = words[(r["prompt_id"], r["x"])] - words[(r["prompt_id"], r["y"])]
        y[n], pk[n] = r["win_x"], pi[r["prompt_id"]]
    s, g = fit_length(X, d, y, len(models))
    rows_of = [np.flatnonzero(pk == k) for k in range(len(prompts))]
    bs, bg = [], []
    for ix in boot_indices(len(prompts)):
        sel = np.concatenate([rows_of[k] for k in ix])
        sb, gb = fit_length(X[sel], d[sel], y[sel], len(models))
        bs.append(sb)
        bg.append(gb)
    bs = 1000 + ELO * np.array(bs)
    return (1000 + ELO * s, np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0),
            g, np.percentile(bg, 2.5), np.percentile(bg, 97.5))


def kendall(a, b) -> float:
    c = d = 0
    for i, j in itertools.combinations(range(len(a)), 2):
        s = (a[i] - a[j]) * (b[i] - b[j])
        c += s > 0
        d += s < 0
    return (c - d) / (c + d) if c + d else 0.0


def separated(models, point, lo, hi):
    order = list(np.argsort(-point))
    return [[models[i], models[j]] for i, j in itertools.combinations(order, 2) if lo[i] > hi[j]]


def board(models, point, lo, hi):
    return {m: {"score": round(float(point[i]), 1), "ci95": [round(float(lo[i]), 1), round(float(hi[i]), 1)]}
            for i, m in enumerate(models)}


def main():
    words = load_jokes()
    rows = combined("qwen72")
    models = sorted({r["x"] for r in rows} | {r["y"] for r in rows})
    prompts = sorted({r["prompt_id"] for r in rows})
    res = {"data": {"judge": "Qwen2.5-72B", "prompts": len(prompts), "models": models, "pairs": len(rows),
                    "half_wins": sum(r["win_x"] == 0.5 for r in rows)}}

    # 1. length per model
    res["words"] = {m: {"mean": round(float(np.mean([words[(p, m)] for p in prompts])), 1),
                        "median": float(np.median([words[(p, m)] for p in prompts]))} for m in models}

    # original, for the summary
    orig = leaderboard(rows, models, prompts)
    res["original"] = {"board": board(models, *orig), "separated": separated(models, *orig)}

    # 2. length-matched
    near = [r for r in rows if abs(words[(r["prompt_id"], r["x"])] - words[(r["prompt_id"], r["y"])]) <= MAX_GAP]
    counts = collections.Counter(f"{r['x']} vs {r['y']}" for r in near)
    matched = leaderboard(near, models, prompts)
    res["length_matched"] = {"max_word_gap": MAX_GAP, "pairs": len(near),
                             "pairs_per_model_pair": {f"{x} vs {y}": counts.get(f"{x} vs {y}", 0)
                                                      for x, y in itertools.combinations(models, 2)},
                             "board": board(models, *matched), "separated": separated(models, *matched)}

    # 3. length term
    s, lo, hi, g, glo, ghi = length_model(rows, models, prompts, words)
    res["length_adjusted"] = {"gamma_per_word": round(float(g), 4), "gamma_ci95": [round(float(glo), 4), round(float(ghi), 4)],
                              "board": board(models, s, lo, hi), "separated": separated(models, s, lo, hi)}

    # 4. Llama as the judge
    lrows = combined("llama70")
    llama = leaderboard(lrows, models, prompts)
    res["llama_judge"] = {"pairs": len(lrows), "half_wins": sum(r["win_x"] == 0.5 for r in lrows),
                          "board": board(models, *llama), "separated": separated(models, *llama),
                          "kendall_tau_vs_qwen72": round(kendall(list(llama[0]), list(orig[0])), 3)}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "length_check.json").write_text(json.dumps(res, indent=1))
    (OUT / "length_check.md").write_text(report(res, models))
    print(report(res, models))


def report(res, models) -> str:
    f = lambda b, m: f"{b[m]['score']:.0f} ({b[m]['ci95'][0]:.0f}–{b[m]['ci95'][1]:.0f})"
    o, lm, la, ll = (res[k]["board"] for k in ("original", "length_matched", "length_adjusted", "llama_judge"))
    order = sorted(models, key=lambda m: -o[m]["score"])
    d = res["data"]
    L = ["# Length check on the Dec 6 leaderboard", "",
         f"Judge Qwen2.5-72B (Llama-3.3-70B in column 5). {d['prompts']} prompts, {len(models)} models, {d['pairs']} pairs, each "
         f"judged in both orders; {d['half_wins']} pairs split or tied (half a win each). 95% ranges: 1,000 resamples of prompts, "
         "seed 0. Code: `judge_redo/length_check.py`.", "",
         "## Summary", "",
         "| Model | Words (mean, median) | Original | Length-matched (≤ 5 words apart) | Length-adjusted | Llama judge |",
         "|---|---|---|---|---|---|"]
    for m in order:
        w = res["words"][m]
        L.append(f"| {m} | {w['mean']}, {w['median']:.0f} | {f(o, m)} | {f(lm, m)} | {f(la, m)} | {f(ll, m)} |")
    a = res["length_adjusted"]
    L += ["", f"- Length-matched pairs: {res['length_matched']['pairs']} of {d['pairs']}.",
          f"- Length term: gamma = {a['gamma_per_word']} per word (95% range {a['gamma_ci95'][0]} to {a['gamma_ci95'][1]}), "
          "in log-odds: each extra word in a joke changes its odds of winning by this much.",
          f"- Kendall tau between the Llama and Qwen2.5-72B rankings: {res['llama_judge']['kendall_tau_vs_qwen72']}.", ""]
    for key, title in (("original", "Original"), ("length_matched", "Length-matched"), ("length_adjusted", "Length-adjusted"),
                       ("llama_judge", "Llama judge")):
        sep = {tuple(p) for p in res[key]["separated"]}
        over = [f"{x} ~ {y}" for x, y in itertools.combinations(sorted(models, key=lambda m: -res[key]["board"][m]["score"]), 2)
                if (x, y) not in sep]
        L.append(f"**{title}: overlapping ranges** ({len(over)} of 36 model pairs; all others are separated): " + (", ".join(over) or "none") + ".")
        L.append("")
    L += ["## Pairs per model pair after length matching", "", "| Model pair | Pairs |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in res["length_matched"]["pairs_per_model_pair"].items()]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
