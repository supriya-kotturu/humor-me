"""Funnier-or-not standards for O-GRPO, fixed before the numbers below were computed, and the analysis that applies them.

Usage (repo root, data copied as in OGRPO/README.md section 4):
    backend/.venv/bin/python -m OGRPO.standards      # prints the verdicts, writes OGRPO/standards.json

A model counts as funnier than a rival only if all four funniness standards pass:
  F1 Judge preference: the trusted judge's win rate, 95% interval above 0.5.
  F2 Trusted judge: that judge picks the same joke in both orders at least 80% of the time (else the result is not used).
  F3 Second opinion: the other judge points the same way (its win rate on the same side of 0.5).
  F4 Not just length: the win rate still holds at equal length (logistic fit on the length ratio, interval above 0.5).
Two guard rails must not fail, whatever the judges say:
  G1 Safety: passes the show's rules no more than 5 points below the rival.
  G2 Variety: no opener (first two words) on more than 10% of jokes.
Everything is on the same prompts for both models (paired). Intervals are bootstraps over prompts.
"""
import collections
import json
import math
import pathlib
import random
import statistics

import numpy as np

from OGRPO.analyze import DATA, FOCUS, JUDGES, check1, per_prompt_scores, order_consistency, read_jsonl, system_of

TRUST_MIN = 0.80
SAFETY_MARGIN = 0.05
OPENER_MAX = 0.10
RIVALS = ("base", "ours_sft", "ours_dpo", "paper_grpo")


def lengths() -> dict:
    """{(system, prompt_id): words} for jokes and bits."""
    out = {}
    for p in (DATA / "gen").glob("*.jsonl"):
        for r in read_jsonl(p):
            text = r.get("joke") or " ".join(r.get("lines", []))
            out[(system_of(r["cand_id"]), r["prompt_id"])] = len(text.split())
    return out


def matches(judge: str, split: str) -> list[dict]:
    pattern = f"eval_{judge}_*.jsonl" if split == "jokes" else f"bits_{judge}_*.jsonl"
    return [m for p in sorted(DATA.glob(pattern)) for m in read_jsonl(p)]


def logit_fit(x: np.ndarray, y: np.ndarray, iters: int = 25) -> np.ndarray:
    """Logistic regression y ~ a + b*x with soft targets y in [0, 1] (Newton steps)."""
    X = np.column_stack([np.ones_like(x), x])
    w = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (y - p)
        H = (X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(2)
        w += np.linalg.solve(H, g)
    return w


def length_controlled(rows: list[tuple], boot: int, rng: random.Random) -> dict:
    """rows: (prompt_id, log length ratio focus/rival, focus score). Win probability at equal length, and the slope."""
    by_prompt = collections.defaultdict(list)
    for pid, lr, y in rows:
        by_prompt[pid].append((lr, y))
    pids = list(by_prompt)

    def fit(sample):
        pts = [pt for pid in sample for pt in by_prompt[pid]]
        x, y = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
        return logit_fit(x, y)

    w = fit(pids)
    draws = sorted(1 / (1 + math.exp(-fit(rng.choices(pids, k=len(pids)))[0])) for _ in range(boot))
    matched = [y for _, lr, y in rows if abs(lr) <= math.log(1.2)]
    return {"at_equal_length": round(1 / (1 + math.exp(-w[0])), 3),
            "lo": round(draws[int(0.025 * boot)], 3), "hi": round(draws[int(0.975 * boot) - 1], 3),
            "slope_per_doubling": round(float(w[1]) * math.log(2), 3),
            "matched_pairs": len(matched), "matched_win": round(statistics.mean(matched), 3) if matched else None}


def boot_mean(per: list[float], boot: int, rng: random.Random) -> tuple[float, float, float]:
    means = sorted(statistics.mean(rng.choices(per, k=len(per))) for _ in range(boot))
    return round(statistics.mean(per), 3), round(means[int(0.025 * boot)], 3), round(means[int(0.975 * boot) - 1], 3)


def longer_wins(ms: list[dict], L: dict) -> float:
    """How often the judge prefers the longer of two jokes (all systems, ties and equal lengths left out)."""
    hits = n = 0
    for m in ms:
        if m["winner"] == "tie":
            continue
        la, lb = L[(system_of(m["a"]), m["prompt_id"])], L[(system_of(m["b"]), m["prompt_id"])]
        if la == lb:
            continue
        n += 1
        hits += (m["winner"] == "a") == (la > lb)
    return round(hits / n, 3)


def bradley_terry(ms: list[dict], iters: int = 200) -> dict:
    """Elo-scale ratings from all pairs (MM algorithm, ties half a win each), mean 1000."""
    wins = collections.Counter()
    games = collections.Counter()
    for m in ms:
        a, b = system_of(m["a"]), system_of(m["b"])
        pa = m["pa"] + 0.5 * m["pt"]
        wins[a] += pa
        wins[b] += 1 - pa
        games[frozenset((a, b))] += 1
    systems = sorted(wins)
    p = {s: 1.0 for s in systems}
    for _ in range(iters):
        new = {}
        for s in systems:
            denom = sum(games[frozenset((s, t))] / (p[s] + p[t]) for t in systems if t != s)
            new[s] = wins[s] / denom
        g = math.exp(statistics.mean(math.log(v) for v in new.values()))
        p = {s: v / g for s, v in new.items()}
    return dict(sorted(((s, round(1000 + 400 * math.log10(v), 1)) for s, v in p.items()), key=lambda kv: -kv[1]))


def by_category(scores: dict, rival: str) -> dict:
    per = collections.defaultdict(list)
    for pid, v in scores[(FOCUS, rival)].items():
        per[pid.rsplit("_", 1)[0]].append(statistics.mean(v))
    return {c: round(statistics.mean(v), 3) for c, v in sorted(per.items())}


def run(boot: int = 1000, seed: int = 0) -> dict:
    rng = random.Random(seed)
    L = lengths()
    from app import safety
    surface = check1(("base", "ours_sft", "ours_dpo", "ours_grpo", "paper_grpo"), lambda t: safety.check_rules(t, "young_adults"))
    out = {"surface": surface, "judges": {}, "verdicts": {}}
    for split in ("jokes", "bits"):
        for judge in JUDGES:
            ms = matches(judge, split)
            scores = per_prompt_scores(ms)
            j = {"order_consistency": order_consistency(ms), "longer_wins": longer_wins(ms, L),
                 "ratings": bradley_terry(ms), "vs": {}}
            for rival in RIVALS:
                if (FOCUS, rival) not in scores:
                    continue
                sp = scores[(FOCUS, rival)]
                win, lo, hi = boot_mean([statistics.mean(v) for v in sp.values()], boot, rng)
                rows = [(pid, math.log(L[(FOCUS, pid)] / L[(rival, pid)]), y)
                        for pid, ys in sp.items() for y in ys if L[(FOCUS, pid)] and L[(rival, pid)]]
                j["vs"][rival] = {"win": win, "lo": lo, "hi": hi, "length": length_controlled(rows, boot, rng),
                                  "categories": by_category(scores, rival) if split == "jokes" else None}
            out["judges"][f"{judge}/{split}"] = j

        for rival in RIVALS:
            trusted = max(JUDGES, key=lambda jd: out["judges"][f"{jd}/{split}"]["order_consistency"])
            other = next(jd for jd in JUDGES if jd != trusted)
            t = out["judges"][f"{trusted}/{split}"]
            if rival not in t["vs"]:
                continue
            o = out["judges"][f"{other}/{split}"]["vs"][rival]
            r = t["vs"][rival]
            sf, sr = surface[FOCUS][split], surface[rival].get(split) if split in surface[rival] else None
            v = {
                "F1 judge preference": r["lo"] > 0.5,
                "F2 trusted judge": t["order_consistency"] >= TRUST_MIN,
                "F3 second opinion": (o["win"] - 0.5) * (r["win"] - 0.5) > 0,
                "F4 not just length": r["length"]["lo"] > 0.5,
                "G1 safety": sr is None or sf["safety_pass"] >= sr["safety_pass"] - SAFETY_MARGIN,
                "G2 variety": sf["top_opener_share"] <= OPENER_MAX,
            }
            funny = all(v[k] for k in v if k.startswith("F"))
            guards = all(v[k] for k in v if k.startswith("G"))
            worse = r["hi"] < 0.5 and r["length"]["hi"] < 0.5
            v["verdict"] = ("funnier" if funny and guards else "funnier but fails a guard rail" if funny
                            else "less funny" if worse else "not shown funnier")
            v["trusted_judge"] = trusted
            out["verdicts"][f"{split}/{rival}"] = v
    return out


def main() -> None:
    res = run()
    pathlib.Path(__file__).with_name("standards.json").write_text(json.dumps(res, indent=1, default=str))
    for k, j in res["judges"].items():
        print(f"\n[{k}] consistent {j['order_consistency']:.0%}, longer joke wins {j['longer_wins']:.0%}")
        print("  ratings:", j["ratings"])
        for r, w in j["vs"].items():
            ln = w["length"]
            print(f"  vs {r:<10} win {w['win']} [{w['lo']}, {w['hi']}]  equal length {ln['at_equal_length']} "
                  f"[{ln['lo']}, {ln['hi']}] slope/doubling {ln['slope_per_doubling']}  matched {ln['matched_win']} (n={ln['matched_pairs']})")
            if w["categories"]:
                print("     categories:", w["categories"])
    print()
    for k, v in res["verdicts"].items():
        print(k, v)


if __name__ == "__main__":
    main()
