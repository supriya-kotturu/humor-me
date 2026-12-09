"""The judging criteria (judge trust, match with the HumorGen paper, outcome), computed on whatever data exists.

Thresholds are fixed in THRESHOLDS below and must not change after results are seen. A check whose inputs are missing is
reported as NOT RUN with the reason; no other check is put in its place.

Inputs (data/judge_redo/, not committed):
  pairs.jsonl              the ~200 calibration pairs (150 for people), from judge_redo/make_pairs.py
  votes/*.csv              people's votes, one Google Form response CSV per part
  tryout_<judge>.jsonl     each judge's verdicts on every pair, both orders (Explorer, judge_redo/tryout.sh)
  ranked.jsonl             24 candidates per prompt with the training judge's Elo (Explorer, data/sets/ranked.jsonl)
  matches/*.jsonl          the training judge's round-robin matches (Explorer, data/matches/s1_*, s2_*)
  k_<judge>.jsonl          optional: a second judge's round robin on >= 50 prompts, for K1 and K2

Usage (repo root):
    python3 -m judge_redo.criteria    # -> results/judging_criteria_report.md and results/judging_criteria.json
"""
import collections
import itertools
import json
import math
import pathlib
import random
import re
import statistics

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "judge_redo"
RESULTS = ROOT / "results"
SEED, BOOT = 0, 1000

THRESHOLDS = {
    "J1": ("≥ 0.80", lambda v: v >= 0.80),
    "J2": ("0.40–0.60", lambda v: 0.40 <= v <= 0.60),
    "J3": ("≤ 0.50", lambda v: v <= 0.50),
    "J4": ("≥ 0.57", lambda v: v >= 0.57),
    "J6": ("|diff| ≤ 0.05", lambda v: abs(v) <= 0.05),
    "K1": ("mean τ ≥ 0.50", lambda v: v >= 0.50),
    "K2": ("τ ≥ 0.80", lambda v: v >= 0.80),
    "P1": ("τ > 0", lambda v: v > 0),
}
JUDGES = {  # name, model family
    "llama70": ("Llama-3.3-70B", "Llama"),
    "qwen72": ("Qwen2.5-72B", "Qwen2.5"),
    "qwen235": ("Qwen3-235B", "Qwen3"),
    "qn80": ("Qwen3-Next-80B", "Qwen3"),
    "q32": ("Qwen2.5-32B", "Qwen2.5"),
}
PAPER_ROLES = ("llama70", "qwen72")  # the paper ranks training jokes with Llama-3.3-70B, checks with Qwen2.5-72B (App. B); the user: always follow the paper
WRITER_FAMILY = {"q32": "Qwen2.5", "qn80": "Qwen3"}  # the two writer models of the 24-candidate pools
PAPER_PERSONAS = ["neurotic", "absurdist", "cynic", "observer", "optimist", "wordsmith"]  # paper Table 14, best first
PAPER_P3 = {"frac_negative": 0.505, "median": -0.479, "elo_spread": 107}
NOT_RUNNABLE = {"qwen235": "needs two GPUs in one job; the account's GPU queue allows one, and the multi-GPU queue has "
                           "only V100s (too little memory, no FP8)"}


# --- small helpers -------------------------------------------------------------------------------------------------------

def chars(text: str) -> int:
    return len(re.sub(r"\s", "", text))


def longer(pair: dict):
    """'a' or 'b' (more characters after stripping whitespace), None if equal."""
    la, lb = chars(pair["a"]["joke"]), chars(pair["b"]["joke"])
    return None if la == lb else ("a" if la > lb else "b")


def writer(cand_id: str) -> str:
    return cand_id.split("|")[1]


def bootstrap(units: list, stat, n: int = BOOT, seed: int = SEED):
    """95% percentile interval of stat(sample) over resamples of units (pairs or prompts)."""
    if not units:
        return None
    rng = random.Random(seed)
    vals = sorted(v for v in (stat([units[rng.randrange(len(units))] for _ in units]) for _ in range(n)) if v is not None)
    return [round(vals[int(0.025 * len(vals))], 3), round(vals[min(len(vals) - 1, int(0.975 * len(vals)))], 3)] if vals else None


def kendall_tau(x: list, y: list) -> float:
    """Kendall's tau-b between two score lists over the same items."""
    c = d = tx = ty = 0
    for i, j in itertools.combinations(range(len(x)), 2):
        a, b = x[i] - x[j], y[i] - y[j]
        if a == 0 and b == 0:
            continue
        if a == 0:
            tx += 1
        elif b == 0:
            ty += 1
        elif (a > 0) == (b > 0):
            c += 1
        else:
            d += 1
    den = math.sqrt((c + d + tx) * (c + d + ty))
    return (c - d) / den if den else 0.0


# --- people --------------------------------------------------------------------------------------------------------------

COLUMN = re.compile(r"^Pair \d+ \((\w+)\): which is funnier\?$")
CHOICE = {"Joke A": "a", "Joke B": "b", "Both equal": "tie"}


def read_votes(folder: pathlib.Path) -> list[dict]:
    import csv
    out = {}
    for path in sorted(folder.glob("*.csv")):
        for row in csv.DictReader(open(path, encoding="utf-8")):
            who = next((v for k, v in row.items() if k.startswith("Your initials")), "").strip().lower()
            for k, v in row.items():
                m = COLUMN.match(k or "")
                if m and v in CHOICE and who:
                    out[(m.group(1), who)] = {"pair_id": m.group(1), "voter": who, "choice": CHOICE[v]}
    return list(out.values())


def majority(votes: list[dict], min_voters: int = 3) -> tuple[dict, dict]:
    """({pair_id: 'a' | 'b'}, counts): a joke picked by more than half the voters. Pairs with fewer than min_voters,
    no majority, or a 'tie' majority are left out and counted."""
    by = collections.defaultdict(list)
    for v in votes:
        by[v["pair_id"]].append(v["choice"])
    maj, why = {}, collections.Counter()
    for pid, cs in by.items():
        top, n = collections.Counter(cs).most_common(1)[0]
        if len(cs) < min_voters:
            why["fewer_than_3_voters"] += 1
        elif n <= len(cs) / 2:
            why["no_majority"] += 1
        elif top == "tie":
            why["majority_said_equal"] += 1
        else:
            maj[pid] = top
    return maj, dict(why)


# --- Part 1: judge checks ------------------------------------------------------------------------------------------------

def read_verdicts(path: pathlib.Path, pairs: dict) -> dict:
    """{pair_id: {'ab': pick, 'ba': pick}}: 'ab' = the pair's joke a shown first; pick in {'a', 'b', 'tie'}."""
    by_prompt = {p["prompt_id"]: p for p in pairs.values()}
    out = collections.defaultdict(dict)
    for m in map(json.loads, open(path)):
        p = by_prompt[m["prompt_id"]]
        first_is_a = m["a"] == p["a"]["cand_id"]
        shown = {"a": m["a"], "b": m["b"]}.get(m["winner"])
        out[p["pair_id"]]["ab" if first_is_a else "ba"] = "tie" if shown is None else ("a" if shown == p["a"]["cand_id"] else "b")
    return dict(out)


def consistent(v: dict):
    """The pick if both orders name the same joke, else None (a tie in either order is inconsistent)."""
    return v["ab"] if v.get("ab") == v.get("ba") and v.get("ab") in ("a", "b") else None


def j1(verdicts: dict):
    units = [v for v in verdicts.values() if "ab" in v and "ba" in v]
    f = lambda us: sum(consistent(v) is not None for v in us) / len(us) if us else None
    return f(units), len(units), bootstrap(units, f)


def j2(verdicts: dict):
    second = {"ab": "b", "ba": "a"}
    units = [[(o, c) for o, c in v.items() if c != "tie"] for v in verdicts.values()]
    def f(us):
        flat = [x for u in us for x in u]
        return sum(c == second[o] for o, c in flat) / len(flat) if flat else None
    return f(units), sum(map(len, units)), bootstrap(units, f)


def j3(verdicts: dict, pairs: dict, maj: dict):
    """Pairs where people's majority picked the shorter joke: share of the judge's non-tie verdicts picking the longer."""
    units = [[c == longer(pairs[p]) for c in verdicts[p].values() if c != "tie"]
             for p in maj if p in verdicts and longer(pairs[p]) and maj[p] != longer(pairs[p])]
    def f(us):
        flat = [x for u in us for x in u]
        return sum(flat) / len(flat) if flat else None
    return f(units), len(units), bootstrap(units, f)


def j3_reference(verdicts: dict, pairs: dict):
    """For reference only: share of all non-tie verdicts that pick the longer joke."""
    flat = [c == longer(pairs[p]) for p, v in verdicts.items() if longer(pairs[p]) for c in v.values() if c != "tie"]
    return (sum(flat) / len(flat) if flat else None), len(flat)


def j4(verdicts: dict, maj: dict):
    units = [consistent(verdicts[p]) == maj[p] for p in maj if p in verdicts]
    f = lambda us: sum(us) / len(us) if us else None
    return f(units), len(units), bootstrap(units, f)


def j5(votes: list[dict]):
    """Mean over voters of their agreement with the majority of the other voters (pairs where the others have one)."""
    by = collections.defaultdict(dict)
    for v in votes:
        by[v["pair_id"]][v["voter"]] = v["choice"]
    per = collections.defaultdict(list)
    for pid, vs in by.items():
        for who, c in vs.items():
            others = [x for w, x in vs.items() if w != who]
            if len(others) < 2:
                continue
            top, n = collections.Counter(others).most_common(1)[0]
            if n > len(others) / 2 and top != "tie":
                per[who].append(c == top)
    rates = [sum(x) / len(x) for x in per.values() if x]
    return (statistics.mean(rates) if rates else None), len(rates)


def win_rate_of(verdicts: dict, pairs: dict, family: str):
    """Share of non-tie verdicts won by `family`'s joke, on pairs whose two jokes come from different writer families."""
    flat = []
    for p, v in verdicts.items():
        fa, fb = (WRITER_FAMILY[writer(pairs[p][s]["cand_id"])] for s in ("a", "b"))
        if fa != fb and family in (fa, fb):
            mine = "a" if fa == family else "b"
            flat += [c == mine for c in v.values() if c != "tie"]
    return (sum(flat) / len(flat) if flat else None), len(flat)


def j6(verdicts: dict, ref_verdicts: dict, pairs: dict, family: str):
    mine, n = win_rate_of(verdicts, pairs, family)
    ref, _ = win_rate_of(ref_verdicts, pairs, family)
    return (None if mine is None or ref is None else mine - ref), n


# --- Part 2 and 3: rankings ----------------------------------------------------------------------------------------------

def bt_elo(matches: list[dict], players: list[str], iters: int = 1000, prior: float = 0.01) -> dict:
    """Bradley-Terry by the MM algorithm on the Elo scale (mean 1000); ties are half a win each (as the cluster's bt.py)."""
    idx = {x: i for i, x in enumerate(players)}
    n = len(players)
    w = [[0.0] * n for _ in range(n)]
    for m in matches:
        a, b = idx[m["a"]], idx[m["b"]]
        if m["winner"] == "a":
            w[a][b] += 1
        elif m["winner"] == "b":
            w[b][a] += 1
        else:
            w[a][b] += 0.5
            w[b][a] += 0.5
    w = [[w[i][j] + (prior if i != j else 0) for j in range(n)] for i in range(n)]
    p = [1.0] * n
    for _ in range(iters):
        new = []
        for i in range(n):
            den = sum((w[i][j] + w[j][i]) / (p[i] + p[j]) for j in range(n) if j != i)
            new.append(sum(w[i]) / den if den else p[i])
        s = sum(new)
        new = [x * n / s for x in new]
        done = max(abs(a - b) for a, b in zip(new, p)) < 1e-9
        p = new
        if done:
            break
    r = [400 * math.log10(x) for x in p]
    mean = sum(r) / n
    return {x: 1000 + ri - mean for x, ri in zip(players, r)}


def k1(matches_1: dict, matches_2: dict):
    """matches_k: {prompt_id: [match]} for each judge. Mean per-prompt Kendall tau of the two BT rankings."""
    taus = []
    for pid in sorted(set(matches_1) & set(matches_2)):
        players = sorted({m[s] for m in matches_1[pid] + matches_2[pid] for s in ("a", "b")})
        e1, e2 = bt_elo(matches_1[pid], players), bt_elo(matches_2[pid], players)
        taus.append(kendall_tau([e1[x] for x in players], [e2[x] for x in players]))
    return (statistics.mean(taus) if taus else None), len(taus)


def group_of(cand_id: str) -> str:
    parts = cand_id.split("|")
    return f"{parts[1]}|{parts[2]}"  # writer x persona


def k2(elo_1: dict, elo_2: dict):
    """elo_k: {cand_id: elo}. Kendall tau between the two judges' orders of writer x persona groups by mean Elo."""
    def means(e):
        g = collections.defaultdict(list)
        for c, x in e.items():
            g[group_of(c)].append(x)
        return {k: statistics.mean(v) for k, v in g.items()}
    m1, m2 = means(elo_1), means(elo_2)
    keys = sorted(set(m1) & set(m2))
    return (kendall_tau([m1[k] for k in keys], [m2[k] for k in keys]) if len(keys) > 2 else None), len(keys)


def p1(matches: list[dict]):
    """Pairwise win rate per persona over all non-tie matches (paper Table 14) and Kendall tau against the paper's order."""
    won, played = collections.Counter(), collections.Counter()
    for m in matches:
        if m["winner"] not in ("a", "b"):
            continue
        pa, pb = m["a"].split("|")[2], m["b"].split("|")[2]
        if pa == pb:
            continue  # a persona against itself says nothing about the persona
        win = pa if m["winner"] == "a" else pb
        won[win] += 1
        played[pa] += 1
        played[pb] += 1
    rates = {p: won[p] / played[p] for p in played}
    paper_rank = {p: -i for i, p in enumerate(PAPER_PERSONAS)}
    keys = [p for p in PAPER_PERSONAS if p in rates]
    tau = kendall_tau([rates[p] for p in keys], [paper_rank[p] for p in keys]) if len(keys) > 2 else None
    return tau, {p: round(r, 3) for p, r in sorted(rates.items(), key=lambda x: -x[1])}, sum(played.values()) // 2


def p3(ranked: list[dict]):
    """O-GRPO advantage shape from the per-prompt Elo: A_i = (r_i - mean) / (std + 1e-6), population std."""
    adv, skews, spreads = [], [], []
    for row in ranked:
        e = [c["elo"] for c in row["ranked"]]
        mu, sd = statistics.mean(e), statistics.pstdev(e)
        a = [(x - mu) / (sd + 1e-6) for x in e]
        adv += a
        skews.append(statistics.mean(x ** 3 for x in a))
        spreads.append(max(e) - min(e))
    return {"frac_negative": round(sum(x < 0 for x in adv) / len(adv), 3), "median": round(statistics.median(adv), 3),
            "mean_skewness": round(statistics.mean(skews), 3), "mean_elo_spread": round(statistics.mean(spreads), 1),
            "median_elo_spread": round(statistics.median(spreads), 1), "prompts": len(ranked), "candidates": len(adv)}


# --- selection and report ------------------------------------------------------------------------------------------------

def status(check: str, value):
    return "NOT RUN" if value is None else ("PASS" if THRESHOLDS[check][1](value) else "FAIL")


def choose(judges: dict, roles=PAPER_ROLES):
    """judges: {name: {check: status}}. The judges are the paper's, not picked by score: Llama-3.3-70B trains and
    Qwen2.5-72B evaluates. The checks only decide whether to go on: the training judge must pass J1-J4 and J6 and the
    evaluation judge J1-J4, else stop before re-ranking. Returns (training, evaluation, reason)."""
    train, ev = roles
    core = ("J1", "J2", "J3", "J4")
    failed = lambda j, cs: [c for c in cs if judges.get(j, {}).get(c, {}).get("status") != "PASS"]
    bad_t, bad_e = failed(train, core + ("J6",)), failed(ev, core)
    if bad_t or bad_e:
        why = "; ".join(f"{JUDGES[j][0]} not passed: {', '.join(cs)}" for j, cs in ((train, bad_t), (ev, bad_e)) if cs)
        return None, None, f"the paper's judges (Llama-3.3-70B trains, Qwen2.5-72B evaluates) are not cleared ({why}); stop before re-ranking"
    return train, ev, "the paper's judges: Llama-3.3-70B ranks the training jokes, Qwen2.5-72B evaluates (App. B); both pass their checks"


def row(check, value, ci=None, n=None, why=None, threshold=None, stat=None):
    st = stat or ("NOT RUN" if value is None else status(check, value) if check in THRESHOLDS else "REPORT")
    return {"value": None if value is None else round(value, 3), "ci95": ci, "n": n,
            "threshold": threshold or (THRESHOLDS[check][0] if check in THRESHOLDS else "report only"),
            "status": st, "note": why}


def evaluate(data: pathlib.Path = DATA) -> dict:
    pairs = {p["pair_id"]: p for p in map(json.loads, open(data / "pairs.jsonl"))}
    votes = read_votes(data / "votes") if (data / "votes").exists() else []
    maj, maj_left_out = majority(votes)
    no_votes = "no human votes yet (data/judge_redo/votes/ is empty)"
    res = {"inputs": {"pairs": len(pairs), "pairs_for_people": sum(p["human"] for p in pairs.values()),
                      "voters": len({v["voter"] for v in votes}), "votes": len(votes),
                      "pairs_with_majority": len(maj), "pairs_left_out_of_majority": maj_left_out},
           "judges": {}, "part2": {}, "part3": {}, "part4": {}}
    verdicts = {j: read_verdicts(data / f"tryout_{j}.jsonl", pairs) for j in JUDGES if (data / f"tryout_{j}.jsonl").exists()}
    v5, n5 = j5(votes) if votes else (None, 0)
    res["inputs"]["J5_human_ceiling"] = row("J5", v5, n=n5, why=None if votes else no_votes)

    for j, (name, fam) in JUDGES.items():
        if j not in verdicts:
            why = NOT_RUNNABLE.get(j, "judge has not run yet (job waiting in the Explorer queue)")
            res["judges"][j] = {"name": name, "family": fam, **{c: row(c, None, why=why) for c in ("J1", "J2", "J3", "J4", "J6")}}
            continue
        v = verdicts[j]
        calls = [c for x in v.values() for c in x.values()]
        r = {"name": name, "family": fam, "tie_rate": round(sum(c == "tie" for c in calls) / len(calls), 3), "calls": len(calls)}
        for c, f in (("J1", j1), ("J2", j2)):
            val, n, ci = f(v)
            r[c] = row(c, val, ci=ci, n=n)
        ref, nref = j3_reference(v, pairs)
        if maj:
            val, n, ci = j3(v, pairs, maj)
            r["J3"] = row("J3", val, ci=ci, n=n, why=f"reference: picks the longer joke in {ref:.0%} of {nref} verdicts")
            val, n, ci = j4(v, maj)
            r["J4"] = row("J4", val, ci=ci, n=n)
        else:
            r["J3"] = row("J3", None, why=f"{no_votes}; reference only: picks the longer joke in {ref:.0%} of {nref} verdicts")
            r["J4"] = row("J4", None, why=no_votes)
        own = [f for f in WRITER_FAMILY.values() if f == fam]
        if not own:
            r["J6"] = row("J6", 0.0, n=0, stat="PASS", why=f"no {fam}-written jokes in the pools, so it has no own family to favor")
        elif "llama70" not in verdicts:
            r["J6"] = row("J6", None, why="needs Llama-3.3-70B's verdicts as the other-family reference")
        else:
            d, n = j6(v, verdicts["llama70"], pairs, fam)
            r["J6"] = row("J6", d, n=n, why=f"{fam} writer's win rate under this judge minus under Llama-3.3-70B, mixed pairs only")
        res["judges"][j] = r

    train, ev, reason = choose(res["judges"])
    res["chosen"] = {"training": train, "evaluation": ev, "reason": reason}

    k_files = {j: data / f"k_{j}.jsonl" for j in (train, ev) if j}
    if train and ev and all(f.exists() for f in k_files.values()):
        ms = {}
        for j, f in k_files.items():
            ms[j] = collections.defaultdict(list)
            for m in map(json.loads, open(f)):
                ms[j][m["prompt_id"]].append(m)
        val, n = k1(ms[train], ms[ev])
        res["part2"]["K1"] = row("K1", val, n=n, why=None if n >= 50 else "fewer than 50 prompts")
        e = {j: {c: x for pid in ms[j] for c, x in bt_elo(ms[j][pid], sorted({m[s] for m in ms[j][pid] for s in 'ab'})).items()} for j in ms}
        val, n = k2(e[train], e[ev])
        res["part2"]["K2"] = row("K2", val, n=n)
    else:
        why = "needs a chosen training and evaluation judge first" if not (train and ev) else "the evaluation judge's round robin on ≥ 50 prompts hasn't run"
        res["part2"] = {"K1": row("K1", None, why=why), "K2": row("K2", None, why=why)}

    mfiles = sorted((data / "matches").glob("*.jsonl")) if (data / "matches").exists() else []
    if mfiles:
        tau, rates, n = p1([json.loads(x) for f in mfiles for x in open(f)])
        res["part3"]["P1"] = row("P1", tau, n=n, why=f"current training judge (Llama-3.3-70B); win rates: {rates}")
    else:
        res["part3"]["P1"] = row("P1", None, why="the training judge's matches aren't copied to data/judge_redo/matches/")
    res["part3"]["P2"] = row("P2", None, threshold="SFT and DPO CIs overlap; both above O-GRPO",
                             why="needs the evaluation judge, which isn't chosen yet (the paper's models are downloaded "
                                 "on Explorer: Jayi2424/HumorGen_SFT_7B, _DPO_7B, _GRPO_7B)")
    if (data / "ranked.jsonl").exists():
        shape = p3([json.loads(x) for x in open(data / "ranked.jsonl")])
        res["part3"]["P3"] = {**row("P3", None, threshold=f"paper: {PAPER_P3}", stat="REPORT"), "value": shape,
                              "note": "report only: no pass mark was set; Elo from the current training judge (Llama-3.3-70B)"}
    for c, why in (("M1", "run only after Parts 1–2 pass and the models are retrained with the chosen training judge"),
                   ("M2", "same"), ("M3", "same, and needs a blind human vote"), ("M4", "same, and needs live shows")):
        res["part4"][c] = row(c, None, why=why, threshold={"M1": "no trained model worse than base on pass rate or broken outputs",
                                                            "M2": "a trained model's CI entirely above base's",
                                                            "M3": "one-sided binomial p < 0.05", "M4": "report only"}[c])
    return res


def fmt(x):
    if x is None:
        return "—"
    return f"{x:.3f}" if isinstance(x, float) else str(x)


def report(res: dict) -> str:
    L = ["# Judging criteria report", "",
         "Thresholds were fixed before any result. Every check is listed, pass or fail. NOT RUN means its inputs are missing.", "",
         "## 1. Summary", "", "| ID | Judge | Value | 95% CI | n | Threshold | Status | Note |", "|---|---|---|---|---|---|---|---|"]
    def add(cid, who, r):
        ci = "–".join(f"{c:.3f}" for c in r["ci95"]) if r.get("ci95") else "—"
        val = json.dumps(r["value"]) if isinstance(r["value"], dict) else fmt(r["value"])
        L.append(f"| {cid} | {who} | {val} | {ci} | {fmt(r['n'])} | {r['threshold']} | {r['status']} | {r['note'] or ''} |")
    for j, r in res["judges"].items():
        for c in ("J1", "J2", "J3", "J4", "J6"):
            add(c, r["name"], r[c])
    add("J5", "people", res["inputs"]["J5_human_ceiling"])
    for part in ("part2", "part3", "part4"):
        for c, r in res[part].items():
            add(c, "—", r)
    counts = collections.Counter(r["status"] for part in ("part2", "part3", "part4") for r in res[part].values())
    counts += collections.Counter(res["judges"][j][c]["status"] for j in res["judges"] for c in ("J1", "J2", "J3", "J4", "J6"))
    L += ["", f"**Totals:** {', '.join(f'{k} {v}' for k, v in sorted(counts.items()))}.", "",
          "## 2. Chosen judges", "",
          f"- Training judge: **{res['chosen']['training'] or 'none'}**",
          f"- Evaluation judge: **{res['chosen']['evaluation'] or 'none'}**",
          f"- Reason: {res['chosen']['reason']}", "", "## 3. Failed checks and likely cause", ""]
    fails = [(j, c, res["judges"][j][c]) for j in res["judges"] for c in ("J1", "J2", "J3", "J4", "J6") if res["judges"][j][c]["status"] == "FAIL"]
    fails += [("—", c, r) for part in ("part2", "part3") for c, r in res[part].items() if r["status"] == "FAIL"]
    cause = {"J1": "the judge changes its pick when the jokes swap places, often by leaning to one position (see J2)",
             "J2": "the judge favors the joke shown in one position",
             "J3": "the judge prefers longer jokes even where people preferred the shorter one",
             "J4": "the judge's taste differs from people's, or it is too often inconsistent (an inconsistent pair counts as a miss)",
             "J6": "the judge favors jokes written by its own model family",
             "P1": "our writer models differ from the paper's, so persona strengths can differ"}
    L += [f"- **{c}, {res['judges'][j]['name'] if j != '—' else 'all'}** ({fmt(r['value'])}): {cause.get(c, 'see the numbers')}." for j, c, r in fails] or ["- None."]
    i = res["inputs"]
    L += ["", "## 4. Counts used", "",
          f"- Pairs: {i['pairs']} ({i['pairs_for_people']} shown to people). Voters: {i['voters']}. Votes: {i['votes']}.",
          f"- Pairs with a human majority: {i['pairs_with_majority']}; left out: {i['pairs_left_out_of_majority'] or 'none (no votes)'}."]
    for j, r in res["judges"].items():
        if "calls" in r:
            L.append(f"- {r['name']}: {r['calls']} verdicts, tie rate {r['tie_rate']:.1%}; pairs or verdicts per check: "
                     + ", ".join(f"{c} n={r[c]['n']}" for c in ("J1", "J2", "J3", "J4", "J6") if r[c]["n"] is not None) + ".")
        else:
            L.append(f"- {r['name']}: not run ({r['J1']['note']}).")
    if "P3" in res["part3"]:
        v = res["part3"]["P3"]["value"]
        L.append(f"- P3: {v['prompts']} prompts, {v['candidates']} candidates.")
    return "\n".join(L) + "\n"


def main():
    res = evaluate()
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "judging_criteria.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    (RESULTS / "judging_criteria_report.md").write_text(report(res))
    print(report(res))


if __name__ == "__main__":
    main()
