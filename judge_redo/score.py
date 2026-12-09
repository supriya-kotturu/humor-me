"""Step 2 of the judge redo: score the five judges on the tryout pairs (and against people once votes are in).

For each judge (data/judge_redo/tryout_<judge>.jsonl, copied from Explorer):
  (a) agreement with the human majority: pairs where more than half of the voters picked the same joke; the judge is
      read one order at a time (the way the ranking uses it), averaged over the two orders. 95% Wilson range.
  (b) order consistency: same verdict in both orders. The tie rate is shown next to it, since a judge that always
      says "tie" would look perfectly consistent.
  (c) length bias: share of decided verdicts that pick the longer joke; once votes are in, also the share picking the
      longer joke on pairs where people picked the shorter one.
  (d) self-family bias: on the 100 pairs that mix the two writer models, the share of decided verdicts won by the
      Qwen2.5-32B writer. Qwen2.5 judges (qwen72, q32) and Qwen3 judges (qwen235, qn80) should not differ from Llama
      (another family) or from people; q32 and qn80 ARE the two writers.
  Also: share of decided verdicts that pick the joke shown second (position lean).
Votes: each Google Form's response CSV, one per part, in data/judge_redo/votes/ -> {pair_id, voter, choice}.

Usage (repo root):
    python3 -m judge_redo.score            # -> judge_redo/results.json (numbers only, no joke text)
"""
import collections
import csv
import json
import math
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "judge_redo"
OUT = ROOT / "judge_redo" / "results.json"
JUDGES = {"llama70": "Llama-3.3-70B", "qwen72": "Qwen2.5-72B", "qwen235": "Qwen3-235B", "qn80": "Qwen3-Next-80B",
          "q32": "Qwen2.5-32B"}
COLUMN = re.compile(r"^Pair \d+ \((\w+)\): which is funnier\?$")
CHOICE = {"Joke A": "a", "Joke B": "b", "Both equal": "tie"}


def wilson(k: int, n: int, z: float = 1.96):
    if not n:
        return None, None
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(c - h, 3), round(c + h, 3)


def rate(k, n):
    lo, hi = wilson(k, n)
    return {"share": round(k / n, 3) if n else None, "n": n, "lo": lo, "hi": hi}


def votes() -> list[dict]:
    """Every response CSV in data/judge_redo/votes/ -> [{pair_id, voter, choice}]; a voter is the part + initials,
    and a voter's later answer to the same pair replaces the earlier one."""
    out = {}
    for path in sorted((DATA / "votes").glob("*.csv")):
        for row in csv.DictReader(open(path, encoding="utf-8")):
            who = next((v for k, v in row.items() if k.startswith("Your initials")), "").strip().lower()
            for k, v in row.items():
                m = COLUMN.match(k or "")
                if m and v in CHOICE and who:
                    out[(m.group(1), who)] = {"pair_id": m.group(1), "voter": who, "choice": CHOICE[v]}
    return list(out.values())


def majority(vs: list[dict]) -> dict:
    """{pair_id: 'a' | 'b'} where more than half of that pair's voters (at least 3) picked the same joke."""
    by = collections.defaultdict(list)
    for v in vs:
        by[v["pair_id"]].append(v["choice"])
    out = {}
    for pid, cs in by.items():
        top, n = collections.Counter(cs).most_common(1)[0]
        if len(cs) >= 3 and top != "tie" and n > len(cs) / 2:
            out[pid] = top
    return out


def verdicts(judge: str, pairs: dict) -> dict:
    """{pair_id: {"ab": pick, "ba": pick}}, picks in the pairs.jsonl frame ('a' = the pair's joke a), or 'tie'."""
    by_prompt = {p["prompt_id"]: p for p in pairs.values()}
    out = collections.defaultdict(dict)
    for m in map(json.loads, open(DATA / f"tryout_{judge}.jsonl")):
        p = by_prompt[m["prompt_id"]]
        shown_first = "a" if m["a"] == p["a"]["cand_id"] else "b"
        pick = {"a": m["a"], "b": m["b"]}.get(m["winner"])
        frame = "tie" if pick is None else ("a" if pick == p["a"]["cand_id"] else "b")
        out[p["pair_id"]]["ab" if shown_first == "a" else "ba"] = frame
    return out


def judge_report(v: dict, pairs: dict, maj: dict) -> dict:
    both = [x for x in v.values() if len(x) == 2]
    picks = [(pid, order, x[order]) for pid, x in v.items() for order in x]
    decided = [(pid, o, c) for pid, o, c in picks if c != "tie"]
    longer = lambda pid: "a" if pairs[pid]["words"][0] > pairs[pid]["words"][1] else "b" if pairs[pid]["words"][1] > pairs[pid]["words"][0] else None
    second = lambda o: "b" if o == "ab" else "a"
    rep = {
        "calls": len(picks),
        "order_consistency": rate(sum(x["ab"] == x["ba"] for x in both), len(both)),
        "tie_rate": round(sum(c == "tie" for *_, c in picks) / len(picks), 3),
        "picks_second": rate(sum(c == second(o) for _, o, c in decided), len(decided)),
        "picks_longer": rate(sum(c == longer(p) for p, _, c in decided if longer(p)), sum(1 for p, *_ in decided if longer(p))),
    }
    cross = [(p, c) for p, _, c in decided if pairs[p]["cross_writer"]]
    q32 = lambda p: "a" if pairs[p]["a"]["cand_id"].split("|")[1] == "q32" else "b"
    rep["q32_writer_wins"] = rate(sum(c == q32(p) for p, c in cross), len(cross))
    if maj:
        # per pair: the share of its (up to two) orders that match the majority; the range counts pairs, not calls,
        # since the two orders of one pair are not independent
        per = [sum(c == maj[p] for c in v[p].values()) / len(v[p]) for p in maj if v.get(p)]
        rep["agrees_with_people"] = rate(sum(per), len(per))
        flip = [(p, c) for p, _, c in decided if p in maj and longer(p) and maj[p] != longer(p)]
        rep["picks_longer_when_people_picked_shorter"] = rate(sum(c == longer(p) for p, c in flip), len(flip))
    return rep


def people_report(vs: list[dict], pairs: dict, maj: dict) -> dict:
    by = collections.defaultdict(list)
    for v in vs:
        by[v["pair_id"]].append(v["choice"])
    longer = lambda pid: "a" if pairs[pid]["words"][0] > pairs[pid]["words"][1] else "b"
    q32 = lambda p: "a" if pairs[p]["a"]["cand_id"].split("|")[1] == "q32" else "b"
    cross = [p for p in maj if pairs[p]["cross_writer"]]
    return {"voters": len({v["voter"] for v in vs}), "votes": len(vs),
            "pairs_with_3_votes": sum(len(c) >= 3 for c in by.values()),
            "pairs_with_majority": len(maj),
            "all_agree": rate(sum(len(set(c)) == 1 for c in by.values() if len(c) >= 3), sum(len(c) >= 3 for c in by.values())),
            "majority_picks_longer": rate(sum(maj[p] == longer(p) for p in maj), len(maj)),
            "q32_writer_wins": rate(sum(maj[p] == q32(p) for p in cross), len(cross))}


def main():
    pairs = {p["pair_id"]: p for p in map(json.loads, open(DATA / "pairs.jsonl"))}
    vs = votes() if (DATA / "votes").exists() else []
    maj = majority(vs)
    res = {"pairs": len(pairs), "people": people_report(vs, pairs, maj) if vs else None, "judges": {}}
    for j, name in JUDGES.items():
        if (DATA / f"tryout_{j}.jsonl").exists():
            res["judges"][j] = {"name": name, **judge_report(verdicts(j, pairs), pairs, maj)}
    OUT.write_text(json.dumps(res, indent=1))
    f = lambda r: "—" if r is None or r.get("share") is None else f"{r['share']:.0%} ({r['lo']:.0%}–{r['hi']:.0%})"
    print(f"{'judge':<16}{'same both orders':>24}{'ties':>6}{'picks 2nd':>22}{'picks longer':>22}{'q32 writer wins':>22}{'agrees w/ people':>22}")
    for j, r in res["judges"].items():
        print(f"{r['name']:<16}{f(r['order_consistency']):>24}{r['tie_rate']:>6.0%}{f(r['picks_second']):>22}"
              f"{f(r['picks_longer']):>22}{f(r['q32_writer_wins']):>22}{f(r.get('agrees_with_people')):>22}")
    if res["people"]:
        print("people:", json.dumps(res["people"]))


if __name__ == "__main__":
    main()
