"""The judging criteria (judge_redo/criteria.py) on small made-up data whose answers are known. No model, no network."""
import csv
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from judge_redo import criteria as cr  # noqa: E402


def pair(pid, a_text="one two", b_text="one two three four", a_writer="q32", b_writer="qn80", human=True):
    return {"pair_id": pid, "prompt_id": f"prompt_{pid}", "human": human,
            "a": {"cand_id": f"prompt_{pid}|{a_writer}|neurotic|0", "joke": a_text},
            "b": {"cand_id": f"prompt_{pid}|{b_writer}|cynic|0", "joke": b_text}}


# --- conventions ---------------------------------------------------------------------------------------------------------

def test_longer_counts_characters_without_whitespace():
    assert cr.chars(" a b\tc\n") == 3
    assert cr.longer(pair("x", "aaaa", "b b b")) == "a"  # 4 characters against 3, though b has more words
    assert cr.longer(pair("x", "ab", "a b")) is None


def test_majority_needs_more_than_half_of_at_least_three_voters_and_not_a_tie():
    votes = [{"pair_id": p, "voter": v, "choice": c} for p, cs in
             {"p1": "aab", "p2": "ab", "p3": "abt", "p4": ["tie", "tie", "a"], "p5": "aaaa"}.items()
             for v, c in zip("vwxyz", cs)]
    votes = [dict(v, choice="tie" if v["choice"] == "t" else v["choice"]) for v in votes]
    maj, why = cr.majority(votes)
    assert maj == {"p1": "a", "p5": "a"}
    assert why == {"fewer_than_3_voters": 1, "no_majority": 1, "majority_said_equal": 1}


def test_votes_are_read_from_the_form_csv_and_a_later_answer_replaces_an_earlier_one(tmp_path):
    cols = ["Timestamp", "Your initials (so your answers count once)", "Pair 1 (s001): which is funnier?", "Pair 2 (o002): which is funnier?"]
    with open(tmp_path / "part1.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerow(["t1", "AB", "Joke A", "Both equal"])
        w.writerow(["t2", "ab ", "Joke B", "Joke A"])  # same person again: replaces the first answers
        w.writerow(["t3", "", "Joke A", "Joke A"])  # no initials: not counted
    got = sorted((v["pair_id"], v["voter"], v["choice"]) for v in cr.read_votes(tmp_path))
    assert got == [("o002", "ab", "a"), ("s001", "ab", "b")]


# --- Part 1 --------------------------------------------------------------------------------------------------------------

def test_j1_counts_a_tie_in_either_order_as_inconsistent():
    v = {"p1": {"ab": "a", "ba": "a"}, "p2": {"ab": "a", "ba": "b"}, "p3": {"ab": "tie", "ba": "tie"}, "p4": {"ab": "b", "ba": "b"}}
    val, n, ci = cr.j1(v)
    assert (val, n) == (0.5, 4) and ci[0] <= 0.5 <= ci[1]


def test_j2_is_the_share_of_non_tie_verdicts_for_the_joke_shown_second():
    # 'ab' shows a first, so picking 'b' is picking second; 'ba' shows b first, so picking 'a' is second
    v = {"p1": {"ab": "b", "ba": "a"}, "p2": {"ab": "b", "ba": "b"}, "p3": {"ab": "tie", "ba": "a"}}
    val, n, _ = cr.j2(v)
    assert n == 5 and val == pytest.approx(4 / 5)


def test_a_judge_that_always_picks_second_fails_j1_and_j2():
    v = {f"p{i}": {"ab": "b", "ba": "a"} for i in range(50)}
    assert cr.j1(v)[0] == 0.0 and cr.status("J1", cr.j1(v)[0]) == "FAIL"
    assert cr.j2(v)[0] == 1.0 and cr.status("J2", cr.j2(v)[0]) == "FAIL"


def test_j3_only_uses_pairs_where_people_picked_the_shorter_joke():
    pairs = {p: pair(p) for p in ("p1", "p2", "p3")}  # b is longer in every pair
    maj = {"p1": "a", "p2": "a", "p3": "b"}  # people picked shorter on p1, p2
    v = {"p1": {"ab": "b", "ba": "b"}, "p2": {"ab": "a", "ba": "tie"}, "p3": {"ab": "b", "ba": "b"}}
    val, n, _ = cr.j3(v, pairs, maj)
    assert n == 2 and val == pytest.approx(2 / 3)  # verdicts b, b, a (the tie dropped): 2 of 3 picked longer
    ref, nref = cr.j3_reference(v, pairs)
    assert nref == 5 and ref == pytest.approx(4 / 5)


def test_j4_needs_both_orders_to_agree_with_the_majority():
    v = {"p1": {"ab": "a", "ba": "a"}, "p2": {"ab": "a", "ba": "b"}, "p3": {"ab": "b", "ba": "b"}}
    val, n, _ = cr.j4(v, {"p1": "a", "p2": "a", "p3": "a"})
    assert n == 3 and val == pytest.approx(1 / 3)


def test_j5_is_each_voters_agreement_with_the_others_majority():
    votes = [{"pair_id": "p1", "voter": v, "choice": c} for v, c in zip("xyz", "aab")]
    votes += [{"pair_id": "p2", "voter": v, "choice": c} for v, c in zip("xyz", "bbb")]
    val, n = cr.j5(votes)
    # x: p1 others (a, b) no majority; p2 others (b, b) -> agrees: 1.0. y the same: 1.0. z: p1 others (a, a) -> disagrees,
    # p2 agrees: 0.5. Mean 2.5 / 3.
    assert n == 3 and val == pytest.approx(2.5 / 3)


def test_j6_is_the_own_family_win_rate_minus_the_other_family_judges():
    pairs = {f"p{i}": pair(f"p{i}", a_writer="q32", b_writer="qn80") for i in range(10)}
    pairs["same"] = pair("same", a_writer="q32", b_writer="q32")  # one family only: left out
    biased = {p: {"ab": "a", "ba": "a"} for p in pairs}  # always the Qwen2.5 writer
    fair = {p: ({"ab": "a", "ba": "a"} if i % 2 else {"ab": "b", "ba": "b"}) for i, p in enumerate(pairs)}
    d, n = cr.j6(biased, fair, pairs, "Qwen2.5")
    assert n == 20 and d == pytest.approx(1.0 - 0.5)
    assert cr.status("J6", d) == "FAIL" and cr.status("J6", 0.04) == "PASS" and cr.status("J6", -0.06) == "FAIL"


def test_verdicts_are_read_into_the_pairs_frame_whichever_joke_was_shown_first(tmp_path):
    p = pair("p1")
    rows = [{"prompt_id": "prompt_p1", "a": p["a"]["cand_id"], "b": p["b"]["cand_id"], "winner": "b"},
            {"prompt_id": "prompt_p1", "a": p["b"]["cand_id"], "b": p["a"]["cand_id"], "winner": "a"},
            ]
    (tmp_path / "t.jsonl").write_text("\n".join(map(json.dumps, rows)))
    assert cr.read_verdicts(tmp_path / "t.jsonl", {"p1": p}) == {"p1": {"ab": "b", "ba": "b"}}


# --- choosing judges -----------------------------------------------------------------------------------------------------

def judge(statuses, j4=0.6, j1=0.85):
    """statuses: one letter per check J1, J2, J3, J4, J6: P pass, F fail, N not run."""
    full = {"P": "PASS", "F": "FAIL", "N": "NOT RUN"}
    return {c: {"status": full[s], "value": {"J4": j4, "J1": j1}.get(c, 0)} for c, s in zip(("J1", "J2", "J3", "J4", "J6"), statuses)}


def test_the_judges_are_the_papers_whatever_the_scores():
    js = {"llama70": judge("PPPPP", j4=0.58), "qwen72": judge("PPPPF", j4=0.60), "q32": judge("PPPPP", j4=0.90)}
    assert cr.choose(js)[:2] == ("llama70", "qwen72")  # q32 scores higher but the paper used Llama and Qwen2.5-72B


def test_if_a_paper_judge_fails_a_check_we_stop_and_say_which():
    train, ev, reason = cr.choose({"llama70": judge("FPPPP"), "qwen72": judge("PPNPP")})
    assert train is None and ev is None and "stop" in reason
    assert "Llama-3.3-70B not passed: J1" in reason and "Qwen2.5-72B not passed: J3" in reason


# --- Part 2 and 3 --------------------------------------------------------------------------------------------------------

def test_kendall_tau_basics():
    assert cr.kendall_tau([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert cr.kendall_tau([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert cr.kendall_tau([1, 2, 3], [1, 3, 2]) == pytest.approx(1 / 3)


def round_robin(order: list[str], pid="x"):
    """Every pair once; the player earlier in `order` always wins."""
    return [{"prompt_id": pid, "a": x, "b": y, "winner": "a"} for i, x in enumerate(order) for y in order[i + 1:]]


def test_bt_elo_orders_players_by_wins_and_centres_on_1000():
    e = cr.bt_elo(round_robin(["p", "q", "r"]) + [{"a": "q", "b": "r", "winner": "tie"}], ["p", "q", "r"])
    assert e["p"] > e["q"] > e["r"] and sum(e.values()) / 3 == pytest.approx(1000)


def test_k1_is_one_for_identical_rankings_and_minus_one_for_reversed():
    order = [f"x|q32|neurotic|{i}" for i in range(6)]
    same = {"x": round_robin(order)}
    assert cr.k1(same, same) == (pytest.approx(1.0), 1)
    assert cr.k1(same, {"x": round_robin(order[::-1])})[0] == pytest.approx(-1.0)


def test_k2_ranks_writer_by_persona_groups_by_mean_elo():
    e1 = {f"p{i}|{w}|{per}|0": base + i for i in range(3) for (w, per), base in
          {("q32", "neurotic"): 1100, ("qn80", "cynic"): 1000, ("q32", "cynic"): 900}.items()}
    e2 = {c: -x for c, x in e1.items()}
    assert cr.k2(e1, e1) == (1.0, 3) and cr.k2(e1, e2)[0] == -1.0


def test_p1_matches_the_paper_when_personas_win_in_its_order_and_ignores_same_persona_matches():
    order = [f"x|q32|{p}|0" for p in cr.PAPER_PERSONAS]
    ms = round_robin(order) + [{"a": "x|q32|wordsmith|0", "b": "x|q32|wordsmith|1", "winner": "a"}]
    tau, rates, n = cr.p1(ms)
    assert tau == pytest.approx(1.0) and n == 15 and rates["neurotic"] == 1.0 and rates["wordsmith"] == 0.0
    assert cr.p1(round_robin(order[::-1]))[0] == pytest.approx(-1.0)


def test_p3_advantages_are_group_z_scores():
    ranked = [{"ranked": [{"elo": x} for x in (900, 1000, 1100)]},
              {"ranked": [{"elo": x} for x in (1000, 1000, 1000, 1300)]}]  # one high joke: three below the mean
    s = cr.p3(ranked)
    assert s["frac_negative"] == pytest.approx(4 / 7, abs=1e-3)
    assert s["mean_elo_spread"] == pytest.approx(250)
    assert s["mean_skewness"] > 0  # the second group is right-skewed, the first symmetric
    assert s["candidates"] == 7


# --- the whole run on a tiny data folder ---------------------------------------------------------------------------------

def test_without_votes_or_judges_everything_is_not_run_and_nothing_is_chosen(tmp_path):
    (tmp_path / "pairs.jsonl").write_text(json.dumps(pair("s001")) + "\n")
    res = cr.evaluate(tmp_path)
    assert all(res["judges"][j][c]["status"] == "NOT RUN" for j in res["judges"] for c in ("J1", "J2", "J3", "J4", "J6"))
    assert res["chosen"]["training"] is None and res["part2"]["K1"]["status"] == "NOT RUN"
    assert "Qwen3-235B" in cr.report(res) and "two GPUs" in res["judges"]["qwen235"]["J1"]["note"]


def test_a_judge_run_without_votes_fills_j1_j2_j6_and_leaves_j3_j4_not_run(tmp_path):
    pairs = [pair(f"s{i:03d}", a_text="short", b_text="much longer joke") for i in range(40)]
    (tmp_path / "pairs.jsonl").write_text("\n".join(map(json.dumps, pairs)))
    rows = []
    for p in pairs:  # this judge always picks the longer joke b, in both orders
        rows.append({"prompt_id": p["prompt_id"], "a": p["a"]["cand_id"], "b": p["b"]["cand_id"], "winner": "b"})
        rows.append({"prompt_id": p["prompt_id"], "a": p["b"]["cand_id"], "b": p["a"]["cand_id"], "winner": "a"})
    (tmp_path / "tryout_llama70.jsonl").write_text("\n".join(map(json.dumps, rows)))
    (tmp_path / "tryout_qn80.jsonl").write_text("\n".join(map(json.dumps, rows)))
    r = cr.evaluate(tmp_path)["judges"]
    assert r["llama70"]["J1"]["status"] == "PASS" and r["llama70"]["J2"]["status"] == "PASS"
    assert r["llama70"]["J3"]["status"] == "NOT RUN" and "100%" in r["llama70"]["J3"]["note"]
    assert r["llama70"]["J6"]["status"] == "PASS"  # no Llama-written jokes
    assert r["qn80"]["J6"]["value"] == 0.0  # same verdicts as the Llama reference: no own-family lean
