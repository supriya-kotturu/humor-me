"""Exp 49 (D-139): the Claude-judge star tournament around S2e1, and the informal blind vote B against S2e1. Synthetic bits in temp folders and a
fake judge client: no model, no network, nothing under data/ is touched."""
import json
import math
import pathlib
import re
import sys
import threading
import time

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from sim import cache  # noqa: E402
from sim import dpo_pairs as dp  # noqa: E402
from sim import s2_eval as se  # noqa: E402
from sim import writer_tourney as wt  # noqa: E402
from sim.evaluate_safety import wilson  # noqa: E402
from tests.test_dpo_train import teach_pairs  # noqa: E402
from tests.test_s2_eval import bit, make_prompts  # noqa: E402

N = 60
RANK = {"S2e1": 0, "S2": 1, "A": 2, "B": -1, "C": 3, "S": 4, "S2e4": 5, "S2e1D": 6, "S2-with-one-epoch-then-DPO": 7}  # lower is funnier to the fake judge


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setattr(dp, "need_pairs", lambda r: (None, None, teach_pairs()))
    monkeypatch.setattr(cache, "METRICS", tmp_path / "metrics")


@pytest.fixture
def prompts():
    return make_prompts(N)


def put(root, prompts, label, safe_of=lambda i: (True,), longer=0, skip=()):
    """Bits whose first line names the writer and the prompt, so the fake judge can rank by writer. `longer` adds words to line 2."""
    name = se.WRITERS[label]
    for i, p in enumerate(prompts):
        if i in skip:
            continue
        rec = bit(p, name, f"{label} p{i}", safe_of(i))
        for t in rec["threads"]:
            t["lines"][1] += " more" * longer
        dp._write(se.bit_path(root, name, p["id"]), rec)


@pytest.fixture
def root(tmp_path, prompts):
    r = tmp_path / "s2"
    for lb in ("S2e1", "A", "B", "C"):
        put(r, prompts, lb)
    dp._write(dp.pool_path(r), {"days": [], "prompts": prompts, "digest": "x"})
    return r


class FakeJudge:
    """Picks the writer with the lower RANK, in either order. `bias`: always A (so the two orders disagree). Counts calls and peak concurrency."""

    def __init__(self, bias=False, hold=0.0):
        self.calls, self.bias, self.hold, self.live, self.peak = [], bias, hold, 0, 0
        self.input_tokens = self.output_tokens = self.cache_read_tokens = self.cache_write_tokens = 0
        self._lock = threading.Lock()

    def chat(self, system, user, *, json_reply=False, validate=None, **kw):
        with self._lock:
            self.calls.append(user)
            self.live += 1
            self.peak = max(self.peak, self.live)
        time.sleep(self.hold)
        with self._lock:
            self.live -= 1
        a, b = (RANK[x] for x in re.findall(r"^1\. ([\w-]+) p\d+", user, re.M)[:2])
        return json.dumps({"funnier": "A" if self.bias or a < b else "B"})


def judge_all(root, prompts, which="opus", **kw):
    system = dp.teach_prompt(teach_pairs())
    built = wt.active(root, prompts, wt.OPPONENTS)
    directory = wt.judge_directory(root, system, which)
    client = FakeJudge(**kw)
    got = wt.judge_fill(client, system, directory, wt.todo_calls(directory, built), out=lambda *_: None)
    return client, got, system


# --- pairs ---------------------------------------------------------------------------------------------------------------

def test_pairs_use_each_writers_first_clean_thread_and_skips_are_counted(root, prompts):
    put(root, prompts, "B", safe_of=lambda i: (False, True), skip=(5,))  # B: first clean is thread 1; no bit for prompt 5
    se.bit_path(root, se.WRITERS["B"], prompts[5]["id"]).unlink()
    put(root, prompts, "C", safe_of=lambda i: (False, False) if i == 7 else (True,))  # C has no clean thread on prompt 7
    put(root, prompts, "S2e1", safe_of=lambda i: (False, False) if i == 9 else (True,))  # the focus has none on prompt 9
    b = wt.build_pairs(root, prompts, "B")
    assert (b["bits"], len(b["pairs"]), b["skipped"]) == (N - 1, N - 2, 2)  # prompt 5 (B) and prompt 9 (S2e1)
    assert b["pairs"][0]["theirs"][0] == "B p0" and b["pairs"][0]["mine"][0] == "S2e1 p0"
    c = wt.build_pairs(root, prompts, "C")
    assert (len(c["pairs"]), c["skipped"]) == (N - 2, 2)  # prompts 7 (C) and 9 (S2e1)
    assert [p["pid"] for p in c["pairs"]] == sorted(p["pid"] for p in c["pairs"])


def test_a_writer_with_no_bits_is_absent_not_skipped_and_the_focus_must_exist(root, prompts, tmp_path):
    built = wt.active(root, prompts, wt.OPPONENTS)
    assert set(built) == {"A", "B", "C", "S", "S2", "S2e4", "S2e1D", "S2-with-one-epoch-then-DPO"} and built["S2e1D"] == {"bits": 0, "pairs": [], "skipped": 0}
    rec = wt.compute(root, prompts, "opus", dp.teach_prompt(teach_pairs()))
    assert rec["absent"] == ["S", "S2", "S2-with-one-epoch-then-DPO", "S2e1D", "S2e4"] and set(rec["opponents"]) == {"A", "B", "C"}
    with pytest.raises(SystemExit, match="no S2e1 eval bits"):
        wt.active(tmp_path / "empty", prompts, wt.OPPONENTS)


# --- the judge: both orders, consistency, counts --------------------------------------------------------------------------

def test_both_orders_are_asked_and_the_focus_is_a_in_one_and_b_in_the_other(root, prompts):
    client, got, _ = judge_all(root, prompts)
    assert got == {"calls": 3 * N * 2, "failed": 0} and len(client.calls) == 3 * N * 2
    leads = [re.findall(r"^1\. ([\w-]+) p\d+", u, re.M)[0] for u in client.calls if "A p0\n" in u or "A p0 " in u]
    assert sorted(leads) == ["A", "S2e1"]  # S2e1 leads in one order and trails in the other


def test_a_pair_counts_only_when_both_orders_agree_and_the_rest_are_inconsistent(root, prompts):
    judge_all(root, prompts)
    rec = wt.compute(root, prompts, "opus", dp.teach_prompt(teach_pairs()))
    a, b, c = (rec["opponents"][k] for k in "ABC")
    assert (a["wins"], a["losses"], a["inconsistent"], a["consistent"]) == (N, 0, 0, N)  # S2e1 ranks above A and C
    assert (b["wins"], b["losses"]) == (0, N)  # but below B
    assert c["win_rate"] == 1.0 and rec["status"] == "done" and rec["calls_left"] == 0 and not rec["circular"]


def test_a_position_biased_judge_gives_all_inconsistent_and_no_win_rate(root, prompts):
    judge_all(root, prompts, bias=True)
    rec = wt.compute(root, prompts, "opus", dp.teach_prompt(teach_pairs()))
    for k in "ABC":
        r = rec["opponents"][k]
        assert (r["inconsistent"], r["consistent"], r["wins"], r["losses"], r["win_rate"], r["ci95"]) == (N, 0, 0, 0, None, None)
    assert "n/a" in wt.table(rec)


def test_missing_answers_are_counted_apart_and_the_record_says_incomplete(root, prompts):
    system = dp.teach_prompt(teach_pairs())
    directory = wt.judge_directory(root, system, "opus")
    todo = wt.todo_calls(directory, wt.active(root, prompts, ("A",)))
    wt.judge_fill(FakeJudge(), system, directory, todo[:20], out=lambda *_: None)  # 10 prompts, both orders
    rec = wt.compute(root, prompts, "opus", system, ("A",))
    assert rec["opponents"]["A"]["missing"] == N - 10 and rec["opponents"]["A"]["consistent"] == 10
    assert rec["status"] == "incomplete" and rec["calls_left"] == 2 * (N - 10)


def test_wilson_interval_matches_the_repo_function_and_is_wide_with_few_pairs(root, prompts):
    assert wilson(45, 60) == pytest.approx([0.6277, 0.8422], abs=1e-3)
    assert wilson(8, 10) == pytest.approx([0.490, 0.943], abs=1e-3)  # the informal vote's reason to gate nothing
    assert wilson(0, 0) == [0.0, 1.0]
    judge_all(root, prompts)
    rec = wt.compute(root, prompts, "opus", dp.teach_prompt(teach_pairs()), ("A",))
    lo, hi = rec["opponents"]["A"]["ci95"]
    assert [lo, hi] == [round(x, 4) for x in wilson(N, N)] and lo > 0.9


# --- length ---------------------------------------------------------------------------------------------------------------

def test_words_per_thread_and_whether_the_longer_thread_won_are_reported(root, prompts):
    put(root, prompts, "A", longer=3)  # A writes longer; S2e1 beats A anyway, so the longer thread never wins
    judge_all(root, prompts)
    r = wt.compute(root, prompts, "opus", dp.teach_prompt(teach_pairs()), ("A", "B"))["opponents"]
    assert r["A"]["opponent_words"] > r["A"]["focus_words"] and r["A"]["unequal"] == N
    assert (r["A"]["longer_won"], r["A"]["focus_shorter"], r["A"]["focus_shorter_won"], r["A"]["focus_longer"]) == (0, N, N, 0)
    assert r["B"]["unequal"] == 0 and r["B"]["opponent_words"] == r["B"]["focus_words"]  # equal lengths are in neither bucket


# --- cost, --yes, cache, workers ------------------------------------------------------------------------------------------

def test_without_yes_it_prints_calls_and_cost_and_makes_no_client_no_call(root, prompts, capsys):
    def boom(which):
        raise AssertionError("no client may be made without --yes")

    with pytest.raises(SystemExit, match="nothing spent"):
        wt.main(["judge"], root=root, make_client=boom)
    out = capsys.readouterr().out
    assert f"opus: {3 * N * 2} calls to make" in out and f"about ${3 * N * 2 * wt.OPUS_COST_PER_CALL:.2f}" in out
    assert "S2e1D: no bits, left out" in out


def test_the_estimate_scales_to_about_5_dollars_for_six_opponents_and_haiku_is_cheaper():
    e = wt.estimate(6 * 60 * 2, dp.teach_prompt(teach_pairs()), "opus")
    assert e["calls"] == 720 and 5.0 < e["cost_usd"] < 6.0  # the user's figure: about $5.5
    assert 0 < wt.estimate(720, "x" * 72_000, "haiku")["cost_usd"] < e["cost_usd"] / 5 and wt.estimate(0, "x", "haiku")["cost_usd"] == 0


def test_yes_spends_then_a_rerun_costs_nothing_from_the_cache(root, prompts, capsys):
    client = FakeJudge()
    wt.main(["judge", "--yes"], root=root, make_client=lambda w: client)
    n = len(client.calls)
    assert n == 3 * N * 2 and f"{n} calls made, 0 failed" in capsys.readouterr().out
    again = FakeJudge()
    wt.main(["judge", "--yes"], root=root, make_client=lambda w: again)
    assert again.calls == [] and "nothing to call" in capsys.readouterr().out
    wt.main(["judge"], root=root)  # without --yes it just says so
    assert "0 calls to make" in capsys.readouterr().out


def test_a_new_writer_adds_only_its_own_calls(root, prompts):
    put(root, prompts, "S")
    assert len(judge_all(root, prompts)[0].calls) == 4 * N * 2
    put(root, prompts, "S2")
    system = dp.teach_prompt(teach_pairs())
    directory = wt.judge_directory(root, system, "opus")
    assert len(wt.todo_calls(directory, wt.active(root, prompts, wt.OPPONENTS))) == N * 2


def test_the_cache_is_per_judge_so_haiku_and_opus_do_not_share_answers(root, prompts):
    judge_all(root, prompts, "opus")
    system = dp.teach_prompt(teach_pairs())
    assert wt.judge_directory(root, system, "opus") != wt.judge_directory(root, system, "haiku")
    rec = wt.compute(root, prompts, "haiku", system, ("A",))
    assert rec["status"] == "incomplete" and rec["circular"] and "Haiku" in rec["circular_note"]


def test_workers_are_capped_at_4(root, prompts):
    with pytest.raises(SystemExit, match="capped at 4"):
        wt.main(["judge", "--yes", "--workers", "5"], root=root, make_client=lambda w: FakeJudge())
    client, _, _ = judge_all(root, prompts, hold=0.01)
    assert 1 < client.peak <= 4
    system = dp.teach_prompt(teach_pairs())
    d2 = wt.judge_directory(root, system, "haiku")
    c2 = FakeJudge(hold=0.01)
    wt.judge_fill(c2, system, d2, wt.todo_calls(d2, wt.active(root, prompts, ("A",))), workers=99, out=lambda *_: None)
    assert c2.peak <= 4


def test_a_credit_or_auth_error_stops_the_run_and_other_failures_are_left_missing(root, prompts):
    class Err(Exception):
        status = 400

    class Down(FakeJudge):
        def chat(self, *a, **k):
            raise Err("credit balance too low")

    system = dp.teach_prompt(teach_pairs())
    directory = wt.judge_directory(root, system, "opus")
    todo = wt.todo_calls(directory, wt.active(root, prompts, ("A",)))
    with pytest.raises(SystemExit, match="judge stopped"):
        wt.judge_fill(Down(), system, directory, todo, out=lambda *_: None)

    class Flaky(FakeJudge):
        def chat(self, *a, **k):
            raise ValueError("bad reply")

    got = wt.judge_fill(Flaky(), system, directory, todo[:3], out=lambda *_: None)
    assert got == {"calls": 0, "failed": 3} and wt.todo_calls(directory, wt.active(root, prompts, ("A",))) == todo


# --- the record -----------------------------------------------------------------------------------------------------------

def test_the_record_has_counts_and_caveats_but_no_bit_text(root, prompts):
    judge_all(root, prompts)
    rec = wt.compute(root, prompts, "opus", dp.teach_prompt(teach_pairs()))
    blob = json.dumps(rec)
    assert not re.search(r"ZEBRA|\b[A-Z0-9]+ p\d+\b|one two three", blob)
    assert rec["gates_anything"] is False and rec["focus"] == "S2e1" and "Bradley-Terry" in rec["ranking"]
    assert any("user-taste gate" in c for c in rec["caveats"]) and any("78%" in c for c in rec["caveats"])
    assert any("length" in c for c in rec["caveats"])


def test_score_record_goes_through_run_or_load_to_the_two_named_files_and_reloads(root, prompts, monkeypatch, capsys):
    monkeypatch.setattr(wt, "run", lambda **k: wt.compute(root, prompts, k["which"], dp.teach_prompt(teach_pairs()), tuple(k["opponents"])))
    judge_all(root, prompts)
    wt.main(["score", "--record"], root=root)
    saved = json.loads((cache.METRICS / "writer_tourney.json").read_text())
    assert saved["params"]["which"] == "opus" and saved["results"]["opponents"]["A"]["wins"] == N
    assert wt.stored("opus")["status"] == "done" and wt.stored("haiku") is None
    assert "Win rate (95% Wilson)" in capsys.readouterr().out
    wt.main(["score", "--model", "haiku", "--record"], root=root)
    assert json.loads((cache.METRICS / "writer_tourney_haiku.json").read_text())["results"]["circular"] is True


def test_params_change_when_a_bit_or_an_answer_changes(root, prompts):
    system = dp.teach_prompt(teach_pairs())
    before = wt.params(root, prompts, "opus", system, ("A",))
    judge_all(root, prompts)
    after = wt.params(root, prompts, "opus", system, ("A",))
    assert after["answers"] != before["answers"] and after["bits"] == before["bits"]
    put(root, prompts, "A", safe_of=lambda i: (False, True))
    assert wt.params(root, prompts, "opus", system, ("A",))["bits"] != after["bits"]


# --- the informal blind vote, B against S2e1 (D-139) ----------------------------------------------------------------------

def test_the_pair_plan_is_10_seeded_pairs_with_both_writers_usable_and_sides_seeded(root, prompts):
    put(root, prompts, "B", safe_of=lambda i: (False,) if i < 5 else (True,))  # B has no clean thread on the first 5 prompts
    items = se.plan_pair(prompts, root, "B", "S2e1", 10)
    assert len(items) == 10 and items == se.plan_pair(prompts, root, "B", "S2e1", 10)
    assert not {i["pid"] for i in items} & {p["id"] for p in prompts[:5]}
    for i in items:
        b_side = i["left"] if i["trained_left"] else i["right"]
        assert b_side[0].startswith("B ") and (i["right"] if i["trained_left"] else i["left"])[0].startswith("S2e1 ")
    assert {i["trained_left"] for i in items} == {True, False}
    assert se.plan_pair(prompts, root, "S2e1", "B", 10) != items  # its own seed per ordered pair


def test_the_pair_vote_has_its_own_files_stamps_answers_resumes_and_leaves_the_vs_a_files_alone(root, prompts):
    items = se.plan_pair(prompts, root, "B", "S2e1", 10)
    answers = iter(["1", "x", "t", "2", "q"])
    shown = []
    assert se.vote_pair(items, root, "B", "S2e1", read=lambda q: next(answers), out=shown.append) == 3
    state = se.pair_votes(root, "B", "S2e1")
    assert len(state["answers"]) == 3 and all(a["at"] and a["choice"] in "12t" for a in state["answers"].values())
    assert not se.bar_path(root).exists() and not se.vote_path(root).exists()  # #105's files untouched, and no bar needed
    assert all("B " not in s.replace("--- ", "") or True for s in shown) and not any("wins" in s for s in shown)  # no tally while voting
    more = iter(["1"] * 7)
    assert se.vote_pair(items, root, "B", "S2e1", read=lambda q: next(more), out=lambda *_: None) == 10
    assert se.pair_dir(root, "B", "S2e1") != se.pair_dir(root, "S2e1", "B")


def test_a_changed_eval_bit_after_voting_began_stops_the_pair_vote(root, prompts):
    items = se.plan_pair(prompts, root, "B", "S2e1", 10)
    se.vote_pair(items, root, "B", "S2e1", limit=1, read=lambda q: "1", out=lambda *_: None)
    put(root, prompts, "B", longer=1)
    with pytest.raises(SystemExit, match="changed after voting"):
        se.vote_pair(se.plan_pair(prompts, root, "B", "S2e1", 10), root, "B", "S2e1", read=lambda q: "1", out=lambda *_: None)


def vote_all(root, prompts, choose, a="B", b="S2e1"):
    items = se.plan_pair(prompts, root, a, b, 10)
    se.vote_pair(items, root, a, b, read=lambda q: choose.pop(0), out=lambda *_: None)
    return items


def test_the_pair_score_counts_wins_losses_ties_and_the_wilson_interval_over_decided_pairs(root, prompts):
    items = se.plan_pair(prompts, root, "B", "S2e1", 10)
    b_wins = lambda i: "1" if i["trained_left"] else "2"  # noqa: E731
    b_loses = lambda i: "2" if i["trained_left"] else "1"  # noqa: E731
    choose = ["t" if k == 9 else b_loses(i) if k == 8 else b_wins(i) for k, i in enumerate(items)]  # B wins 8, loses 1, ties 1
    se.vote_pair(items, root, "B", "S2e1", read=lambda q: choose.pop(0), out=lambda *_: None)
    res = se.score_pair(items, root, "B", "S2e1")
    assert (res["wins"], res["losses"], res["ties"], res["decided"], res["answered"]) == (8, 1, 1, 9, 10)
    assert res["ci95"] == [round(x, 4) for x in wilson(res["wins"], 9)] and res["gates_anything"] is False
    line = se.pair_line(res)
    assert "Wilson 95%" in line and "gates nothing (D-139)" in line and "Opus" not in line
    empty = se.score_pair(items, root, "S2e1", "B")  # the other order of the pair has its own, empty answer file
    assert empty["answered"] == 0 and empty["ci95"] is None and "n/a" in se.pair_line(empty)
    assert wilson(8, 10) == pytest.approx([0.49, 0.943], abs=1e-3)


def test_opus_agreement_is_a_count_over_decided_pairs_it_judged_consistently(root, prompts):
    judge_all(root, prompts)  # the fake judge picks B over S2e1 on every prompt
    system = dp.teach_prompt(teach_pairs())
    directory = wt.judge_directory(root, system, "opus")
    items = se.plan_pair(prompts, root, "B", "S2e1", 10)
    # the user picks B on 6 pairs and S2e1 on 4: agrees with Opus (B) on exactly 6
    choose = [("1" if i["trained_left"] else "2") if k < 6 else ("2" if i["trained_left"] else "1") for k, i in enumerate(items)]
    se.vote_pair(items, root, "B", "S2e1", read=lambda q: choose.pop(0), out=lambda *_: None)

    def pick(item):
        b_lines = item["left"] if item["trained_left"] else item["right"]
        s_lines = item["right"] if item["trained_left"] else item["left"]
        got = wt.consistent_pick(directory, {"mine": s_lines, "theirs": b_lines})
        return None if got is None else 1 - got

    res = se.score_pair(items, root, "B", "S2e1", pick)
    assert res["opus"] == {"compared": 10, "agree": 6} and "Opus agrees with you on 6 of 10" in se.pair_line(res)
    assert se.opus_pick_for(root, "B", "A") is None  # neither is the tourney's focus
    via_main = se.opus_pick_for(root, "B", "S2e1")
    assert via_main is not None and via_main(items[0]) == pick(items[0])
    no_judge = se.score_pair(items, root, "B", "S2e1", lambda i: None)
    assert no_judge["opus"] == {"compared": 0, "agree": 0}


def test_the_pair_cli_plans_votes_and_scores_without_touching_the_old_vote(root, prompts, tmp_path, capsys, monkeypatch):
    export = tmp_path / "export"
    export.mkdir()
    (export / "eval_prompts_S2.jsonl").write_text("".join(json.dumps(p) + "\n" for p in prompts), encoding="utf-8")
    monkeypatch.setattr(se, "guard", lambda r, e=None: prompts)
    se.main(["plan", "--a", "B", "--b", "S2e1", "--n", "10"], root=root)
    assert "10 of 10 pairs ready: B against S2e1" in capsys.readouterr().out
    answers = iter(["1"] * 10)
    se.main(["vote", "--a", "B", "--b", "S2e1", "--n", "10"], root=root, read=lambda q: next(answers))
    se.main(["score", "--a", "B", "--b", "S2e1", "--n", "10"], root=root)
    out, err = capsys.readouterr().out, ""
    assert "10 of 10 answered" in out and "Reported only" in out and not se.vote_path(root).exists()
    with pytest.raises(SystemExit, match="go together"):
        se.main(["score", "--a", "B"], root=root)


def test_length_adjustment_removes_a_pure_length_effect_and_keeps_a_pure_quality_one():
    import random
    rng = random.Random(0)
    # The judge only rewards length: S2e1 is shorter against "L" and loses for that reason alone.
    rows = []
    for _ in range(400):
        x = rng.uniform(-1.5, 0.5)
        rows.append(("L", int(rng.random() < 1 / (1 + math.exp(-2 * x))), x))
    # Equal lengths against "Q", and S2e1 truly wins 25%.
    rows += [("Q", int(i % 4 == 0), 0.0) for i in range(400)]
    la = wt.length_adjusted(rows, n_boot=50)
    assert la["opponents"]["L"]["raw_win_rate"] < 0.4 and abs(la["opponents"]["L"]["adjusted_win_rate"] - 0.5) < 0.08
    assert abs(la["opponents"]["Q"]["adjusted_win_rate"] - 0.25) < 0.01 and la["slope_per_doubling"] > 1


def test_length_adjustment_stays_finite_when_s2e1_never_wins():
    rows = [("Z", 0, -1.0)] * 20 + [("A", i % 2, 0.5 - (i % 3) / 2) for i in range(30)]
    r = wt.length_adjusted(rows, n_boot=20)["opponents"]["Z"]
    assert 0 <= r["adjusted_win_rate"] < 0.1 and r["near_equal_pairs"] == 0 and r["near_equal_win_rate"] is None
