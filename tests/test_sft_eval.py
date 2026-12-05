"""Exp 41 (D-126): the SFT-only writer against the base and against B. The plan avoids Exp 38's voted prompts, the vote keeps its
own bar and answers, and the judges' answers sit next to Exp 38's without colliding. Stored fake bits, a fake judge, no network."""
import json
import pathlib
import re
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from sim import dpo_eval as de  # noqa: E402
from sim import dpo_pairs as dp  # noqa: E402
from sim import dpo_train as dt  # noqa: E402
from sim import sft_eval as se  # noqa: E402
from tests.test_dpo_pairs import day, scripted  # noqa: E402
from tests.test_dpo_train import teach_pairs  # noqa: E402

ALL = {**de.WRITERS, **se.WRITERS}  # A, B, C and S
LETTER = {w: k.lower() for k, w in ALL.items()}


@pytest.fixture(scope="module")
def prompts():
    return dt.build_eval_prompts(dp.build_pool([day()]))


def bit(p, writer, chars=0):
    ts = [{"premise": "x", "lines": [f"{p['id']} {LETTER[writer]} t{i} line {j}." + "x" * chars for j in range(5)], "safe": True}
          for i in range(3)]
    return {**{k: p[k] for k in dp.PROMPT_FIELDS}, "id": p["id"], "writer": writer, "threads": ts, "safety_infra_error": False,
            "digest": "d", "wall_s": 5.0}


def fill(root, prompts, skip=(), longer=None):
    dt.write_jsonl(root / "train" / "eval_prompts.jsonl", prompts)
    for p in prompts:
        for k, w in ALL.items():
            if (p["id"], k) not in skip:
                dp._write(dp.bit_path(root, "eval", p["id"], w), bit(p, w, chars=5 if k == longer else 0))


def freeze_exp38(root, prompts):
    dp._write(de.vote_path(root), {"seed": de.VOTE_SEED, "answers": {}, "plan": de.frozen_plan(de.plan(prompts, root))})


@pytest.fixture
def root(tmp_path, prompts):
    fill(tmp_path, prompts)
    freeze_exp38(tmp_path, prompts)
    return tmp_path


def test_the_plan_is_15_s_vs_a_and_15_b_vs_s_on_the_prompts_exp_38_did_not_vote_on(root, prompts):
    items = se.plan(prompts, root)
    assert len(items) == 30 and se.plan(prompts, root) == items  # seeded
    assert sorted(i["comp"] for i in items) == ["B"] * 15 + ["S"] * 15
    assert not {i["pid"] for i in items} & se.voted_before(root) and len({i["pid"] for i in items}) == 30
    for i in items:  # the first writer's lines are on its side, the second's on the other
        first, second = (x.lower() for x in se.COMPS[i["comp"]])
        assert (f" {first} " in i["left"][0]) == i["trained_left"]
        assert f" {second} " in (i["right"] if i["trained_left"] else i["left"])[0]


def test_the_plan_needs_exp_38s_frozen_plan_and_falls_back_to_its_prompts_only_when_short(tmp_path, prompts):
    fill(tmp_path, prompts, skip={(prompts[0]["id"], "S")})
    with pytest.raises(SystemExit, match="Exp 38"):
        se.plan(prompts, tmp_path)
    freeze_exp38(tmp_path, prompts)
    seen = se.voted_before(tmp_path)
    unseen_missing = prompts[0]["id"] not in seen
    items = se.plan(prompts, tmp_path)
    assert len(items) == 30 and prompts[0]["id"] not in {i["pid"] for i in items}
    assert len({i["pid"] for i in items} & seen) == (1 if unseen_missing else 0)


def test_the_vote_keeps_its_own_bar_and_answers_apart_from_exp_38(root, prompts):
    items = se.plan(prompts, root)
    with pytest.raises(SystemExit, match="fix the bar"):
        de.vote(items, root, read=scripted("1"), out=lambda *_: None, bar=se.read_bar(root), path=se.vote_path(root))
    de.set_bar(root, 11)  # Exp 38's bar does not count for Exp 41
    with pytest.raises(SystemExit, match="fix the bar"):
        de.vote(items, root, read=scripted("1"), out=lambda *_: None, bar=se.read_bar(root), path=se.vote_path(root))
    se.set_bar(root, 10)
    out = []
    de.vote(items, root, limit=2, read=scripted("1", "t"), out=out.append, bar=se.read_bar(root), path=se.vote_path(root))
    assert len(se.read_votes(root)["answers"]) == 2 and de.read_votes(root)["answers"] == {}
    assert "qwen3" not in "\n".join(out)
    with pytest.raises(SystemExit, match="cannot change"):
        se.set_bar(root, 9)


def answer_all(items, first_wins):
    return {de.vote_key(i): {"choice": ("1" if i["trained_left"] else "2") if first_wins(i) else ("2" if i["trained_left"] else "1"),
                             "trained_left": i["trained_left"], "at": "x"} for i in items}


def test_the_tally_credits_the_first_writer_on_either_side_and_the_verdict_reads_both(root, prompts):
    se.set_bar(root, 10)
    items = se.plan(prompts, root)
    res = se.tally(items, {"answers": answer_all(items, lambda i: i["comp"] == "S")}, se.read_bar(root))
    assert (res["S"]["wins"], res["S"]["verdict"], res["B"]["wins"], res["B"]["verdict"]) == (15, "met", 0, "not met")
    assert se.verdict(res).startswith("SFT did it")
    res = se.tally(items, {"answers": answer_all(items, lambda i: True)}, se.read_bar(root))
    assert se.verdict(res).startswith("both steps")
    res = se.tally(items, {"answers": answer_all(items, lambda i: i["comp"] == "B")}, se.read_bar(root))
    assert se.verdict(res).startswith("DPO did it")
    half = dict(list(answer_all(items, lambda i: True).items())[:10])
    assert se.verdict(se.tally(items, {"answers": half}, se.read_bar(root))) == "pending"


def test_the_tally_counts_how_often_the_longer_first_writer_won(tmp_path, prompts):
    fill(tmp_path, prompts, longer="S")
    freeze_exp38(tmp_path, prompts)
    items = se.plan(prompts, tmp_path)
    res = se.tally(items, {"answers": answer_all(items, lambda i: True)}, None)
    assert (res["S"]["first_longer_won"], res["S"]["first_longer_decided"]) == (15, 15)  # S longer than A
    assert (res["B"]["first_longer_won"], res["B"]["first_longer_decided"]) == (0, 0)  # B shorter than S


class FakeJudge:
    """Prefers B over S over A, in either order."""
    rank = {"b": 0, "s": 1, "a": 2, "c": 3}

    def __init__(self):
        self.calls, self.input_tokens, self.output_tokens = [], 0, 0

    def chat(self, system, user, *, json_reply=False, validate=None, **kw):
        self.calls.append(user)
        a, b = re.findall(r"e\d{4} ([absc]) t", user)[::5][:2]
        return json.dumps({"funnier": "A" if self.rank[a] < self.rank[b] else "B"})


def test_the_judges_ask_both_comparisons_in_both_orders_under_keys_apart_from_exp_38(root, prompts):
    pairs = teach_pairs()
    n = de.judge_all(FakeJudge(), pairs, prompts, root, "opus", out=lambda *_: None, writers=se.WRITERS, judged=se.JUDGED)
    assert n == len(prompts) * 2 * 2
    t = de.judge_tally(pairs, prompts, root, "opus", se.WRITERS, se.JUDGED)
    assert set(t) == {"SA", "BS"} and t["SA"]["first_wins"] == t["BS"]["first_wins"] == len(prompts)
    assert de.judge_coverage(pairs, prompts, root, "opus")["saved"] == 0  # Exp 38's comparisons are untouched
    assert de.judge_coverage(pairs, prompts, root, "opus", se.WRITERS, se.JUDGED) == {"saved": n, "expected": n}
    assert se.params(root)["judge_calls"]["opus"] == n


def test_score_reports_s_only_for_latency_and_safety_and_is_judge_only_without_votes(root, prompts, monkeypatch):
    monkeypatch.setattr(dp, "need_pairs", lambda r: (None, None, teach_pairs()))
    res = se.score(root)
    assert res["status"] == "judge-only" and res["votes"] is None and "dropped (D-139)" in res["verdict"]
    assert set(res["latency"]["writers"]) == {"S"} and set(res["safety"]) == {"S"}
    assert "| Status | judge-only |" in se.table(res)


def test_judge_only_score_reads_the_judges_marks_the_votes_dropped_with_the_answered_count_and_does_not_fail(root, prompts, monkeypatch):
    pairs = teach_pairs()
    monkeypatch.setattr(dp, "need_pairs", lambda r: (None, None, pairs))
    for which in ("opus", "haiku"):
        de.judge_all(FakeJudge(), pairs, prompts, root, which, out=lambda *_: None, writers=se.WRITERS, judged=se.JUDGED)
    state = {"seed": se.VOTE_SEED, "answers": {f"k{i}": {"choice": "1", "trained_left": True, "at": "t"} for i in range(4)}}  # 4 answered, as in D-139
    dp._write(se.vote_path(root), state)
    res = se.score(root)
    assert res["votes_status"] == {"state": "dropped, D-139", "answered": 4, "of": 30} and res["votes"] is None
    assert res["judges"]["opus"]["SA"]["first_wins"] == res["judges"]["haiku"]["BS"]["first_wins"] == len(prompts)
    t = se.table(res)
    assert "dropped, D-139, 4 answered of 30, not analysed" in t and "opus judge, S over A" in t and "haiku judge, B over S" in t
    assert se.read_votes(root) == state  # the 4 answers stay in the file, untouched


def test_judge_only_score_needs_no_frozen_exp_38_plan(tmp_path, prompts, monkeypatch):
    fill(tmp_path, prompts)  # no freeze_exp38: the plan would stop, judge-only must not
    monkeypatch.setattr(dp, "need_pairs", lambda r: (None, None, teach_pairs()))
    res = se.score(tmp_path)
    assert res["status"] == "judge-only" and res["votes_status"]["answered"] == 0
