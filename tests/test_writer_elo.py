"""Exp 50 (D-141): the round robin and its Bradley-Terry fit. Synthetic bits in temp folders and a fake judge: no model, no network."""
import json
import math
import random
import re
import sys

import pytest

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from sim import cache  # noqa: E402
from sim import dpo_pairs as dp  # noqa: E402
from sim import s2_eval as se  # noqa: E402
from sim import writer_elo as we  # noqa: E402
from sim import writer_tourney as wt  # noqa: E402
from tests.test_dpo_train import teach_pairs  # noqa: E402
from tests.test_s2_eval import make_prompts  # noqa: E402
from tests.test_writer_tourney import FakeJudge, put  # noqa: E402

N = 60
RANK = {"A": 3, "B": -1, "C": 4, "S": 5, "S2": 2, "S2e1": 0, "S2e4": 6, "S2-with-one-epoch-then-DPO": -2}  # lower is funnier to the fake judge


class RankJudge(FakeJudge):
    def chat(self, system, user, *, json_reply=False, validate=None, **kw):
        with self._lock:
            self.calls.append(user)
        a, b = (RANK[x] for x in re.findall(r"^1\. ([\w-]+) p\d+", user, re.M)[:2])
        return json.dumps({"funnier": "A" if a < b else "B"})


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setattr(dp, "need_pairs", lambda r: (None, None, teach_pairs()))
    monkeypatch.setattr(cache, "METRICS", tmp_path / "metrics")


@pytest.fixture
def prompts():
    return make_prompts(N)


@pytest.fixture
def root(tmp_path, prompts):
    r = tmp_path / "s2"
    for lb in we.LABELS:
        put(r, prompts, lb)
    dp._write(dp.pool_path(r), {"days": [], "prompts": prompts, "digest": "x"})
    return r


def system():
    return dp.teach_prompt(teach_pairs())


def judge_everything(root, prompts):
    built = we.build_all(root, prompts)
    directory = wt.judge_directory(root, system(), "opus")
    client = RankJudge()
    wt.judge_fill(client, system(), directory, wt.todo_calls(directory, built), out=lambda *_: None)
    return client


# --- the fit -------------------------------------------------------------------------------------------------------------

def synth(true_elo, n_per=600, beta=0.0, seed=1, lr_sd=0.0):
    rng = random.Random(seed)
    obs = []
    writers = list(true_elo)
    for k, (x, y) in enumerate(__import__("itertools").combinations(writers, 2)):
        for _ in range(n_per):
            lr = rng.gauss(0, lr_sd) if lr_sd else 0.0
            z = (true_elo[x] - true_elo[y]) * math.log(10) / 400 + beta * lr
            obs.append((f"{x}-{y}", x, y, int(rng.random() < 1 / (1 + math.exp(-z))), lr))
    return obs, writers


def test_the_fit_recovers_known_elo_gaps_with_the_anchor_at_zero():
    true = {"S2e1": 0.0, "X": 100.0, "Y": 200.0, "Z": -100.0}
    obs, writers = synth(true)
    f = we.fit(obs, writers, length=False)
    for w, e in true.items():
        assert abs(we.ELO * f["theta"][w] - e) < 20
    assert f["theta"]["S2e1"] == 0.0
    res = we.bradley_terry(obs, {}, writers, n_boot=30)
    assert res["ranking"] == ["Y", "X", "S2e1", "Z"]
    for w, e in true.items():
        lo, hi = res["without_length"][w]["elo_ci95"]
        assert lo - 15 <= e <= hi + 15


def test_a_pure_length_effect_gives_equal_strengths_and_a_positive_slope():
    obs, writers = synth({"S2e1": 0.0, "X": 0.0, "Y": 0.0}, beta=1.5, lr_sd=1.0, seed=3)
    f = we.fit(obs, writers, length=True)
    assert f["beta"] > 1.2 and all(abs(we.ELO * t) < 25 for t in f["theta"].values())
    # lengths are random, not tied to a writer, so dropping the term leaves the strengths flat too
    assert all(abs(we.ELO * t) < 25 for t in we.fit(obs, writers, length=False)["theta"].values())


def test_length_tied_to_a_writer_is_taken_out_by_the_slope():
    rng = random.Random(5)
    obs = []
    for _ in range(800):  # X always writes twice the words of S2e1; the judge only likes length
        obs.append(("S2e1-X", "S2e1", "X", int(rng.random() < 1 / (1 + math.exp(1.2))), -1.0))
    for _ in range(800):
        lr = rng.gauss(0, 1)
        obs.append(("S2e1-Y", "S2e1", "Y", int(rng.random() < 1 / (1 + math.exp(-1.2 * lr))), lr))
    writers = ["S2e1", "X", "Y"]
    assert we.ELO * we.fit(obs, writers, False)["theta"]["X"] > 150  # raw: X looks much better
    assert abs(we.ELO * we.fit(obs, writers, True)["theta"]["X"]) < 40  # adjusted: equal


def test_the_transitivity_check_flags_a_cycle():
    # A beats B, B beats C, C beats A, each 80%: no strengths fit that
    obs = []
    for k, (x, y) in {"A-B": ("A", "B"), "B-C": ("B", "C"), "C-A": ("C", "A")}.items():
        obs += [(k, x, y, int(i % 5 != 0), 0.0) for i in range(100)]
    res = we.bradley_terry(obs, {}, ["A", "B", "C"], n_boot=5)
    # anchor is S2e1, absent here, so the first column set is just {A,B,C}: still a valid fit for the check
    assert res["pairings_outside_wilson"] >= 2


# --- prompts and pairs ---------------------------------------------------------------------------------------------------

def test_new_pairings_sample_30_deterministically_and_only_prompts_with_both_threads(root, prompts):
    put(root, prompts, "A", safe_of=lambda i: (False, False) if i in (3, 4) else (True,))
    se.bit_path(root, se.WRITERS["B"], prompts[5]["id"]).unlink()
    a = we.build_pairing(root, prompts, "A", "B")
    b = we.build_pairing(root, prompts, "A", "B")
    assert a == b and len(a["pairs"]) == 30 and (a["usable"], a["skipped"]) == (N - 3, 3)
    pids = [p["pid"] for p in a["pairs"]]
    assert not {prompts[i]["id"] for i in (3, 4, 5)} & set(pids) and len(set(pids)) == 30
    assert (a["mine"], a["theirs"]) == ("A", "B") and a["pairs"][0]["mine"][0].startswith("A p")
    other = we.build_pairing(root, prompts, "A", "C")
    assert [p["pid"] for p in other["pairs"]] != pids  # the seed comes from the pairing
    assert we.build_pairing(root, prompts, "A", "B", n=10)["pairs"] == a["pairs"][:10]


def test_s2e1_pairings_are_exp49s_pairs_exactly_so_the_cache_hits(root, prompts):
    for o in ("A", "S2-with-one-epoch-then-DPO"):
        mine = we.build_pairing(root, prompts, o, "S2e1") if o < "S2e1" else we.build_pairing(root, prompts, "S2e1", o)
        old = wt.build_pairs(root, prompts, o)
        assert mine["reused"] and mine["mine"] == "S2e1" and mine["theirs"] == o and len(mine["pairs"]) == N
        assert [{k: p[k] for k in ("mine", "theirs")} for p in mine["pairs"]] == [{k: p[k] for k in ("mine", "theirs")} for p in old["pairs"]]
        assert [wt.pair_hash(p) for p in mine["pairs"]] == [wt.pair_hash(p) for p in old["pairs"]]
    # and answers cached by Exp 49 are found, so nothing is left to call for them
    directory = wt.judge_directory(root, system(), "opus")
    client = RankJudge()
    built49 = wt.active(root, prompts, ("A", "B"))
    wt.judge_fill(client, system(), directory, wt.todo_calls(directory, built49), out=lambda *_: None)
    built = {k: b for k, b in we.build_all(root, prompts).items() if "S2e1" in k.split("-") and ({"A", "B"} & set(k.split("-")))}
    assert len(built) == 2
    assert wt.todo_calls(directory, built) == []


def test_all_28_pairings_exist_with_8_writers_and_a_bitless_writer_drops_its_pairings(root, prompts, tmp_path):
    assert len(we.build_all(root, prompts)) == 28
    for p in prompts:
        se.bit_path(root, se.WRITERS["C"], p["id"]).unlink()
    built = we.build_all(root, prompts)
    assert len(built) == 21 and not any("C" in k.split("-") for k in built)
    with pytest.raises(SystemExit, match="no S2e1 eval bits"):
        we.build_all(tmp_path / "empty", prompts)


# --- the judge, the estimate, the record ---------------------------------------------------------------------------------

def test_without_any_cache_all_28_pairings_need_calls_and_nothing_is_spent_without_yes(root, prompts, capsys):
    with pytest.raises(SystemExit, match="nothing spent"):
        we.main(["judge"], root=root, make_client=lambda m: pytest.fail("no client without --yes"))
    out = capsys.readouterr().out
    assert "opus: 2100 calls" in out  # 7 x 60 x 2 + 21 x 30 x 2


def test_exp49s_answers_make_the_s2e1_pairings_free(root, prompts, capsys):
    directory = wt.judge_directory(root, system(), "opus")
    client = RankJudge()
    wt.judge_fill(client, system(), directory, wt.todo_calls(directory, wt.active(root, prompts, wt.OPPONENTS)), out=lambda *_: None)
    with pytest.raises(SystemExit):
        we.main(["judge"], root=root)
    out = capsys.readouterr().out
    assert "opus: 1260 calls" in out and "$9.5" in out and sum(" 0 calls" in x for x in out.splitlines() if "Exp 49 pairs" in x) == 7


def test_the_full_run_ranks_by_the_judge_and_a_rerun_costs_nothing(root, prompts, capsys):
    judge_everything(root, prompts)
    rec = we.compute(root, prompts, system(), n_boot=40)
    assert rec["status"] == "done" and rec["calls_left"] == 0 and len(rec["pairings"]) == 28
    assert rec["fit"]["ranking"] == sorted(RANK, key=RANK.get)
    assert rec["fit"]["with_length"]["S2e1"]["elo"] == 0.0
    assert rec["fit"]["deviance"] < rec["fit"]["null_deviance"]
    we.main(["judge"], root=root)  # nothing to call, so no exit and no client
    assert "nothing to call" in capsys.readouterr().out


def test_the_record_holds_numbers_only_and_goes_through_run_or_load(root, prompts, monkeypatch, capsys):
    judge_everything(root, prompts)
    monkeypatch.setattr(we, "run", lambda **k: we.compute(root, prompts, system(), tuple(k["labels"]), k["n"], n_boot=20))
    we.main(["score", "--record"], root=root)
    saved = json.loads((cache.METRICS / "writer_elo.json").read_text())
    blob = json.dumps(saved["results"])
    assert not re.search(r"ZEBRA|\b[A-Z0-9]+ p\d+\b|one two three|'lines'|\"mine\": \[", blob)
    assert saved["results"]["gates_anything"] is False and any("user-taste gate" in c for c in saved["results"]["caveats"])
    assert saved["params"]["n"] == 30 and len(saved["params"]["pairs"]) == 28
    assert we.stored()["status"] == "done" and "Elo with length term" in capsys.readouterr().out


def test_params_change_when_an_answer_changes(root, prompts):
    judge_everything(root, prompts)
    before = we.params(root, prompts, system())
    built = we.build_all(root, prompts)
    pair = next(b for b in built.values() if not b["reused"])["pairs"][0]
    path = wt.call_path(wt.judge_directory(root, system(), "opus"), pair, "ab")
    dp._write(path, {"funnier": "B" if dp._read(path)["funnier"] == "A" else "A"})
    assert we.params(root, prompts, system())["answers"] != before["answers"]
