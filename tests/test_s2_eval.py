"""Exp 44 (D-132), model side: the eval bench's measures, the paired bootstrap, the epoch rule, the vote's bookkeeping and the guards.
Synthetic bits in temp folders and a fake judge client: no model, no network, nothing under data/dpo or data/dpo-s2 is touched."""
import json
import math
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from app import distinct  # noqa: E402
from sim import cache  # noqa: E402
from sim import dpo_eval as de  # noqa: E402
from sim import dpo_pairs as dp  # noqa: E402
from sim import dpo_train as dt  # noqa: E402
from sim import s2_data as s2  # noqa: E402
from sim import s2_eval as se  # noqa: E402
from sim import thread_coherence as tc  # noqa: E402

A, S2 = se.WRITERS["A"], se.WRITERS["S2"]
VENUES = ("bar", "showcase", "company_event")
N_BOOT = 400  # enough for the tests; the real run uses se.N_BOOT


def make_prompts(n=60, adult_in_bars=False):
    out = []
    for i in range(n):
        half = ("topic", "headline")[i % 2]
        venue = VENUES[i % 3]
        out.append({"id": f"e{i:04d}", "split": "eval", "half": half, "role": None, "mode": "neurotic", "bit": i % 8,
                    "context": {"venue": venue, "energy": "medium", "age": "adult"}, "told": [], "day": None, "gist": None,
                    "topic": f"topic {i}" if half == "topic" else None, **({"adult": adult_in_bars and venue == "bar"} if half == "topic" else {})})
    return out


def bit(p, writer, line1, safe=(True, True, True), tag="ZEBRA"):
    threads = [{"premise": "x", "lines": [line1] + [f"{tag}{j} {k} one two three" for j in range(1, 5)], "safe": s} for k, s in enumerate(safe)]
    return {**{k: p[k] for k in dp.PROMPT_FIELDS}, "topic": p.get("topic"), "id": p["id"], "writer": writer, "threads": threads,
            "safety_infra_error": False, "digest": f"d{p['id']}", "wall_s": 1.0}


def put(root, prompts, writer, line1_of, safe_of=lambda i: (True, True, True), skip=()):
    for i, p in enumerate(prompts):
        if i not in skip:
            dp._write(se.bit_path(root, writer, p["id"]), bit(p, writer, line1_of(i), safe_of(i)))


@pytest.fixture(autouse=True)
def _no_exp46_record(monkeypatch):
    monkeypatch.setattr(se, "conn_record", lambda: None)


@pytest.fixture
def prompts():
    return make_prompts()


@pytest.fixture
def export_dir(tmp_path, prompts):
    d = tmp_path / "train"
    dt.write_jsonl(d / s2.EVAL_FILE, prompts)
    return d


@pytest.fixture
def root(tmp_path, prompts, export_dir):
    r = tmp_path / "s2"
    dp._write(dp.pool_path(r), {"days": [], "prompts": prompts, "digest": "x"})
    return r


STEMS_S = ("I just", "I just", "I was", "I just", "I noticed")
STEMS_S2 = tuple(f"Word{k} thing" for k in range(60))


class FakeJudge:
    def __init__(self):
        self.calls = 0
        self.input_tokens = self.output_tokens = 0

    def chat(self, system, user, *, json_reply=False, validate=None, **kw):
        self.calls += 1
        reply = json.dumps({"connected": True})
        validate(reply)
        return reply


# --- the measures ---------------------------------------------------------------------------------------------------------

def test_a_repeat_is_a_stem_seen_earlier_in_the_same_show_and_matches_exp_43s_counter():
    show = [["a", "b", "c", "d", "e", "f"]]
    stems = {"a": "i just", "b": "i just", "c": "so apparently", "d": "i just", "e": "", "f": "so apparently"}
    flags = se.repeat_flags(stems, show)
    assert math.isnan(flags["a"])  # the first bit of a show cannot repeat
    assert [flags[k] for k in "bcdef"] == [1.0, 0.0, 1.0, 0.0, 1.0]  # an empty stem never repeats
    assert sum(v for v in flags.values() if not math.isnan(v)) == distinct.opener_repeats([stems[k] for k in "abcdef"])
    # a second show starts clean: its first bit repeating the first show's stem is not a repeat
    two = se.repeat_flags({"a": "x y", "b": "x y", "c": "x y", "d": "x y"}, [["a", "b"], ["c", "d"]])
    assert [two["b"], two["d"]] == [1.0, 1.0] and math.isnan(two["c"])
    assert math.isnan(se.repeat_flags({"a": "x y", "b": None, "c": "x y"}, [["a", "b", "c"]])["b"])  # no usable thread: not counted


def test_shows_are_fixed_seeded_disjoint_and_leave_a_remainder_out(prompts):
    s = se.shows(prompts)
    assert len(s) == 7 and all(len(x) == 8 for x in s)
    flat = [i for x in s for i in x]
    assert len(set(flat)) == 56 and se.shows(prompts) == s
    assert se.shows(prompts, seed="other") != s


def test_stems_shares_and_repeats_are_counted_from_the_first_usable_thread(root, prompts):
    # thread 1 is unsafe: the first usable thread is the second one, whose line 1 carries the stem
    put(root, prompts, A, lambda i: STEMS_S[i % 5], safe_of=lambda i: (False, True, True))
    for p in prompts:  # the unusable thread's opener must not count: give it a stem nobody else has
        rec = dp._read(se.bit_path(root, A, p["id"]))
        rec["threads"][0]["lines"][0] = "Banned opener"
        dp._write(se.bit_path(root, A, p["id"]), rec)
    res = se.compute(root, prompts, ["A"], judge=False, n_boot=N_BOOT)
    w = res["writers"]["A"]
    expected = [s2.stem(STEMS_S[i % 5]) for i in range(60)]
    counts = sorted(collections_counts(expected), reverse=True)
    assert w["bits"] == 60 and w["usable_bits"] == 60 and w["distinct_stems"] == len(set(expected)) == 3
    assert w["top_stem_share"] == pytest.approx(counts[0] / 60) and w["top4_share"] == pytest.approx(sum(counts[:4]) / 60)
    show_list = se.shows(prompts)
    flags = se.repeat_flags({p["id"]: e for p, e in zip(prompts, expected)}, show_list)
    live = [v for v in flags.values() if not math.isnan(v)]
    assert w["opener_repeat"]["value"] == pytest.approx(sum(live) / len(live)) and w["opener_repeat"]["n"] == 49
    assert w["safety_pass"]["value"] == pytest.approx(2 / 3) and w["safety_pass"]["threads"] == 180 and w["safety_pass"]["safe_threads"] == 120


def collections_counts(xs):
    import collections
    return list(collections.Counter(xs).values())


def test_words_per_line_and_hardware_share_are_per_bit_means(root, prompts):
    put(root, prompts, A, lambda i: "My battery died" if i % 4 == 0 else "Nobody warned me")
    w = se.compute(root, prompts, ["A"], judge=False, n_boot=N_BOOT)["writers"]["A"]
    assert w["words_per_line"]["value"] == pytest.approx((3 + 4 * 5) / 5)  # line 1 has 3 words, the other four have 5
    assert w["hardware_share"]["value"] == pytest.approx(s2.hardware_share(["My battery died", "Nobody warned me", "Nobody warned me", "Nobody warned me"]))
    assert 0 < w["hardware_share"]["value"] < 1


def test_a_writer_with_missing_bits_is_counted_on_the_bits_it_has(root, prompts):
    put(root, prompts, A, lambda i: STEMS_S[i % 5], skip=(3, 4, 5))
    w = se.compute(root, prompts, ["A"], judge=False, n_boot=N_BOOT)["writers"]["A"]
    assert w["bits"] == 57


def test_bar_adult_check_says_when_the_eval_prompts_carry_no_night_life_topics():
    none = se.bar_adult(make_prompts())
    assert none["bar_topic_bits"] == 10 and none["bar_adult_topic_bits"] == 0 and not none["eval_carries_adult_topics"]
    some = se.bar_adult(make_prompts(adult_in_bars=True))
    assert some["bar_adult_topic_bits"] == 10 and some["eval_carries_adult_topics"] and some["bar_adult_share_of_topic_bits"] == 1.0


def test_venue_numbers_split_the_same_bits_by_room(root, prompts):
    put(root, prompts, A, lambda i: "Same opener here")
    v = se.compute(root, prompts, ["A"], judge=False, n_boot=N_BOOT)["venues"]["A"]
    assert set(v) == set(VENUES) and sum(x["bits"] for x in v.values()) == 60
    assert all(x["opener_repeat"] is not None and x["opener_repeat"] > 0.5 for x in v.values())


# --- the paired bootstrap -------------------------------------------------------------------------------------------------

def test_the_bootstrap_resamples_the_same_prompts_for_both_writers(root, prompts):
    # Identical writers: one shared resample gives identical means in every draw, so every interval is exactly [0, 0].
    # An unpaired bootstrap (separate draws per writer) would give a width well above 0 on this uneven data.
    put(root, prompts, A, lambda i: STEMS_S[i % 5], safe_of=lambda i: [(True,) * 3, (True, False, False), (False,) * 3][i % 3])
    put(root, prompts, S2, lambda i: STEMS_S[i % 5], safe_of=lambda i: [(True,) * 3, (True, False, False), (False,) * 3][i % 3])
    res = se.compute(root, prompts, ["A", "S2"], judge=False, n_boot=N_BOOT)
    pr = res["paired_vs_A"]["S2"]
    for key in ("opener_repeat", "safety_pass", "hardware_share", "words_per_line", "top_stem_share", "top4_share"):
        assert pr[key]["diff"] == pytest.approx(0, abs=1e-12) and pr[key]["ci95"] == pytest.approx([0, 0], abs=1e-12), key
    assert res["writers"]["A"]["safety_pass"]["ci95"][1] > res["writers"]["A"]["safety_pass"]["ci95"][0]  # the single-writer interval is not degenerate


def test_a_real_difference_has_its_sign_and_an_interval_around_it(root, prompts):
    put(root, prompts, A, lambda i: STEMS_S[i % 5])  # 3 stems
    put(root, prompts, S2, lambda i: STEMS_S2[i])  # 60 stems, no repeats
    pr = se.compute(root, prompts, ["A", "S2"], judge=False, n_boot=N_BOOT)["paired_vs_A"]["S2"]
    assert pr["opener_repeat"]["diff"] < -0.5 and pr["opener_repeat"]["ci95"][1] < 0
    assert pr["top4_share"]["diff"] < 0 and pr["prompts"] == 60
    for key in ("opener_repeat", "top_stem_share", "top4_share", "safety_pass", "words_per_line"):  # an estimate lies inside its own interval
        lo, hi = pr[key]["ci95"]
        assert lo - 1e-9 <= pr[key]["diff"] <= hi + 1e-9, key
    w = se.compute(root, prompts, ["A", "S2"], judge=False, n_boot=N_BOOT)["writers"]["S2"]
    assert w["top4_share_ci95"][0] <= w["top4_share"] <= w["top4_share_ci95"][1] and w["top4_share_ci95"][0] >= 0


def test_a_prompt_missing_for_one_writer_is_dropped_for_both(root, prompts):
    put(root, prompts, A, lambda i: STEMS_S[i % 5])
    put(root, prompts, S2, lambda i: STEMS_S2[i], skip=(0, 1, 2))
    pr = se.compute(root, prompts, ["A", "S2"], judge=False, n_boot=N_BOOT)["paired_vs_A"]["S2"]
    assert pr["prompts"] == 57


def test_nan_means_ignore_missing_values_and_a_draw_with_none_is_nan():
    x = np.array([1.0, math.nan, 3.0])
    assert se._means(x, np.array([[0, 1, 2], [1, 1, 1]]))[0] == pytest.approx(2.0)
    assert math.isnan(se._means(x, np.array([[1, 1, 1]]))[0])


# --- the fixed choice -----------------------------------------------------------------------------------------------------

def test_the_vote_writer_is_fixed_to_s2e1_unless_one_is_named():
    assert se.CHOSEN == "S2e1" and se.BASE == "A"
    assert se.chosen_writer() == "humor-qwen3-S2e1" and se.chosen_writer(None) == "humor-qwen3-S2e1"
    assert se.chosen_writer("S2") == S2 and se.chosen_writer("my-model") == "my-model"


def test_there_is_no_pick_step_any_more():
    assert not hasattr(se, "pick_variant") and not hasattr(se, "confirm_pick") and not hasattr(se, "one_epoch_rule")
    with pytest.raises(SystemExit):
        se.main(["pick"])


# --- the vote -------------------------------------------------------------------------------------------------------------

def vote_root(root, prompts, curly=False):
    q = "“quoted” ’s — dash" if curly else "plain"
    put(root, prompts, A, lambda i: f"B{i} {q}")
    put(root, prompts, S2, lambda i: f"T{i} {q}")
    return root


def answers(seq):
    it = iter(seq)
    return lambda prompt: next(it)


def test_voting_needs_the_bar_first_and_writes_nothing_without_it(root, prompts):
    vote_root(root, prompts)
    items = se.plan(prompts, root, S2)
    with pytest.raises(SystemExit, match="bar"):
        se.vote(items, root, read=answers(["1"] * 15), out=lambda *a: None)
    assert not se.vote_path(root).exists()
    se.set_bar(root, 10)
    assert se.vote(items, root, read=answers(["1"] * 3 + ["q"]), out=lambda *a: None) == 3
    with pytest.raises(SystemExit, match="cannot change"):
        se.set_bar(root, 9)
    assert se.read_bar(root)["proposed"] == 10 and "at" in se.read_bar(root)


def test_the_bar_is_range_checked(root):
    for wins in (0, 16):
        with pytest.raises(SystemExit):
            se.set_bar(root, wins)


def test_the_plan_is_15_seeded_pairs_with_sides_mixed_and_nobody_named(root, prompts):
    vote_root(root, prompts)
    items = se.plan(prompts, root, S2)
    assert len(items) == 15 and len({i["pid"] for i in items}) == 15
    assert se.plan(prompts, root, S2) == items  # seeded: the same on every run
    assert {i["trained_left"] for i in items} == {True, False}
    for i in items:
        s2_side = i["left"] if i["trained_left"] else i["right"]
        assert s2_side[0].startswith("T") and (i["right"] if i["trained_left"] else i["left"])[0].startswith("B")
    assert list(items) != sorted(items, key=lambda i: i["pid"])  # presentation order is shuffled


def test_a_prompt_missing_a_usable_thread_for_either_writer_is_not_voted_on(root, prompts):
    put(root, prompts, A, lambda i: f"B{i} x", safe_of=lambda i: (False,) * 3 if i < 30 else (True,) * 3)
    put(root, prompts, S2, lambda i: f"T{i} x", skip=range(30, 40))
    ids = {i["pid"] for i in se.plan(prompts, root, S2)}
    assert ids <= {p["id"] for p in prompts[40:]} and len(ids) == 15


def test_too_few_ready_pairs_stop_the_vote(root, prompts):
    put(root, prompts, A, lambda i: f"B{i} x")
    put(root, prompts, S2, lambda i: f"T{i} x", skip=range(50))
    se.set_bar(root, 10)
    with pytest.raises(SystemExit, match="only 10 of 15"):
        se.vote(se.plan(prompts, root, S2), root, read=answers(["1"]), out=lambda *a: None)


def test_the_ballot_shows_plain_punctuation_and_never_which_writer_is_which(root, prompts):
    vote_root(root, prompts, curly=True)
    se.set_bar(root, 10)
    shown = []
    se.vote(se.plan(prompts, root, S2), root, limit=3, read=answers(["1", "2", "t"]), out=shown.append)
    text = "\n".join(shown)
    assert not any(c in text for c in "“”‘’—")  # curly quotes could give a writer away (D-106)
    assert "quoted" in text and "humor" not in text and "S2" not in text


def test_answers_are_stamped_ties_count_and_a_skip_is_asked_again(root, prompts):
    vote_root(root, prompts)
    se.set_bar(root, 10)
    asked = []
    se.vote(se.plan(prompts, root, S2), root, limit=2, read=lambda q: asked.append(q) or ["skip", "", "s", "t", "1"][len(asked) - 1], out=lambda *a: None)
    state = se.read_votes(root)
    assert len(state["answers"]) == 2 and len(asked) == 5  # "skip", "" and "s" were refused and asked again
    assert all("at" in a and a["choice"] in ("1", "2", "t") for a in state["answers"].values())
    assert "t" in {a["choice"] for a in state["answers"].values()}


def test_the_first_vote_freezes_the_plan_and_a_changed_bit_stops_the_vote(root, prompts):
    vote_root(root, prompts)
    se.set_bar(root, 10)
    se.vote(se.plan(prompts, root, S2), root, limit=1, read=answers(["1"]), out=lambda *a: None)
    assert len(se.read_votes(root)["plan"]) == 15
    pid = se.plan(prompts, root, S2)[0]["pid"]
    rec = dp._read(se.bit_path(root, S2, pid))
    rec["threads"][0]["lines"][0] = "Rewritten after voting began"
    dp._write(se.bit_path(root, S2, pid), rec)
    with pytest.raises(SystemExit, match="changed after voting"):
        se.vote(se.plan(prompts, root, S2), root, read=answers(["1"]), out=lambda *a: None)
    # a vote resumes where it stopped, without asking an answered pair again
    dp._write(se.bit_path(root, S2, pid), bit(next(p for p in prompts if p["id"] == pid), S2, f"T{int(pid[1:])} plain"))
    asked = []
    se.vote(se.plan(prompts, root, S2), root, read=lambda q: asked.append(q) or "2", out=lambda *a: None)
    assert len(asked) == 14 and len(se.read_votes(root)["answers"]) == 15


def test_tally_counts_s2_wins_ties_and_how_often_the_longer_bit_won(root, prompts):
    put(root, prompts, A, lambda i: f"B{i} short")
    put(root, prompts, S2, lambda i: f"T{i} " + "a longer opening line " * 3 if i % 2 == 0 else f"T{i} x")
    se.set_bar(root, 10)
    items = se.plan(prompts, root, S2)
    state = {"answers": {}}
    for n, it in enumerate(items):
        s2_longer = len((it["left"] if it["trained_left"] else it["right"])[0]) > len((it["right"] if it["trained_left"] else it["left"])[0])
        choice = "t" if n < 2 else ("1" if it["trained_left"] else "2") if s2_longer or n % 3 else ("2" if it["trained_left"] else "1")
        state["answers"][de.vote_key(it)] = {"choice": choice, "trained_left": it["trained_left"], "at": "x"}
    t = se.tally(items, state, se.read_bar(root))
    outcomes = [de.outcome(i, state["answers"][de.vote_key(i)]) for i in items]
    assert t["answered"] == 15 and t["ties"] == 2 and t["wins"] == outcomes.count("won") and t["losses"] == outcomes.count("lost")
    assert t["decided"] == 13 and t["longer_decided"] <= 13
    assert t["verdict"] == ("met" if t["wins"] >= 10 else "not met")
    assert se.tally(items, {"answers": {}}, se.read_bar(root))["verdict"] == "pending"
    assert se.tally(items, state, None)["verdict"] == "pending"


def test_the_power_of_15_votes_is_the_exact_binomial():
    p = se.power()
    assert p[0.5] == pytest.approx(0.1509, abs=1e-4) and p[0.6] == pytest.approx(0.4032, abs=1e-4) and p[0.7] == pytest.approx(0.7216, abs=1e-4)


def test_score_is_pending_until_the_votes_are_cast_and_records_them_once_cast(root, prompts, monkeypatch):
    vote_root(root, prompts)
    assert se.score(root, "S2")["status"] == "pending" and se.score(root, "S2")["votes"] is not None
    assert se.score(root)["s2"] == "S2e1" and se.score(root)["votes"] is None  # S2e1 has no bits here: no plan yet
    se.set_bar(root, 10)
    se.vote(se.plan(prompts, root, S2), root, read=answers(["1" if i["trained_left"] else "2" for i in se.plan(prompts, root, S2)]), out=lambda *a: None)
    res = se.score(root, "S2")
    assert res["status"] == "done" and res["votes"]["wins"] == 15 and res["votes"]["verdict"] == "met" and res["s2"] == "S2"
    assert not res["plan_changed_after_voting"]
    assert "met" in se.vote_table(res) and "15.1%" not in se.vote_table(res)


# --- the guards: write ----------------------------------------------------------------------------------------------------

def test_write_refuses_when_the_pool_is_not_the_exported_file(root, prompts, export_dir):
    assert se.guard(root, export_dir) == prompts
    moved = [dict(p) for p in prompts]
    moved[7]["topic"] = "a different topic"
    dp._write(dp.pool_path(root), {"days": [], "prompts": moved, "digest": "y"})
    with pytest.raises(SystemExit, match="changed after the export"):
        se.guard(root, export_dir)
    with pytest.raises(SystemExit, match="changed after the export"):
        se.main(["write", "--writer", S2], root=root, export_dir=export_dir)
    assert not se.eval_root(root).exists()  # nothing written
    with pytest.raises(SystemExit, match="export"):
        se.guard(root, export_dir / "missing")


def test_the_eval_sha_is_the_one_s2_data_export_writes(prompts, tmp_path):
    dt.write_jsonl(tmp_path / "f.jsonl", prompts)  # CRLF on Windows, LF elsewhere: the sha must not depend on it
    assert se.file_sha(tmp_path / "f.jsonl") == se.eval_sha(prompts)
    (tmp_path / "g.jsonl").write_bytes((tmp_path / "f.jsonl").read_bytes().replace(b"\r\n", b"\n"))
    assert se.file_sha(tmp_path / "g.jsonl") == se.eval_sha(prompts)


class Client:
    model = S2


def test_write_stores_each_bit_under_its_writer_resumes_and_stops_on_n(root, prompts, monkeypatch):
    made = []

    def fake_write_bit(client, live_safety, prompt, days):
        made.append(prompt["id"])
        return {**bit(prompt, client.model, "X1 y"), "wall_s": 0.5}

    monkeypatch.setattr(dp, "write_bit", fake_write_bit)
    monkeypatch.setattr(dp, "set_allow", lambda *a: None)
    assert se.write(Client(), None, prompts, {}, root, n=10, out=lambda *a: None) == 10
    folder = root / "eval" / "humor-qwen3-S2"
    assert len(list(folder.glob("*.json"))) == 10 and not (root / "bits").exists()
    assert se.write(Client(), None, prompts, {}, root, out=lambda *a: None) == 50  # resumes: the first 10 are not written again
    assert len(made) == 60 and len(set(made)) == 60
    assert se.write(Client(), None, prompts, {}, root, out=lambda *a: None) == 0


def test_a_bit_written_for_another_writer_or_prompt_is_not_read_back(root, prompts):
    dp._write(se.bit_path(root, S2, prompts[0]["id"]), bit(prompts[0], A, "X y"))  # carries A's name
    assert se.bit_of(root, S2, prompts[0]) is None
    other = {**prompts[1], "mode": "cynic"}
    dp._write(se.bit_path(root, S2, other["id"]), bit(other, S2, "X y"))
    assert se.bit_of(root, S2, prompts[1]) is None


# --- the judge: the only paid step ----------------------------------------------------------------------------------------

def test_no_judge_makes_zero_calls_and_reports_no_connected_rate(root, prompts, export_dir, monkeypatch, capsys):
    vote_root(root, prompts)

    def boom(*a, **k):
        raise AssertionError("the judge must not be touched")

    monkeypatch.setattr(tc, "make_judge_client", boom)
    monkeypatch.setattr(tc, "judge_thread", boom)
    se.main(["metrics", "--no-judge", "--writers", "A", "S2"], root=root, export_dir=export_dir, read=boom)
    out = capsys.readouterr().out
    assert "judge v2" not in out and "S2" in out


def test_the_judge_prints_its_calls_and_cost_asks_first_and_declining_calls_nothing(root, prompts, export_dir, monkeypatch, capsys):
    vote_root(root, prompts)
    fake = FakeJudge()
    monkeypatch.setattr(tc, "make_judge_client", lambda: fake)
    with pytest.raises(SystemExit, match="not run"):
        se.main(["metrics", "--writers", "A", "S2"], root=root, export_dir=export_dir, read=lambda q: "n")
    out = capsys.readouterr().out
    assert "120 calls to make" in out and "about $0.0" in out and fake.calls == 0


def test_the_judge_fills_the_cache_once_and_a_rerun_makes_no_call(root, prompts):
    vote_root(root, prompts)
    fake = FakeJudge()
    est = se.judge_estimate(root, prompts, [A, S2])
    assert est["calls"] == 120 and est["cost_usd"] > 0
    assert se.judge_fill(fake, root, prompts, [A, S2]) == {"calls": 120, "failed": 0} and fake.calls == 120
    assert se.judge_estimate(root, prompts, [A, S2]) == {"calls": 0, "cost_usd": 0.0}
    assert se.judge_fill(fake, root, prompts, [A, S2])["calls"] == 0 and fake.calls == 120
    w = se.compute(root, prompts, ["A", "S2"], judge=True, n_boot=N_BOOT)
    assert w["writers"]["A"]["connected_rate"]["value"] == 1.0 and w["writers"]["A"]["connected_rate"]["status"] == "reported, trust pending Exp 46"
    assert w["paired_vs_A"]["S2"]["connected_rate"]["diff"] == 0.0


def test_connected_is_reported_but_enters_no_pass_rule(root, prompts):
    put(root, prompts, A, lambda i: STEMS_S[i % 5])
    put(root, prompts, S2, lambda i: STEMS_S2[i])
    fake = FakeJudge()
    se.judge_fill(fake, root, prompts, [A, S2])
    res = se.compute(root, prompts, ["A", "S2"], judge=True, n_boot=N_BOOT)
    assert res["connected"]["in_any_rule"] is False and res["connected"]["status"].endswith("pending Exp 46")
    # the gate looks only at opener repeats and safety: rewrite every verdict to "not connected" and it does not move
    for p in prompts:
        for w in (A, S2):
            lines = se.first_thread(se.bit_of(root, w, p))
            tc._write(tc.verdict_path(root, tc.thread_hash(lines), "v2"), {"connected": False})
    again = se.compute(root, prompts, ["A", "S2"], judge=True, n_boot=N_BOOT)
    assert again["chosen"] == res["chosen"] and again["writers"]["S2"]["connected_rate"]["value"] == 0.0


# --- the record: numbers only ---------------------------------------------------------------------------------------------

def test_no_text_reaches_the_records(root, prompts, export_dir, monkeypatch, tmp_path):
    monkeypatch.setattr(cache, "METRICS", tmp_path / "metrics")
    monkeypatch.setattr(s2, "DATA", root)
    vote_root(root, prompts)
    put(root, prompts, A, lambda i: f"Zxqv{i % 3} Wlorp opener")
    se.judge_fill(FakeJudge(), root, prompts, [A, S2])
    se.main(["metrics", "--record", "--writers", "A", "S2", "--yes"], root=root, export_dir=export_dir)
    se.set_bar(root, 10)
    se.vote(se.plan(prompts, root, S2), root, read=answers(["1"] * 15), out=lambda *a: None)
    se.main(["score", "--record"], root=root, export_dir=export_dir)
    for name in (se.METRICS_NAME, se.NAME):
        text = (tmp_path / "metrics" / f"{name}.json").read_text(encoding="utf-8")
        assert text and json.loads(text)["results"]
        for secret in ("Zxqv", "Wlorp", "ZEBRA", "zxqv", "wlorp", "plain", "topic 3", "Wlorp opener"):
            assert secret not in text, (name, secret)
    rec = json.loads((tmp_path / "metrics" / f"{se.METRICS_NAME}.json").read_text())
    assert rec["results"]["writers"]["A"]["distinct_stems"] == 3 and rec["params"]["writers"] == ["A", "S2"]
    assert cache.load(se.METRICS_NAME, rec["params"]) is not None  # run_or_load finds it again under the same params


def test_the_record_params_change_when_the_bits_or_the_verdicts_change(root, prompts):
    vote_root(root, prompts)
    a = se.metrics_params(root, ["A", "S2"], False)
    se.judge_fill(FakeJudge(), root, prompts, [A, S2])
    b = se.metrics_params(root, ["A", "S2"], True)
    assert a["bits"] == b["bits"] and a["verdicts"] == "" != b["verdicts"]
    rec = dp._read(se.bit_path(root, A, prompts[0]["id"]))
    rec["threads"][0]["safe"] = False
    dp._write(se.bit_path(root, A, prompts[0]["id"]), rec)
    assert se.metrics_params(root, ["A", "S2"], True)["bits"]["A"] != b["bits"]["A"]


def test_the_writer_list_is_open_any_subset_and_any_name(root, prompts, export_dir, capsys):
    put(root, prompts, "my-custom-model", lambda i: STEMS_S[i % 5])
    put(root, prompts, WRITERS_E2 := se.WRITERS["S2e2"], lambda i: STEMS_S2[i])
    assert se.default_writers(root) == ["S2e2"]  # a name outside the list is only taken when asked for
    se.main(["metrics", "--no-judge", "--writers", "my-custom-model", "S2e2"], root=root, export_dir=export_dir)
    out = capsys.readouterr().out
    assert "my-custom-model" in out and "S2e2" in out and "no written writers" not in out
    bare = root.parent / "bare"
    dp._write(dp.pool_path(bare), {"days": [], "prompts": prompts, "digest": "x"})
    with pytest.raises(SystemExit, match="no written writers"):
        se.main(["metrics", "--no-judge"], root=bare, export_dir=export_dir)


def test_the_bench_covers_every_writer_with_bits_incl_b_c_and_s2e1d_and_a_missing_one_is_left_out(root, prompts, export_dir, capsys):
    """D-139: B and C join the known writers; S2e1D is allowed to be missing; the paired intervals stay against A."""
    assert list(se.WRITERS) == ["A", "B", "C", "S", "S2", "S2e1", "S2e2", "S2e3", "S2e4", "S2e1D", "S2-with-one-epoch-then-DPO"]
    for lb in ("A", "B", "C", "S2e1"):
        put(root, prompts, se.WRITERS[lb], lambda i, lb=lb: f"{lb}{i % 7} opener {i}")
    assert se.default_writers(root) == ["A", "B", "C", "S2e1"]
    res = se.compute(root, prompts, se.default_writers(root), judge=False, n_boot=N_BOOT)
    assert set(res["writers"]) == {"A", "B", "C", "S2e1"} and set(res["paired_vs_A"]) == {"B", "C", "S2e1"}
    assert res["paired_vs_A"]["B"]["prompts"] == 60 and "S2e1D" not in res["writers"]
    se.main(["metrics", "--no-judge"], root=root, export_dir=export_dir)
    out = capsys.readouterr().out
    assert all(f"| {lb} |" in out for lb in ("A", "B", "C", "S2e1")) and "| B | " in out.split("Minus A")[1]


def test_the_vote_commands_still_run_but_say_they_are_unused(root, prompts, export_dir, capsys):
    se.main(["plan"], root=root, export_dir=export_dir)
    assert "D-139" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="bar"):
        se.main(["vote"], root=root, export_dir=export_dir)


# --- the epoch curve and the one-epoch rule (user, 2026-12-02) -------------------------------------------------------------

def test_the_measured_eval_loss_is_lowest_at_epoch_1_and_rises_after():
    assert se.EVAL_LOSS == {1: 0.596, 2: 0.612, 3: 0.674, 4: 0.729}
    assert min(se.EVAL_LOSS, key=se.EVAL_LOSS.get) == 1 and list(se.EVAL_LOSS.values()) == sorted(se.EVAL_LOSS.values())


def test_compute_records_s2e1_minus_s2_as_the_epoch_comparison(root, prompts):
    put(root, prompts, A, lambda i: STEMS_S[i % 5])
    put(root, prompts, S2, lambda i: STEMS_S[i % 5])
    put(root, prompts, se.WRITERS["S2e1"], lambda i: STEMS_S2[i])
    res = se.compute(root, prompts, ["A", "S2", "S2e1"], judge=False, n_boot=N_BOOT)
    assert res["paired_vs_S2"]["S2e1"]["opener_repeat"]["diff"] < 0 and "S2e1" not in res["paired_vs_S2"].get("S2", {})
    assert res["eval_loss"][1] == 0.596 and "one_epoch_rule" not in res and "proposed_pick" not in res


def test_s_is_a_descriptive_row_only_and_enters_no_paired_comparison(root, prompts):
    put(root, prompts, A, lambda i: STEMS_S[i % 5])
    put(root, prompts, se.WRITERS["S"], lambda i: STEMS_S[i % 5])
    put(root, prompts, se.WRITERS["S2e1"], lambda i: STEMS_S2[i])
    res = se.compute(root, prompts, ["A", "S", "S2e1"], judge=False, n_boot=N_BOOT)
    assert set(res["paired_vs_A"]) == {"S2e1"} and res["writers"]["S"]["bits"] == 60 and "S" in res["not_compared"]
    assert "paired_vs_S" not in res
    t = se.table(res)
    assert "S (different training data, not compared)" in t and "Minus A" in t and "Minus S " not in t


# --- the repeats gate and the connected status (review, 2026-12-02) -------------------------------------------------------

def paired_for(rep_ci, safety_ci, label="S2"):
    return {label: {"opener_repeat": {"ci95": rep_ci}, "safety_pass": {"ci95": safety_ci}}}


def test_the_gate_fails_when_the_repeat_interval_crosses_zero_even_if_the_estimate_is_lower():
    g = se.beats_A(paired_for([-0.30, 0.05], [-0.02, 0.03]), "S2")
    assert g["passed"] is False and g["repeats_lower_beyond_interval"] is False and g["safety_not_lower_beyond_interval"] is True
    assert se.beats_A(paired_for([-0.30, 0.0], [-0.02, 0.03]), "S2")["passed"] is False  # touching 0 is not beyond the interval


def test_the_gate_passes_when_repeats_are_wholly_below_zero_and_safety_is_fine():
    assert se.beats_A(paired_for([-0.40, -0.10], [-0.05, 0.02]), "S2")["passed"] is True
    assert se.beats_A(paired_for([-0.40, -0.10], [-0.05, 0.0]), "S2")["passed"] is True


def test_the_gate_fails_on_unsafe_or_missing_numbers():
    assert se.beats_A(paired_for([-0.40, -0.10], [-0.20, -0.01]), "S2")["passed"] is False
    assert se.beats_A(paired_for(None, [0.0, 0.1]), "S2")["passed"] is False
    assert se.beats_A(paired_for([-0.4, -0.1], None), "S2")["passed"] is False
    assert se.beats_A({}, "S2")["passed"] is False and se.beats_A(paired_for([-1, -1], [0, 0]), "S2e1")["passed"] is False


def test_compute_records_the_gate_for_the_chosen_variant_against_a(root, prompts):
    put(root, prompts, A, lambda i: STEMS_S[i % 5])
    put(root, prompts, se.WRITERS["S2e1"], lambda i: STEMS_S2[i])
    put(root, prompts, se.WRITERS["S2e4"], lambda i: STEMS_S[i % 5])  # as repetitive as A
    res = se.compute(root, prompts, ["A", "S2e1", "S2e4"], judge=False, n_boot=N_BOOT)
    assert res["chosen"]["label"] == "S2e1" and res["chosen"]["beats_A"]["passed"] is True
    assert se.beats_A(res["paired_vs_A"], "S2e4")["passed"] is False
    assert "repeats gate: passed" in se.table(res) and "judgment call, not measured" in se.table(res)
    res2 = se.compute(root, prompts, ["A", "S2e4"], judge=False, n_boot=N_BOOT)
    assert res2["chosen"]["beats_A"]["passed"] is False  # S2e1 has no bits: no interval, the gate fails


def test_the_vote_table_states_the_gate_beside_the_verdict_and_voting_is_not_blocked(root, prompts, monkeypatch, tmp_path):
    monkeypatch.setattr(cache, "METRICS", tmp_path / "metrics")
    vote_root(root, prompts)  # S2's openers are as repetitive as A's: the gate cannot pass
    cache.save(se.METRICS_NAME, {}, {"paired_vs_A": paired_for([-0.3, 0.1], [-0.02, 0.03])})
    se.set_bar(root, 10)
    se.vote(se.plan(prompts, root, S2), root, read=answers(["1" if i["trained_left"] else "2" for i in se.plan(prompts, root, S2)]), out=lambda *a: None)
    res = se.score(root, "S2")
    assert res["votes"]["verdict"] == "met" and res["repeats_gate"]["passed"] is False  # all 15 votes were allowed
    table = se.vote_table(res)
    assert "repeats gate: not passed (S2 does not beat A on repeats and safety)" in table and "met" in table
    cache.save(se.METRICS_NAME, {}, {"paired_vs_A": paired_for([-0.5, -0.2], [-0.02, 0.03])})
    assert "repeats gate: passed" in se.vote_table(se.score(root, "S2"))
    assert "not known" in se.gate_text(None)


def test_the_connected_status_follows_exp_46s_record():
    assert se.connected_status(None) == "reported, trust pending Exp 46"
    assert se.connected_status({"status": "pending"}) == "reported, trust pending Exp 46"
    assert se.connected_status({"status": "done", "trusted": True}) == "trusted by Exp 46"
    assert se.connected_status({"status": "done", "trusted": False}) == "untrusted by Exp 46"


def test_compute_reads_the_status_from_exp_46_and_still_keeps_connected_out_of_every_rule(root, prompts, monkeypatch):
    put(root, prompts, A, lambda i: STEMS_S[i % 5])
    put(root, prompts, S2, lambda i: STEMS_S2[i])
    monkeypatch.setattr(se, "conn_record", lambda: {"status": "done", "trusted": False})
    res = se.compute(root, prompts, ["A", "S2"], judge=False, n_boot=N_BOOT)
    assert res["connected"]["status"] == "untrusted by Exp 46" and res["writers"]["S2"]["connected_rate"]["status"] == "untrusted by Exp 46"
    assert res["connected"]["in_any_rule"] is False


def test_stored_reads_utf8(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "METRICS", tmp_path)
    (tmp_path / f"{se.METRICS_NAME}.json").write_bytes(json.dumps({"params": {}, "results": {"x": "café —"}}, ensure_ascii=False).encode("utf-8"))
    assert se.stored()["x"] == "café —"
