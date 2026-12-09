"""Exp 51 (D-142): the blind B-against-S2-with-one-epoch-then-DPO vote (the form itself lives outside the repo). Fake eval bits, no network."""
import csv
import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from sim import s2_eval as se  # noqa: E402
from sim import writer_vote as wv  # noqa: E402


def fake_root(tmp_path, monkeypatch, n=40, missing=(), hardware=()):
    prompts = [{"id": f"p{i:02d}", "half": "topic" if i % 2 else "headline"} for i in range(n)]
    def bit_of(root, writer, p):
        if (writer, p["id"]) in missing:
            return None
        extra = " my battery died" if (writer, p["id"]) in hardware else ""
        return {"threads": [{"safe": True, "lines": [f"{writer} {p['id']} line {k}{extra}" for k in range(5)]}]}
    monkeypatch.setattr(se, "bit_of", bit_of)
    monkeypatch.setattr(se, "eval_sha", lambda prompts: "sha")
    return prompts


def test_plan_is_seeded_skips_prompts_missing_a_writer_and_keeps_each_side_with_its_writer(tmp_path, monkeypatch):
    prompts = fake_root(tmp_path, monkeypatch, missing={("humor-qwen3-B", "p03")}, hardware={("humor-qwen3-S2-with-one-epoch-then-DPO", "p05")})
    a, b = wv.plan(tmp_path, prompts), wv.plan(tmp_path, prompts)
    assert a == b and len(a) == wv.N_PAIRS and not {"p03", "p05"} & {p["id"] for p in a}
    assert sum(p["half"] == "topic" for p in a) == 9 and sum(p["half"] == "headline" for p in a) == 3
    assert wv.eligible(tmp_path, prompts)[1] == {"clean_both": 39, "off_topic": {"B": 0, "S2-with-one-epoch-then-DPO": 1}}
    assert not wv.on_topic(["I run at 98% uptime"]) and wv.on_topic(["I tried a high five"])
    for p in a:
        assert {p["side1"], p["side2"]} == {"B", "S2-with-one-epoch-then-DPO"}
        assert p["bit1"][0].startswith(wv.WRITERS[p["side1"]]) and p["bit2"][0].startswith(wv.WRITERS[p["side2"]])


def test_make_freezes_the_plan_and_writes_no_form(tmp_path, monkeypatch):
    prompts = fake_root(tmp_path, monkeypatch)
    k = wv.make(tmp_path, prompts, out=lambda *_: None, forms=tmp_path / "forms")
    key = json.loads(k.read_text(encoding="utf-8"))
    assert key["bar"] == 0.60 and key["min_votes"] == 60 and len(key["pairs"]) == 12 and "bit1" not in key["pairs"][0]
    assert [x.name for x in (tmp_path / "forms").iterdir()] == [wv.KEY_NAME]
    with pytest.raises(SystemExit):
        wv.make(tmp_path, prompts, out=lambda *_: None, forms=tmp_path / "forms")


def write_csv(path, rows, n=12):
    cols = ["Timestamp"] + [wv.COLUMN.format(n=k) for k in range(1, n + 1)]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in rows:
            w.writerow({"Timestamp": "x", **{wv.COLUMN.format(n=k): v for k, v in r.items()}})


def key_with(sides):
    return {"bar": 0.6, "min_votes": 60, "pairs": [{"pair": k, "id": f"p{k}", "side1": s, "side2": "B" if s == "S2-with-one-epoch-then-DPO" else "S2-with-one-epoch-then-DPO"}
                                                    for k, s in enumerate(sides, 1)]}


def test_score_maps_bit_sides_to_writers_and_drops_ties_from_the_share(tmp_path):
    key = key_with(["S2-with-one-epoch-then-DPO", "B", "S2-with-one-epoch-then-DPO"])
    write_csv(tmp_path / "r.csv", [{1: "Bit 1", 2: "Bit 1", 3: "Both equal"}, {1: "Bit 2", 2: "Bit 2", 3: "Bit 1"}], n=3)
    r = wv.score(tmp_path / "r.csv", key)
    assert (r["S2-with-one-epoch-then-DPO_wins"], r["B_wins"], r["equal"], r["decided"]) == (3, 2, 1, 5)
    assert r["per_rater"] == [{"S2-with-one-epoch-then-DPO": 1, "B": 1, "equal": 1}, {"S2-with-one-epoch-then-DPO": 2, "B": 1, "equal": 0}]
    assert r["verdict"] == "too few votes: B stays"


@pytest.mark.parametrize("wins,want", [(36, "bar met: S2-with-one-epoch-then-DPO becomes the default"), (35, "bar not met: B stays")])
def test_the_bar_is_60_percent_of_decided_votes(tmp_path, wins, want):
    key = key_with(["S2-with-one-epoch-then-DPO"] * 12)
    rows, left = [], wins
    for _ in range(5):  # 60 decided votes
        rows.append({k: ("Bit 1" if (left := left - 1) >= 0 else "Bit 2") for k in range(1, 13)})
    write_csv(tmp_path / "r.csv", rows)
    r = wv.score(tmp_path / "r.csv", key)
    assert r["decided"] == 60 and r["S2-with-one-epoch-then-DPO_wins"] == wins and r["verdict"] == want


def test_power_matches_the_binomial():
    assert wv.p_meets_bar(0.5, 85) < 0.05 and wv.p_meets_bar(0.65, 85) > 0.8 and abs(wv.p_meets_bar(0.6, 1) - 0.6) < 1e-9


def test_score_merges_both_versions_sheets_and_reads_flipped_labels(tmp_path):
    key = {"bar": 0.6, "min_votes": 1, "pairs": [{"pair": n, "side1": "S2-with-one-epoch-then-DPO", "side2": "B"} for n in range(1, 13)]}
    write_csv(tmp_path / "a.csv", [{1: "Bit 1"}])
    write_csv(tmp_path / "b.csv", [{1: "Bit A"}, {2: "Bit B"}, {3: "Bit 1"}])  # B shows side2 first: "Bit A" is side2
    r = wv.score([tmp_path / "a.csv", tmp_path / "b.csv"], key)
    assert r["raters"] == 4 and (r["S2-with-one-epoch-then-DPO_wins"], r["B_wins"]) == (3, 1)
    assert not wv.on_topic(["a 50 percent chance"]) and wv.on_topic(["percentage of nothing"])


def test_repeat_names_keep_the_earliest_entry_across_both_sheets_and_blank_names_never_merge(tmp_path):
    cols = ["Timestamp", "Your name (optional)"] + [wv.COLUMN.format(n=k) for k in range(1, 13)]
    def sheet(path, rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, cols)
            w.writeheader()
            for ts, name, ans in rows:
                w.writerow({"Timestamp": ts, "Your name (optional)": name, wv.COLUMN.format(n=1): ans})
    sheet(tmp_path / "a.csv", [("12/5/2026 15:00:00", "  Sam  Lee", "Bit 2"), ("12/5/2026 15:01:00", "", "Bit 1")])
    sheet(tmp_path / "b.csv", [("12/5/2026 14:00:00", "sam lee", "Bit A"), ("12/5/2026 15:02:00", "", "Bit 1")])
    key = {"bar": 0.6, "min_votes": 1, "pairs": [{"pair": n, "side1": "S2-with-one-epoch-then-DPO", "side2": "B"} for n in range(1, 13)]}
    r = wv.score([tmp_path / "a.csv", tmp_path / "b.csv"], key)
    # Sam's earlier entry is version B's "Bit A" (side2, B); the later "Bit 2" in A is dropped; both blank names count
    assert r["raters"] == 3 and r["repeats_dropped"] == 1 and (r["S2-with-one-epoch-then-DPO_wins"], r["B_wins"]) == (2, 1)
    assert "sam" not in json.dumps(r).lower() and "repeat entries dropped" in wv.table(r)

    s = wv.score([tmp_path / "a.csv", tmp_path / "b.csv"], key, skip={"SAM LEE"})
    assert s["raters"] == 2 and s["skipped_by_name"] == 2 and s["repeats_dropped"] == 0
    f = tmp_path / "skip.txt"
    f.write_text("# the user's own entry" + chr(10) + "  Sam   Lee  # not blind" + chr(10) * 2, encoding="utf-8")
    assert wv.skip_names(f) == {"sam lee"} and wv.skip_names(tmp_path / "missing.txt") == set()


def test_one_off_topic_line_in_either_bit_drops_the_prompt_and_counts_against_that_writer(tmp_path, monkeypatch):
    # the filter reads every line, not the opener: a closer about a battery or a middle line with a percentage is enough
    tails = {("humor-qwen3-B", "p02"): {4: "then my battery died"},
             ("humor-qwen3-S2-with-one-epoch-then-DPO", "p07"): {2: "a 40% chance"},
             ("humor-qwen3-B", "p09"): {1: "my data plan"}, ("humor-qwen3-S2-with-one-epoch-then-DPO", "p09"): {3: "100 percent sure"}}
    prompts = [{"id": f"p{i:02d}", "half": "topic" if i % 2 else "headline"} for i in range(40)]
    def bit_of(root, writer, p):
        swap = tails.get((writer, p["id"]), {})
        return {"threads": [{"safe": True, "lines": [swap.get(k, f"{writer} {p['id']} line {k}") for k in range(5)]}]}
    monkeypatch.setattr(se, "bit_of", bit_of)
    usable, rates = wv.eligible(tmp_path, prompts)
    assert {"p02", "p07", "p09"}.isdisjoint(p["id"] for p, _ in usable) and len(usable) == 37
    assert rates == {"clean_both": 40, "off_topic": {"B": 2, "S2-with-one-epoch-then-DPO": 2}}
    assert not {"p02", "p07", "p09"} & {p["id"] for p in wv.plan(tmp_path, prompts)}


def test_score_command_leaves_out_names_in_the_local_skip_file_also_when_recording(tmp_path, monkeypatch, capsys):
    # the user is not blind to these writers (D-142): the CLI must read the skip file, not only score() when handed a set
    from sim import cache
    forms = tmp_path / "forms"
    forms.mkdir()
    monkeypatch.setattr(wv, "FORMS", forms)
    monkeypatch.setattr(cache, "METRICS", tmp_path / "metrics")
    key = {"bar": 0.6, "min_votes": 1, "pairs": [{"pair": n, "side1": "S2-with-one-epoch-then-DPO", "side2": "B"} for n in range(1, 13)]}
    (forms / wv.KEY_NAME).write_text(json.dumps(key), encoding="utf-8")
    (forms / wv.SKIP_NAME).write_text("Pat Doe" + chr(10), encoding="utf-8")
    cols = ["Timestamp", "Name (optional)", wv.COLUMN.format(n=1)]
    with open(tmp_path / "a.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerow({"Timestamp": "12/5/2026 15:00:00", "Name (optional)": "pat doe", cols[2]: "Bit 2"})
        w.writerow({"Timestamp": "12/5/2026 15:01:00", "Name (optional)": "", cols[2]: "Bit 1"})
    wv.main(["score", "--csv", str(tmp_path / "a.csv")])
    assert "1 people (0 repeat entries dropped, 1 skipped by name)" in capsys.readouterr().out
    wv.main(["score", "--csv", str(tmp_path / "a.csv"), "--record"])
    rec = json.loads((tmp_path / "metrics" / "writer_vote.json").read_text(encoding="utf-8"))["results"]
    assert (rec["raters"], rec["skipped_by_name"], rec["S2-with-one-epoch-then-DPO_wins"], rec["B_wins"]) == (1, 1, 1, 0)
    assert "pat" not in json.dumps(rec).lower()
