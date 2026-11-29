"""D-130: the forced opening stem (stems-v1, gen-v7, the grammar and prompt modes, the habit check). Invented lines only;
the one live test needs a local Ollama with humor-qwen3-B and is off unless LIVE_OLLAMA=1."""
import hashlib
import json
import os
import pathlib
import re
import sys
import time
import urllib.request

import httpx
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))

from app import generate, llm, openings  # noqa: E402
from tests.test_generate import CTX, Filter, completion, show  # noqa: E402
from tests.test_repeat_fix import FROZEN, sha  # noqa: E402

# gen-v6 and gen-v7 prompts, and stems-v1: sha256 of the system prompt and of "\n".join(STEMS): pinned like the earlier prompts, so an edit starts a new comparison
GEN_V6 = "766dd501835d45231f80c0181f961c64058463c977aa98727ed90e18ada20c31"
GEN_V7 = "6bde1267166e6c2210cced92d70b404faadf10daef094eb51e5d9922dba3ad5a"
GEN_V7_GRAMMAR = "919738a1fc0e8ad648263acae1199ab14825a1f6c3dd1feb4f3bf9509b4aff91"
STEMS_V1 = "0210c275a9ae4e6207362f3dc954088922d795bd32b18f33a3e5bf0331dca3f6"
HERES = "Here's what bothers me"


def writer(reply_for=None, **options):
    """A client on a fake HTTP server whose reply is built from the stem it was asked for (`opening` in the user message).
    `seen` holds every request body."""
    seen: list[dict] = []

    def default(opening, call, body):
        grammar = "opener" in (body.get("response_format", {}).get("json_schema", {}).get("schema", {}).get("properties", {}))
        lines = [f"ok line {j} {call}." for j in range(5)]
        if opening:
            lines[0] = f"{opening} my ok toaster again."
        if grammar:
            return json.dumps({"premise": "p", "opener": lines[0], "jokes": lines[1:]})
        return json.dumps({"premise": "p", "jokes": lines})

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        opening = json.loads(body["messages"][1]["content"]).get("opening")
        return httpx.Response(200, json=completion((reply_for or default)(opening, len(seen), body)))

    options.setdefault("json_schema", True)
    return llm.Client("http://fake", "k", "m", transport=httpx.MockTransport(handler), sleep=lambda s: None, **options), seen


def stem_of(body):
    return json.loads(body["messages"][1]["content"]).get("opening")


def gen7(client=None, **kw):
    return generate.ThreadGenerator(client or writer()[0], prompt_id="gen-v7", **kw)


def test_grammar_mode_tells_the_writer_the_shape_the_grammar_forces():
    # Told "5 lines" but held to opener + 4, writer B ran on in the last line (dev-log 2026-11-29)
    assert sha(generate.SYSTEM_OPENING_GRAMMAR) == GEN_V7_GRAMMAR
    assert generate.SYSTEM_OPENING_GRAMMAR.replace(generate._GRAMMAR_SHAPE, generate._SHAPE) == generate.PROMPTS["gen-v7"]
    for mode, shape in (("grammar", '"opener": "line 1"'), ("prompt", "[opener, tag, tag, tag, closer]")):
        c, seen = writer()
        gen7(c, stem_mode=mode).generate("neurotic", 0, 0, CTX)
        system = seen[0]["messages"][0]["content"]
        assert shape in system and "the other 4 lines in jokes" in system if mode == "grammar" else shape in system


# --- the stems ---

def test_the_stems_are_ten_and_no_two_share_their_first_three_words():
    assert len(openings.STEMS) == 10 and openings.SET_ID == "stems-v1"
    firsts = [tuple(s.lower().split()[:3]) for s in openings.STEMS]
    assert len(set(firsts)) == len(firsts)
    assert openings.stems_hash() == STEMS_V1


# --- the prompt ---

def test_gen_v7_is_gen_v5_plus_one_sentence_and_the_older_prompts_are_untouched():
    assert generate.PROMPTS["gen-v7"].replace(generate._OPENING, "") == generate.PROMPTS["gen-v5"]
    assert sha(generate.PROMPTS["gen-v7"]) == GEN_V7
    for pid, digest in FROZEN.items():
        assert sha(generate.PROMPTS[pid]) == digest
    assert hashlib.sha256(generate.PROMPTS["gen-v6"].encode()).hexdigest() == GEN_V6
    assert "{" not in generate._OPENING  # the prompts go through str.format
    assert generate.PROMPT_ID == "gen-v5"  # gen-v7 only when chosen


def test_the_user_message_names_the_stem_for_gen_v7_only():
    c, seen = writer()
    g = gen7(c, stem_seed=1)
    g.generate("cynic", 0, 0, CTX)
    user = json.loads(seen[0]["messages"][1]["content"])
    assert user["opening"] in openings.STEMS and set(user) == {"venue", "energy", "premises_already_told", "opening"}
    assert "opening" in seen[0]["messages"][0]["content"]
    c5, seen5 = writer()
    g5 = generate.ThreadGenerator(c5, prompt_id="gen-v5")
    g5.generate("cynic", 0, 0, CTX)
    assert "opening" not in json.loads(seen5[0]["messages"][1]["content"]) and "opener" not in json.dumps(seen5[0].get("response_format"))
    assert g5.opening_start() == {} and g5.opening_row(0) is None and g5.generator_id == "gen-v5:m"


def test_the_k_calls_of_a_bit_share_one_stem_and_one_prompt():
    c, seen = writer()
    gen7(c, stem_seed=4).generate("cynic", 0, 0, CTX)
    assert len(seen) == generate.K
    assert len({json.dumps(b["messages"]) for b in seen}) == 1


# --- the draw ---

def test_the_draw_never_repeats_in_a_show_and_logs_one_over_the_unused():
    d = openings.StemDraw(seed=3)
    got = []
    for bit in range(len(openings.STEMS)):
        x = d.draw(bit)
        assert x["prob"] == pytest.approx(1 / (len(openings.STEMS) - bit)) and x["set"] == "stems-v1"
        d.spend(bit, x)
        got.append(x["stem"])
    assert sorted(got) == sorted(openings.STEMS)
    assert d.draw(len(got))["prob"] == pytest.approx(0.1)  # every stem spent: the draw starts over, and says so


def test_the_draw_is_seeded_the_same_bit_gets_the_same_stem_and_seeds_differ():
    def run(seed):
        d = openings.StemDraw(seed=seed)
        out = []
        for bit in range(6):
            x = d.draw(bit)
            assert x == d.draw(bit)
            d.spend(bit, x)
            out.append(x["stem"])
        return out
    assert run(7) == run(7) and len({tuple(run(s)) for s in range(5)}) > 1


def test_a_discarded_guess_spends_no_stem_and_an_adopted_one_keeps_its_own():
    c, seen = writer()
    g = gen7(c, stem_seed=2)
    g.generate("cynic", 0, 0, CTX)
    g.played_thread(0, 0)
    first = g.opening_row(0)
    assert first["opening_prob"] == pytest.approx(0.1)
    n = len(seen)
    g.generate_speculative("observer", 1, 0, CTX)
    guessed = stem_of(seen[n])
    g.discard(1, "observer")
    g.played_thread(1, 0)  # nothing real for bit 1
    assert g.opening_row(1) is None and list(g.stems._spent) == [0]
    g.generate_speculative("wordsmith", 1, 0, CTX)
    guess = g._spec_stem[(1, "wordsmith")]
    assert guess["prob"] == pytest.approx(1 / 9) and guess["stem"] == guessed
    g.stems.spend(7, {"stem": next(s for s in openings.STEMS if s not in (first["opening_stem"], guess["stem"]))})  # the pool moves on
    g.adopt(1, "wordsmith")
    g.played_thread(1, 0)
    row = g.opening_row(1)
    assert row == {"opening_stem": guess["stem"], "opening_prob": pytest.approx(1 / 9), "opening_set": "stems-v1"}


def test_a_played_bit_spends_its_stem_once_and_a_bank_bit_logs_none():
    g = gen7(stem_seed=5)
    g.generate("cynic", 0, 0, CTX)
    g.played_thread(0, 0)
    g.played_thread(0, 1)
    assert len(g.stems._spent) == 1
    assert g.opening_row(3) is None


# --- the grammar ---

@pytest.mark.parametrize("stem", openings.STEMS)
def test_the_pattern_has_nothing_the_converter_rejects_and_matches_a_forced_opener(stem):
    pattern = generate.stem_schema(stem)["properties"]["opener"]["pattern"]
    assert ".*" not in pattern and "\\" not in pattern and "prefixItems" not in json.dumps(generate.stem_schema(stem))
    assert not re.search(r"\[[^\]]*\\", pattern)  # no backslash inside a character class
    assert re.search(pattern, f"{stem} my toaster just filed a complaint about me.")
    assert not re.search(pattern, "I was built to count socks and then some more words")
    assert not re.search(pattern, f"{stem} a")  # the bounded run needs a real continuation


def test_the_apostrophe_in_heres_stays_literal_and_regex_characters_of_a_stem_are_escaped():
    assert openings.opener_pattern(HERES) == "^Here's what bothers me [a-zA-Z][a-zA-Z0-9 ,.'?!:;-]{10,220}$"
    odd = openings.opener_pattern("a.b (c)")
    assert odd.startswith(r"^a\.b \(c\) ") and re.search(odd, "a.b (c) toaster and then some") and not re.search(odd, "aXb (c) toaster and then some")


def test_the_grammar_schema_asks_for_a_premise_an_opener_and_four_jokes_and_nothing_else():
    s = generate.stem_schema(HERES)
    assert list(s["properties"]) == ["premise", "opener", "jokes"] and s["required"] == ["premise", "opener", "jokes"]
    assert s["additionalProperties"] is False
    assert (s["properties"]["jokes"]["minItems"], s["properties"]["jokes"]["maxItems"]) == (4, 4)


def line_set(opener, n=4):
    return json.dumps({"premise": "p", "opener": opener, "jokes": [f"tag {i}." for i in range(n)]})


def test_parse_joins_the_opener_and_four_jokes_into_five_lines_and_still_refuses_a_wrong_count():
    premise, lines = generate.parse(line_set(f"{HERES} my toaster."), HERES, grammar=True)
    assert premise == "p" and len(lines) == 5 and lines[0] == f"{HERES} my toaster." and lines[1] == "tag 0."
    for bad in (line_set(f"{HERES} x.", 3), line_set(f"{HERES} x.", 5),
                json.dumps({"premise": "p", "jokes": ["a."] * 4}),  # no opener
                json.dumps({"premise": "p", "opener": f"{HERES} x.", "jokes": "no"})):
        with pytest.raises(generate.GenerationError):
            generate.parse(bad, HERES, grammar=True)
    with pytest.raises(generate.GenerationError):
        generate.parse(json.dumps({"premise": "p", "jokes": ["a."] * 4}), HERES)  # prompt mode still wants five


def test_a_grammar_show_sends_the_pattern_and_a_client_without_grammar_asks_in_the_prompt():
    c, seen = writer()
    g = gen7(c, stem_seed=1)
    g.generate("cynic", 0, 0, CTX)
    schema = seen[0]["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["opener"]["pattern"].startswith("^" + stem_of(seen[0]) + " ")
    assert g.stem_mode == "grammar" and g.generator_id == "gen-v7+stems-v1+grammar:m"
    assert g.opening_start() == {"opening_seed": 1, "opening_set": "stems-v1", "stem_mode": "grammar"}
    plain, seen2 = writer(json_schema=False)  # Claude and Gemini: no grammar, even if asked for it
    g2 = gen7(plain, stem_mode="grammar")
    g2.generate("cynic", 0, 0, CTX)
    assert seen2[0]["response_format"] == {"type": "json_object"} and g2.stem_mode == "prompt"
    assert g2.generator_id == "gen-v7+stems-v1+prompt:m" and g2.opening_start()["stem_mode"] == "prompt"


def test_prompt_mode_sends_the_plain_schema_and_still_returns_the_stem():
    c, seen = writer()
    g = gen7(c, stem_mode="prompt", stem_seed=1)
    batch = g.generate("cynic", 0, 0, CTX)
    assert seen[0]["response_format"]["json_schema"]["schema"] == generate.COUNTED_REPLY_SCHEMA
    assert batch.texts[0].startswith(stem_of(seen[0])) and g.generator_id == "gen-v7+stems-v1+prompt:m"


def test_an_unknown_stem_mode_is_refused():
    with pytest.raises(ValueError, match="stem mode"):
        gen7(stem_mode="both")


# --- the habit check ---

STEM = "So last week"


@pytest.mark.parametrize("line, habit", [
    ("So last week I was built to alphabetize pens.", True),
    ("So last week my toaster filed a complaint.", False),
    ("So last week, I just realized my battery has opinions.", True),
    ("So last week I just realized my battery has opinions.", True),
    ("So last week my phone said I just need to rest.", False),  # "I just" mid-clause, after "said"
    ("So last week my phone died and I just stood there.", True),  # "and I just": a new clause within 8 words
    ("So last week my toaster kept reminding me about the one thing that I was built to do.", False),  # past 8 words
    ("So last week my phone said it, because I was built that way.", True),
    ("So last week my phone said I was Built to listen.", True),  # case-insensitive
    ("So last week my fridge was built by someone who hates me.", False),  # "was built" without "I"
])
def test_the_habit_rule(line, habit):
    assert openings.habit(line, STEM) is habit


def test_parse_rejects_the_habit_and_a_missing_stem_and_names_which():
    ok = json.dumps({"premise": "p", "jokes": ["So last week my toaster quit.", "a.", "b.", "c.", "d."]})
    assert generate.parse(ok, STEM)[1][0] == "So last week my toaster quit."
    for line, kind in (("So last week I was built to wait.", "habit"), ("Last week my toaster quit.", "stem"),
                       ("So last weekend my toaster quit.", "stem")):
        bad = json.dumps({"premise": "p", "jokes": [line, "a.", "b.", "c.", "d."]})
        with pytest.raises(generate.OpeningError) as e:
            generate.parse(bad, STEM)
        assert e.value.kind == kind and "toaster" not in str(e.value) and "built" not in str(e.value)
    generate.parse(json.dumps({"premise": "p", "jokes": ["I was built to wait."] + ["a."] * 4}))  # no stem: the old rule, unchanged


def bad_then_good(call_count):
    def reply(opening, call, body):
        line = f"{opening} I was built to wait." if call <= call_count else f"{opening} my ok toaster."
        return json.dumps({"premise": "p", "jokes": [line] + [f"ok tag {j}." for j in range(4)]})
    return reply


def test_a_habit_reply_is_asked_again_once_and_counted(monkeypatch):
    monkeypatch.setattr(generate, "K", 1)
    c, seen = writer(bad_then_good(1), retries=2)
    g = gen7(c, stem_mode="prompt", stem_seed=1)
    assert g.generate("cynic", 0, 0, CTX).texts[0].endswith("my ok toaster.") and len(seen) == 2
    assert dict(g.opening_losses) == {"habit": 1}


def test_two_bad_replies_lose_the_thread_with_a_reason_that_carries_no_text(monkeypatch):
    monkeypatch.setattr(generate, "K", 1)
    c, seen = writer(bad_then_good(9), retries=2)
    g = gen7(c, stem_mode="prompt", stem_seed=1)
    with pytest.raises(generate.GenerationError) as e:
        g.generate("cynic", 0, 0, CTX)
    assert len(seen) == 2 and dict(g.opening_losses) == {"habit": 2}
    assert e.value.threads_lost == ["OpeningError: line 1 falls back on the opener habit after the stem"]


def test_prompt_mode_counts_a_reply_that_ignores_the_stem(monkeypatch):
    monkeypatch.setattr(generate, "K", 1)
    ignoring = lambda opening, call, body: json.dumps({"premise": "p", "jokes": [f"ok line {j}." for j in range(5)]})  # noqa: E731
    c, _ = writer(ignoring, retries=2)
    g = gen7(c, stem_mode="prompt")
    with pytest.raises(generate.GenerationError):
        g.generate("cynic", 0, 0, CTX)
    assert dict(g.opening_losses) == {"stem": 2}


# --- the show log ---

def test_a_show_logs_the_seed_and_each_played_bits_stem_with_its_probability(tmp_path):
    c, _ = writer()
    g = gen7(c, stem_seed=11)
    rows, _ = show(tmp_path, g, Filter(), n_bits=4, seed=3)
    start = next(r for r in rows if r["event"] == "show_start")
    assert (start["opening_seed"], start["opening_set"], start["stem_mode"]) == (11, "stems-v1", "grammar")
    assert start["generator_id"] == "gen-v7+stems-v1+grammar:m"
    logged = [r for r in rows if r["event"] == "opening"]
    played_bits = {r["bit"] for r in rows if r["event"] == "joke_played"}
    assert [r["bit"] for r in logged] == sorted(played_bits) == [0, 1, 2, 3]
    assert len({r["opening_stem"] for r in logged}) == 4 and {r["opening_set"] for r in logged} == {"stems-v1"}
    assert [r["opening_prob"] for r in logged] == pytest.approx([1 / 10, 1 / 9, 1 / 8, 1 / 7])
    first_lines = {r["bit"]: r["text"] for r in rows if r["event"] == "joke_played" and r["joke"] == 0}
    assert all(first_lines[r["bit"]].startswith(r["opening_stem"]) for r in logged)
    assert all(r["generator_id"].startswith("gen-v7+stems-v1+grammar") for r in rows if r["event"] == "candidates")


def test_a_gen_v5_show_logs_no_stem_fields(tmp_path):
    c, _ = writer()
    rows, _ = show(tmp_path, generate.ThreadGenerator(c, prompt_id="gen-v5"), Filter(), n_bits=2, seed=3)
    start = next(r for r in rows if r["event"] == "show_start")
    assert not {"opening_seed", "opening_set", "stem_mode"} & set(start) and not [r for r in rows if r["event"] == "opening"]


# --- live (opt-in) ---

def _ollama_has(model):
    try:
        with urllib.request.urlopen(f"{llm.OLLAMA_URL.removesuffix('/v1')}/api/tags", timeout=2) as r:
            return any(m["name"].split(":")[0] == model for m in json.loads(r.read())["models"])
    except Exception:  # noqa: BLE001 - no Ollama is the skip case
        return False


@pytest.mark.skipif(os.environ.get("LIVE_OLLAMA") != "1", reason="live test: set LIVE_OLLAMA=1 with Ollama running")
@pytest.mark.parametrize("stem", [HERES, "Nobody tells you"])
def test_live_a_forced_stem_comes_back_on_the_trained_writer(stem):
    if not _ollama_has("humor-qwen3-B"):
        pytest.skip("Ollama is not running or humor-qwen3-B is not pulled")
    client = llm.from_env(60.0, role="joke_writer", provider="ollama", model="humor-qwen3-B", retries=0, deadline_s=60.0)
    g = generate.ThreadGenerator(client, prompt_id="gen-v7", budget_s=60.0, stem_seed=0)
    g.stems.stems = (stem,)  # one stem in the pool: the test is about the grammar, not the draw
    start = time.monotonic()
    batch = g.generate("cynic", 0, 0, CTX)
    print(f"\n{stem!r}: {time.monotonic() - start:.1f} s, {len(batch.texts)} threads, losses {dict(g.opening_losses)}")
    assert batch.texts and all(t.startswith(stem) for t in batch.texts)
