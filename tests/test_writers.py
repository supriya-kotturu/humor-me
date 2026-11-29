"""The per-show joke writer (D-127): the list, the start message and what main does with it. No network, no Ollama."""
import importlib
import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from app import distinct, generate, writers  # noqa: E402
from app.protocol import ProtocolError, parse  # noqa: E402
from app.rooms import ReactionConfig  # noqa: E402
from app.tts import to_wav  # noqa: E402

main = importlib.import_module("app.main")
ENV = ("JOKE_SOURCE", "GENERATOR", "JOKE_WRITER_PROVIDER", "JOKE_WRITER_MODEL", "OLLAMA_URL", "LLM_MODEL",
       "SAFETY_CHECK_PROVIDER", "SAFETY_CHECK_MODEL", "GEMINI_BASE_URL")
B, A, C = "humor-qwen3-B", "qwen3:4b-instruct", "humor-qwen3-C"


@pytest.fixture
def env(monkeypatch):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.fixture
def local(env):
    env.setenv("JOKE_SOURCE", "llm")
    env.setenv("JOKE_WRITER_PROVIDER", "ollama")
    return env


def test_the_list_and_its_order_are_the_users():
    assert [m for m, _ in writers.CHOICES] == [B, A, C]
    assert writers.CHOICES[0][1].startswith("B: trained")


@pytest.mark.parametrize("named, want", [(None, B), (B, B), (C, C), ("bonsai-2:4b", B), ("anything", B)])
def test_default_is_the_env_writer_when_offered_else_b(env, named, want):
    if named:
        env.setenv("JOKE_WRITER_MODEL", named)
    assert writers.default() == want


def test_resolve_takes_none_a_choice_and_refuses_the_rest(env):
    assert writers.resolve(None) == writers.resolve("") == B
    assert [writers.resolve(m) for m, _ in writers.CHOICES] == [B, A, C]
    with pytest.raises(ValueError, match="unknown writer"):
        writers.resolve("bonsai-2:4b")


def test_enabled_needs_the_llm_source_and_a_local_writer(env):
    assert not writers.enabled()
    env.setenv("JOKE_SOURCE", "llm")
    assert not writers.enabled()  # gemini by default
    env.setenv("JOKE_WRITER_PROVIDER", "anthropic")
    assert not writers.enabled()
    env.setenv("JOKE_WRITER_PROVIDER", "ollama")
    assert writers.enabled()


def test_the_root_drops_the_v1_suffix(env):
    assert writers.ollama_root() == "http://127.0.0.1:11434"
    env.setenv("OLLAMA_URL", "http://box:11434/v1/")
    assert writers.ollama_root() == "http://box:11434"


def test_listing_marks_what_ollama_has_and_keeps_the_order(local):
    urls = []

    def http(url):
        urls.append(url)
        return {"models": [{"name": "humor-qwen3-B:latest"}, {"name": A}]}

    got = writers.listing(http)
    assert urls == ["http://127.0.0.1:11434/api/tags"]
    assert got["enabled"] and got["default"] == B and "error" not in got
    assert [(w["model"], w["installed"]) for w in got["writers"]] == [(B, True), (A, True), (C, False)]


def test_an_unreachable_ollama_lists_every_writer_as_not_installed(local):
    def down(url):
        raise OSError("refused")

    got = writers.listing(down)
    assert got["enabled"] and not any(w["installed"] for w in got["writers"]) and "refused" in got["error"]
    assert len(got["writers"]) == 3


def test_listing_is_off_without_a_local_writer_and_makes_no_call(env):
    env.setenv("JOKE_SOURCE", "bank")

    def never(url):
        raise AssertionError("no HTTP call expected")

    assert writers.listing(never) == {"enabled": False, "default": None, "writers": []}


def test_unload_others_stops_only_loaded_writers_that_are_not_kept(local):
    posts = []
    loaded = {"models": [{"name": B + ":latest"}, {"name": A}, {"name": C + ":latest"}, {"name": "bonsai-2:4b"},
                         {"name": "nomic-embed-text:latest"}]}
    got = writers.unload_others(B, http=lambda url: loaded, post=lambda url, body: posts.append((url, body)))
    assert got == [A, C + ":latest", "bonsai-2:4b"]
    assert posts == [("http://127.0.0.1:11434/api/generate", {"model": m, "keep_alive": 0}) for m in got]


def test_unload_others_swallows_a_failing_post_and_a_dead_ps(local):
    def bad_post(url, body):
        raise OSError("boom")

    assert writers.unload_others(B, http=lambda url: {"models": [{"name": A}]}, post=bad_post) == []

    def down(url):
        raise OSError("down")

    assert writers.unload_others(B, http=down, post=bad_post) == []


# --- protocol ---

START = {"type": "start", "context": {"venue": "bar", "energy": "normal", "age": "mixed"}, "room": "sim", "operator": "t"}


def parsed(**extra):
    return parse({"text": json.dumps({**START, **extra})})


def test_start_accepts_an_optional_writer():
    assert parsed(writer=C)["writer"] == C
    assert "writer" not in parsed()
    assert parsed(writer="x" * 64)["writer"] == "x" * 64


@pytest.mark.parametrize("bad", ["", 3, ["a"], True, "x" * 65])
def test_start_refuses_a_malformed_writer(bad):
    with pytest.raises(ProtocolError, match="writer"):
        parsed(writer=bad)


# --- generate ---

def stack_env(env):
    env.setenv("GEMINI_BASE_URL", "http://g/v1")
    env.setenv("SAFETY_CHECK_MODEL", "flash-lite")


def test_llm_stack_builds_the_chosen_writer_and_leaves_the_safety_client_alone(local):
    stack_env(local)
    gen, filt, *_ = generate.llm_stack("sim")
    gen_c, filt_c, *_ = generate.llm_stack("sim", C)
    assert gen_c.client.model == C and gen.client.model != C
    assert filt_c.client.model == filt.client.model and filt_c.client.base_url == filt.client.base_url


def test_the_generator_id_names_the_chosen_writer(local):
    stack_env(local)
    gen, *_ = generate.llm_stack("sim", C)
    assert gen.generator_id.endswith(f":{C}")


# --- main ---

class FakeTTS:
    def synthesize(self, text):
        return to_wav(np.zeros(2400))


@pytest.fixture
def server(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "get_tts", FakeTTS)
    monkeypatch.setattr(main, "sessions_dir", tmp_path)
    monkeypatch.setattr(main, "reaction_config", ReactionConfig(
        holds={3: 0.003, 2: 0.002, 1: 0.001, 0: 0.001, None: 0.0}, timeout_s=0.5))
    return tmp_path


def run_start(**extra):
    msgs = []
    with TestClient(main.app).websocket_connect("/ws") as ws:
        ws.send_json({**START, **extra})
        while True:
            frame = ws.receive()
            if frame.get("bytes") is not None:
                ws.send_json({"type": "played"})
                continue
            msg = json.loads(frame["text"])
            msgs.append(msg)
            if msg["type"] == "show_end":
                return msgs


def spy_stack(monkeypatch):
    from app.bank import BankGenerator
    from app.live import BankOnlySafety
    calls = {"stack": [], "unload": []}

    def stack(room, writer=None, prompt=None):
        calls["stack"].append(writer)
        calls.setdefault("prompt", []).append(prompt)
        return BankGenerator(), BankOnlySafety(), None, ["a filler"]

    monkeypatch.setattr(main, "make_stack", stack)
    monkeypatch.setattr(main, "warm_up", lambda g: None)
    monkeypatch.setattr(writers, "unload_others", lambda keep: calls["unload"].append(keep) or [])
    return calls


def test_a_start_with_a_writer_builds_that_stack_and_unloads_the_others(server, local, monkeypatch):
    calls = spy_stack(monkeypatch)
    msgs = run_start(writer=C)
    assert calls["stack"] == [C] and calls["unload"] == [C] and msgs[-1]["status"] == "finished"


def test_a_start_without_a_writer_gets_the_default(server, local, monkeypatch):
    calls = spy_stack(monkeypatch)
    run_start()
    assert calls["stack"] == [B]


def test_an_unknown_writer_is_an_error_and_no_show_starts(server, local, monkeypatch):
    calls = spy_stack(monkeypatch)
    msgs = run_start(writer="bonsai-2:4b")
    assert any(m["type"] == "error" and "unknown writer" in m["message"] for m in msgs)
    assert msgs[-1]["status"] == "aborted" and calls["stack"] == [] and calls["unload"] == []
    assert list(server.glob("*.jsonl")) == []


def test_the_bank_ignores_a_writer(server, env, monkeypatch):
    env.setenv("JOKE_SOURCE", "bank")
    calls = spy_stack(monkeypatch)
    msgs = run_start(writer=C)
    assert msgs[-1]["status"] == "finished" and calls["stack"] == [None] and calls["unload"] == []


# --- the per-show prompt version and distinct pick (D-129) ---

def test_every_offered_prompt_exists_and_v5_leads():
    assert set(writers.PROMPT_IDS) <= set(generate.PROMPTS)
    assert writers.PROMPT_IDS == ("gen-v5", "gen-v6", "gen-v7", "gen-v4")


@pytest.mark.parametrize("named, want", [(None, "gen-v5"), ("gen-v6", "gen-v6"), ("gen-v3", "gen-v5")])
def test_default_prompt_is_prompt_id_when_offered_else_v5(monkeypatch, named, want):
    if named:
        monkeypatch.setattr(generate, "PROMPT_ID", named)
    assert writers.default_prompt() == want


def test_resolve_prompt_and_pick(env):
    assert writers.resolve_prompt(None) == "gen-v5" and writers.resolve_prompt("gen-v6") == "gen-v6"
    with pytest.raises(ValueError, match="unknown writer version"):
        writers.resolve_prompt("gen-v9")
    assert writers.resolve_pick(None) == distinct.UNIFORM
    assert writers.resolve_pick(True) == distinct.DISTINCT and writers.resolve_pick(False) == distinct.UNIFORM
    env.setenv("DISTINCT_PICK", "1")
    assert writers.resolve_pick(None) == distinct.DISTINCT and writers.resolve_pick(False) == distinct.UNIFORM


def test_listing_offers_the_versions_and_the_pick_default(local):
    got = writers.listing(lambda url: {"models": []})
    assert [p["id"] for p in got["prompts"]] == ["gen-v5", "gen-v6", "gen-v7", "gen-v4"] and got["default_prompt"] == "gen-v5"
    assert got["distinct_default"] is False
    local.setenv("DISTINCT_PICK", "1")
    assert writers.listing(lambda url: {"models": []})["distinct_default"] is True


def test_start_returns_the_prompt_and_distinct_it_validated():
    got = parsed(prompt="gen-v6", distinct=True)
    assert got["prompt"] == "gen-v6" and got["distinct"] is True
    assert parsed(distinct=False)["distinct"] is False
    assert "prompt" not in parsed() and "distinct" not in parsed()


@pytest.mark.parametrize("extra", [{"prompt": ""}, {"prompt": 3}, {"prompt": "x" * 33}, {"distinct": "yes"}, {"distinct": 1}])
def test_start_refuses_a_malformed_prompt_or_distinct(extra):
    with pytest.raises(ProtocolError, match="prompt|distinct"):
        parsed(**extra)


def test_llm_stack_builds_the_chosen_prompt(local):
    stack_env(local)
    assert generate.llm_stack("sim")[0].prompt_id == "gen-v5"
    assert generate.llm_stack("sim", None, "gen-v6")[0].generator_id.startswith("gen-v6")


def real_stack_spy(monkeypatch):
    """The real ThreadGenerator with a scripted writer, so the logged generator_id is the one a show would write."""
    from tests.test_generate import Filter, client, completion, thread_reply
    seen = {}

    def stack(room, writer=None, prompt=None):
        seen["prompt"] = prompt
        c, _ = client((200, completion(thread_reply("ok"))))
        return generate.ThreadGenerator(c, prompt_id=prompt), Filter(), None, ["a filler"]

    monkeypatch.setattr(main, "make_stack", stack)
    monkeypatch.setattr(main, "warm_up", lambda g: None)
    monkeypatch.setattr(writers, "unload_others", lambda keep: [])
    return seen


def logged(server):
    (path,) = server.glob("*.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    start = next(r for r in rows if r["event"] == "show_start")
    ids = {r["generator_id"] for r in rows if r["event"] == "candidates"}
    return start["pick_rule"], ids


def test_a_start_with_v6_and_distinct_is_logged_as_such(server, local, monkeypatch):
    seen = real_stack_spy(monkeypatch)
    assert run_start(prompt="gen-v6", distinct=True)[-1]["status"] == "finished"
    rule, ids = logged(server)
    assert seen["prompt"] == "gen-v6" and rule == "distinct-v1" and ids and all(i.startswith("gen-v6") for i in ids)


def test_a_start_with_no_toggles_is_logged_as_v5_and_uniform(server, local, monkeypatch):
    seen = real_stack_spy(monkeypatch)
    assert run_start()[-1]["status"] == "finished"
    rule, ids = logged(server)
    assert seen["prompt"] == "gen-v5" and rule == "uniform" and ids and all(i.startswith("gen-v5") for i in ids)


def test_an_unknown_prompt_fails_before_the_show_starts(server, local, monkeypatch):
    real_stack_spy(monkeypatch)
    msgs = run_start(prompt="gen-v9")
    assert any(m["type"] == "error" and "unknown writer version" in m["message"] for m in msgs)
    assert msgs[-1]["status"] == "aborted" and list(server.glob("*.jsonl")) == []


def test_the_bank_ignores_the_prompt_and_distinct(server, env, monkeypatch):
    env.setenv("JOKE_SOURCE", "bank")
    calls = spy_stack(monkeypatch)
    msgs = run_start(prompt="gen-v6", distinct=True)
    assert msgs[-1]["status"] == "finished" and calls["prompt"] == [None]
    rule, _ = logged(server)
    assert rule == "uniform"


def test_the_writers_endpoint_serves_the_listing(local, monkeypatch):
    monkeypatch.setattr(writers, "listing", lambda: {"enabled": True, "default": B, "writers": []})
    assert TestClient(main.app).get("/writers").json() == {"enabled": True, "default": B, "writers": []}


# --- gen-v7's stem mode (D-130) ---

def test_resolve_stem_mode_defaults_to_the_grammar_and_refuses_the_rest():
    assert writers.resolve_stem_mode(None) == writers.resolve_stem_mode("") == "grammar"
    assert writers.resolve_stem_mode("prompt") == "prompt"
    with pytest.raises(ValueError, match="unknown stem mode"):
        writers.resolve_stem_mode("both")


def test_listing_offers_the_stem_modes(local):
    got = writers.listing(lambda url: {"models": []})
    assert [m["id"] for m in got["stem_modes"]] == ["grammar", "prompt"] and got["default_stem_mode"] == "grammar"


def test_start_returns_a_validated_stem_mode():
    assert parsed(stem_mode="prompt")["stem_mode"] == "prompt" and "stem_mode" not in parsed()
    for bad in ("", 3, "x" * 17):
        with pytest.raises(ProtocolError, match="stem_mode"):
            parsed(stem_mode=bad)


def stem_spy(monkeypatch):
    from app.bank import BankGenerator
    from app.live import BankOnlySafety
    calls = []

    def stack(room, writer=None, prompt=None, **options):
        calls.append((prompt, options))
        return BankGenerator(), BankOnlySafety(), None, ["a filler"]

    monkeypatch.setattr(main, "make_stack", stack)
    monkeypatch.setattr(main, "warm_up", lambda g: None)
    monkeypatch.setattr(writers, "unload_others", lambda keep: [])
    return calls


def test_gen_v7_gets_a_stem_mode_defaulting_to_the_grammar_and_other_versions_get_none(server, local, monkeypatch):
    calls = stem_spy(monkeypatch)
    run_start(prompt="gen-v7")
    run_start(prompt="gen-v7", stem_mode="prompt")
    run_start(prompt="gen-v6", stem_mode="prompt")
    run_start()
    assert calls == [("gen-v7", {"stem_mode": "grammar"}), ("gen-v7", {"stem_mode": "prompt"}), ("gen-v6", {}), ("gen-v5", {})]


def test_an_unknown_stem_mode_fails_before_the_show_starts(server, local, monkeypatch):
    stem_spy(monkeypatch)
    msgs = run_start(prompt="gen-v7", stem_mode="both")
    assert any(m["type"] == "error" and "unknown stem mode" in m["message"] for m in msgs)
    assert msgs[-1]["status"] == "aborted" and list(server.glob("*.jsonl")) == []


def test_llm_stack_builds_gen_v7_with_the_chosen_stem_mode(local):
    stack_env(local)
    gen = generate.llm_stack("sim", None, "gen-v7", "prompt")[0]
    assert gen.generator_id.startswith("gen-v7+stems-v1+prompt:") and gen.stems is not None
    assert generate.llm_stack("sim", None, "gen-v7")[0].generator_id.startswith("gen-v7+stems-v1+grammar:")
