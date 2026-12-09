"""The OpenRouter spending guard and judge client, with a fake server: no network, no key, no money."""
import io
import json
import math
import sys
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from judge_redo import cost_guard as cg  # noqa: E402
from judge_redo import openrouter_judge as oj  # noqa: E402


# --- the guard -----------------------------------------------------------------------------------------------------------

def test_estimate_is_prompt_tokens_times_price_plus_one_output_token_per_call():
    assert cg.estimate([100, 200], prompt_price=1e-6, completion_price=2e-6) == pytest.approx(300e-6 + 2 * 2e-6)


def test_token_count_overestimates():
    assert cg.tokens("x" * 300) == 120  # 100 tokens at 3 characters each, plus 20%


def test_a_plan_over_the_limit_stops_with_the_warning(tmp_path):
    said = []
    g = cg.Guard(tmp_path / "spend.json", out=said.append)
    g.check_plan(4.99)
    with pytest.raises(cg.CostWarning):
        g.check_plan(5.01)
    assert said[-1] == "COST WARNING: projected/actual spend $5.01 exceeds the $5.00 limit. Stopped. Waiting for the user."


def test_spending_stops_at_the_limit_and_warns_at_each_notice(tmp_path):
    said = []
    g = cg.Guard(tmp_path / "spend.json", out=said.append)
    for _ in range(4):
        g.add(1.2, fallback=0.0)  # 1.2, 2.4, 3.6, 4.8
    assert [s for s in said if s.startswith("notice")] == [
        "notice: OpenRouter spend has passed $1.00 (now $1.2000)",
        "notice: OpenRouter spend has passed $2.50 (now $3.6000)",
        "notice: OpenRouter spend has passed $4.00 (now $4.8000)"]
    with pytest.raises(cg.CostWarning):
        g.add(0.3, fallback=0.0)


def test_the_running_total_survives_a_restart_and_a_missing_cost_uses_the_estimate(tmp_path):
    g = cg.Guard(tmp_path / "spend.json")
    g.add(0.5, fallback=9.9)
    g.add(None, fallback=0.25)
    again = cg.Guard(tmp_path / "spend.json")
    assert again.total == pytest.approx(0.75) and again.state["calls"] == 2 and again.state["estimated_calls"] == 1
    with pytest.raises(cg.CostWarning):
        again.check_plan(4.5)


# --- reading the answer --------------------------------------------------------------------------------------------------

def reply(top, text="A", cost=0.0001, provider="Fake"):
    return {"choices": [{"message": {"content": text},
                         "logprobs": {"content": [{"token": text, "top_logprobs": [{"token": t, "logprob": math.log(p)} for t, p in top]}]}}],
            "usage": {"cost": cost}, "provider": provider}


def test_probabilities_of_a_b_and_t_are_renormalized_and_spaces_or_case_dont_matter():
    r = oj.read_answer(reply([("A", 0.6), (" B", 0.2), ("t", 0.1), ("The", 0.1)]))
    assert r["winner"] == "a" and r["pa"] + r["pb"] + r["pt"] == pytest.approx(1, abs=1e-3)
    assert r["pa"] == pytest.approx(0.6 / 0.9, abs=1e-3)


def test_without_logprobs_the_answer_letter_decides_and_probabilities_are_empty():
    body = {"choices": [{"message": {"content": " b"}}]}
    assert oj.read_answer(body) == {"winner": "b", "pa": None, "pb": None, "pt": None}


def test_the_judge_prompt_is_the_clusters():
    item = {"kind": "robot", "role": "tag", "premise": "P", "lines": ["one"]}
    msgs = oj.messages(item, "x", "y")
    assert msgs[0]["content"] == "You are an expert comedy judge with a great sense of humor."
    assert msgs[1]["content"].startswith('Two candidate lines for a robot comedian\'s live stand-up bit. Premise: "P"\nThe bit so far:\n- one\n'
                                         "Each candidate is the next line (a tag on the last line).\n\nJoke A: x\n\nJoke B: y\n\n")
    assert msgs[1]["content"].endswith("Answer with a single letter: A, B, or T for a tie.")


# --- a run against a fake server -----------------------------------------------------------------------------------------

def tiny_data(n=3):
    items = {f"p{i}": {"id": f"p{i}", "kind": "headline", "headline": f"h{i}"} for i in range(n)}
    groups = {f"p{i}": [{"prompt_id": f"p{i}", "cand_id": f"p{i}|q32|x|0", "joke": "short"},
                        {"prompt_id": f"p{i}", "cand_id": f"p{i}|qn80|y|0", "joke": "much longer"}] for i in range(n)}
    return items, groups


def test_a_run_judges_both_orders_writes_the_clusters_format_and_resumes(tmp_path):
    sent = []
    post = lambda body: sent.append(body) or reply([("B", 0.9), ("A", 0.1)], text="B")
    items, groups = tiny_data()
    j = oj.OpenRouterJudge("llama70", "k", cg.Guard(tmp_path / "s.json", out=lambda *_: None), post=post, out=lambda *_: None)
    out = tmp_path / "tryout_llama70.jsonl"
    assert j.run(items, groups, out, (1e-6, 1e-6)) == 6
    rows = [json.loads(x) for x in open(out)]
    assert {(r["prompt_id"], r["a"]) for r in rows} == {(p, g[k]["cand_id"]) for p, g in groups.items() for k in (0, 1)}
    assert all(set(r) >= {"prompt_id", "a", "b", "judge", "winner", "pa", "pb", "pt", "provider", "cost"} for r in rows)
    b = sent[0]
    assert b["model"] == "meta-llama/llama-3.3-70b-instruct" and b["temperature"] == 0 and b["max_tokens"] == 1
    assert b["logprobs"] is True and b["provider"] == {"require_parameters": True, "ignore": ["Cloudflare"], "quantizations": ["fp8"]}
    assert j.run(items, groups, out, (1e-6, 1e-6)) == 0 and len(sent) == 6  # restart: nothing re-sent
    assert cg.Guard(tmp_path / "s.json").total == pytest.approx(6 * 0.0001)


def test_rate_limits_are_retried_and_other_errors_raise(tmp_path):
    calls = []
    def post(body):
        calls.append(1)
        if len(calls) < 3:
            raise urllib.error.HTTPError("u", 429, "slow down", {}, io.BytesIO())
        return reply([("A", 1.0)])
    items, groups = tiny_data(1)
    j = oj.OpenRouterJudge("qwen72", "k", cg.Guard(tmp_path / "s.json", out=lambda *_: None), post=post, sleep=lambda s: None, out=lambda *_: None)
    assert j.run(items, groups, tmp_path / "o.jsonl", (1e-6, 1e-6)) == 2 and len(calls) == 4
    bad = lambda body: (_ for _ in ()).throw(urllib.error.HTTPError("u", 401, "no", {}, io.BytesIO()))
    j2 = oj.OpenRouterJudge("qwen72", "k", cg.Guard(tmp_path / "s2.json", out=lambda *_: None), post=bad, out=lambda *_: None)
    with pytest.raises(urllib.error.HTTPError):
        j2.run(items, groups, tmp_path / "o2.jsonl", (1e-6, 1e-6))


def test_timeouts_are_retried(tmp_path):
    calls = []
    def post(body):
        calls.append(1)
        if len(calls) == 1:
            raise TimeoutError("The read operation timed out")
        return reply([("A", 1.0)])
    items, groups = tiny_data(1)
    j = oj.OpenRouterJudge("qn80", "k", cg.Guard(tmp_path / "s.json", out=lambda *_: None), post=post, sleep=lambda s: None, out=lambda *_: None)
    assert j.run(items, groups, tmp_path / "o.jsonl", (1e-6, 1e-6)) == 2 and len(calls) == 3


def test_a_run_whose_estimate_passes_the_limit_sends_nothing(tmp_path):
    sent = []
    items, groups = tiny_data()
    j = oj.OpenRouterJudge("llama70", "k", cg.Guard(tmp_path / "s.json", out=lambda *_: None), post=lambda b: sent.append(b), out=lambda *_: None)
    with pytest.raises(cg.CostWarning):
        j.run(items, groups, tmp_path / "o.jsonl", (1.0, 1.0))  # $1 per token
    assert sent == []


def test_prices_take_the_dearest_allowed_provider_and_need_logprobs():
    info = {"endpoints": [{"quantization": "fp8", "logprobs": True, "prompt_price": 1e-7, "completion_price": 2e-7},
                          {"quantization": "fp8", "logprobs": True, "prompt_price": 3e-7, "completion_price": 1e-7},
                          {"quantization": "bf16", "logprobs": True, "prompt_price": 9e-7, "completion_price": 9e-7},
                          {"quantization": "fp8", "logprobs": False, "prompt_price": 8e-7, "completion_price": 8e-7}]}
    assert oj.prices_for(info) == (3e-7, 2e-7)
    assert oj.prices_for(info, quant=[]) == (9e-7, 9e-7)
    assert oj.prices_for({"endpoints": [{"quantization": "fp8", "logprobs": False, "prompt_price": 1, "completion_price": 1}]}) is None


def test_without_probabilities_the_request_leaves_them_out_and_prices_ignore_them(tmp_path):
    j = oj.OpenRouterJudge("qwen72", "k", cg.Guard(tmp_path / "s.json"), logprobs=False)
    body = j.request([{"role": "user", "content": "x"}])
    assert "logprobs" not in body and "top_logprobs" not in body and body["max_tokens"] == 1
    info = {"endpoints": [{"quantization": "fp8", "logprobs": False, "prompt_price": 3e-7, "completion_price": 4e-7}]}
    assert oj.prices_for(info) is None and oj.prices_for(info, logprobs=False) == (3e-7, 4e-7)


def test_the_key_comes_from_backend_env_and_a_missing_key_stops(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("# keys\nOPENROUTER_API_KEY='sk-or-test'\n")
    assert oj.api_key(env) == "sk-or-test"
    with pytest.raises(SystemExit, match="not set"):
        oj.api_key(tmp_path / "missing.env")
