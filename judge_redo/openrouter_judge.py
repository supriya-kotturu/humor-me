"""The judge tryout through OpenRouter instead of the cluster: same judge prompt, same output format.

The prompt, temperature 0 and A / B / T answer are copied from the cluster's ~/humorgen/train/judge.py, so
judge_redo/criteria.py scores the output unchanged. Every pair is judged in both orders. Spending is capped at $5.00 over
all runs (judge_redo/cost_guard.py). The key is read from backend/.env as OPENROUTER_API_KEY and never printed.
OpenRouter only runs models; training stays on the cluster.

Usage (repo root; --data defaults to data/judge_redo):
    python3 -m judge_redo.openrouter_judge models                     # free: ids, prices, providers with logprobs
    python3 -m judge_redo.openrouter_judge run --judge llama70 --pairs 10          # prints the estimate only
    python3 -m judge_redo.openrouter_judge run --judge llama70 --pairs 10 --yes    # dry run: 20 calls
    python3 -m judge_redo.openrouter_judge run --judge llama70 --yes               # the rest of the 200 pairs (resumes)
"""
import argparse
import json
import math
import os
import pathlib
import time
import urllib.error
import urllib.request

from judge_redo.cost_guard import Guard, estimate, tokens

ROOT = pathlib.Path(__file__).resolve().parent.parent
API = "https://openrouter.ai/api/v1"
# OpenRouter ids are checked by the `models` command before any paid call; ones it can't find are reported, not guessed.
MODELS = {
    "llama70": "meta-llama/llama-3.3-70b-instruct",
    "qwen72": "qwen/qwen-2.5-72b-instruct",
    "qn80": "qwen/qwen3-next-80b-a3b-instruct",
}
NOT_ON_OPENROUTER = {"q32": "Qwen2.5-32B-Instruct isn't served (checked 2026-12-08); it runs on the cluster"}
QUANT = ["fp8"]  # closest to the cluster's FP8 judges
IGNORE = ["Cloudflare"]  # lists logprobs but returned none in the 20-call test (2026-12-08)

# --- copied exactly from ~/humorgen/train/judge.py (do not reword) ---------------------------------------------------------
JUDGE_SYSTEM = "You are an expert comedy judge with a great sense of humor."
JUDGE_USER = """{context}

Joke A: {a}

Joke B: {b}

Which joke is funnier? Judge only how funny it is: surprise, punchline, wit. Do not reward length. Answer with a single letter: A, B, or T for a tie."""


def context_of(item: dict) -> str:
    k = item["kind"]
    if k == "headline":
        return f'Two jokes were written for this news headline: "{item["headline"]}"'
    if k == "wordpair":
        return f"Two jokes were written that must include the words: {item['word1']}, {item['word2']}"
    if k == "htb":
        return f'Two jokes were written for this prompt: "{item["prompt"]}"'
    if k == "robot":
        s = f'Two candidate lines for a robot comedian\'s live stand-up bit. Premise: "{item["premise"]}"'
        if item.get("lines"):
            s += "\nThe bit so far:\n" + "\n".join(f"- {t}" for t in item["lines"])
        role = {"opener": "the opening line", "tag": "the next line (a tag on the last line)",
                "closer": "the closing line (a callback payoff)"}[item["role"]]
        return s + f"\nEach candidate is {role}."
    if k == "bit":  # whole 5-line bits, for the robot evaluation
        return f'Two five-line stand-up bits performed by a robot comedian on the premise: "{item["premise"]}"'
    raise ValueError(k)
# --------------------------------------------------------------------------------------------------------------------------


def api_key(env_file: pathlib.Path = ROOT / "backend" / ".env") -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key and env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.strip().startswith("OPENROUTER_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        raise SystemExit("OPENROUTER_API_KEY is not set: add it to backend/.env (see the module docstring)")
    return key


def http(method: str, url: str, key: str | None = None, body: dict | None = None, timeout: int = 60) -> dict:
    req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body else None)
    req.add_header("Content-Type", "application/json")
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def messages(item: dict, first: str, second: str) -> list[dict]:
    return [{"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": JUDGE_USER.format(context=context_of(item), a=first, b=second)}]


def read_answer(body: dict) -> dict:
    """{winner, pa, pb, pt}: probabilities of A, B and T from the first token's top logprobs, renormalized to sum to 1.
    Without logprobs, the answer letter alone decides and the probabilities are None."""
    choice = body["choices"][0]
    content = ((choice.get("logprobs") or {}).get("content") or [])
    p = {"A": 0.0, "B": 0.0, "T": 0.0}
    if content:
        for t in content[0].get("top_logprobs") or []:
            letter = t["token"].strip().upper()
            if letter in p:
                p[letter] += math.exp(t["logprob"])
    if sum(p.values()) > 0:
        tot = sum(p.values())
        p = {k: v / tot for k, v in p.items()}
        w = max(p, key=p.get)
        return {"winner": {"A": "a", "B": "b", "T": "tie"}[w], "pa": round(p["A"], 4), "pb": round(p["B"], 4), "pt": round(p["T"], 4)}
    text = (choice.get("message") or {}).get("content", "").strip().upper()[:1]
    return {"winner": {"A": "a", "B": "b"}.get(text, "tie"), "pa": None, "pb": None, "pt": None}


class OpenRouterJudge:
    def __init__(self, judge: str, key: str, guard: Guard, post=None, quantizations=QUANT, sleep=time.sleep, out=print,
                 logprobs: bool = True):
        self.judge, self.model, self.key, self.guard, self.logprobs = judge, MODELS[judge], key, guard, logprobs
        self.post = post or (lambda body: http("POST", f"{API}/chat/completions", key, body))
        self.quant, self.sleep, self.out = quantizations, sleep, out

    def request(self, msgs: list[dict]) -> dict:
        provider = {"require_parameters": True, "ignore": IGNORE}
        if self.quant:
            provider["quantizations"] = self.quant
        body = {"model": self.model, "messages": msgs, "temperature": 0, "max_tokens": 1, "provider": provider,
                "usage": {"include": True}}
        if self.logprobs:  # no provider for this model returns them: the answer letter alone decides (plan, step 1)
            body.update(logprobs=True, top_logprobs=5)
        return body

    def call(self, msgs: list[dict], fallback_cost: float) -> dict:
        for attempt in range(5):
            try:
                body = self.post(self.request(msgs))
                break
            except urllib.error.HTTPError as e:
                if e.code not in (408, 429, 500, 502, 503, 504) or attempt == 4:
                    raise
                self.out(f"retry {attempt + 1}/5 after HTTP {e.code}")
                self.sleep(2 ** attempt)
            except (TimeoutError, urllib.error.URLError, ConnectionError) as e:  # a slow provider or a dropped connection
                if attempt == 4:
                    raise
                self.out(f"retry {attempt + 1}/5 after {type(e).__name__}")
                self.sleep(2 ** attempt)
        cost = (body.get("usage") or {}).get("cost")
        self.guard.add(cost, fallback_cost)
        return {**read_answer(body), "provider": body.get("provider"), "cost": cost}

    def run(self, items: dict, groups: dict, out_path: pathlib.Path, prices: tuple[float, float]):
        """groups: {prompt_id: [cand, cand]}; judges both orders of each pair, skipping calls already in out_path."""
        done = set()
        if out_path.exists():
            done = {(m["prompt_id"], m["a"], m["b"]) for m in map(json.loads, open(out_path))}
        todo = [(pid, x, y) for pid, (c1, c2) in groups.items() for x, y in ((c1, c2), (c2, c1))
                if (pid, x["cand_id"], y["cand_id"]) not in done]
        per_call = [tokens(m["content"]) for pid, x, y in todo for m in messages(items[pid], x["joke"], y["joke"])]
        per_call = [a + b for a, b in zip(per_call[::2], per_call[1::2])]
        self.guard.check_plan(estimate(per_call, *prices))
        self.out(f"{self.judge}: {len(todo)} calls to run, {len(done)} already done")
        with open(out_path, "a") as f:
            for (pid, x, y), toks in zip(todo, per_call):
                r = self.call(messages(items[pid], x["joke"], y["joke"]), estimate([toks], *prices))
                f.write(json.dumps({"prompt_id": pid, "a": x["cand_id"], "b": y["cand_id"], "judge": self.judge, **r},
                                   ensure_ascii=False) + "\n")
                f.flush()
        return len(todo)


def load(data: pathlib.Path, n_pairs: int | None):
    items = {it["id"]: it for it in map(json.loads, open(data / "tryout_prompts.jsonl"))}
    groups = {}
    for c in map(json.loads, open(data / "tryout_cands.jsonl")):
        groups.setdefault(c["prompt_id"], []).append(c)
    pids = list(groups)[:n_pairs] if n_pairs else list(groups)
    assert all(len(groups[p]) == 2 for p in pids)
    return items, {p: groups[p] for p in pids}


def model_info(model: str) -> dict:
    """Free: prices from /models and, per provider, quantization and whether it takes logprobs."""
    info = http("GET", f"{API}/models/{model}/endpoints")["data"]
    eps = [{"provider": e.get("provider_name"), "quantization": e.get("quantization"),
            "logprobs": "logprobs" in (e.get("supported_parameters") or []) and "top_logprobs" in (e.get("supported_parameters") or []),
            "prompt_price": float(e["pricing"]["prompt"]), "completion_price": float(e["pricing"]["completion"])}
           for e in info.get("endpoints", [])]
    return {"model": model, "endpoints": eps}


def prices_for(info: dict, quant=QUANT, logprobs: bool = True) -> tuple[float, float] | None:
    """The highest prices among the providers the request may use (logprobs if asked, and fp8 if any), so the
    estimate is safe."""
    ok = [e for e in info["endpoints"] if (e["logprobs"] or not logprobs) and (not quant or e["quantization"] in quant)]
    if not ok:
        return None
    return max(e["prompt_price"] for e in ok), max(e["completion_price"] for e in ok)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["models", "run"])
    ap.add_argument("--judge", choices=list(MODELS) + list(NOT_ON_OPENROUTER))
    ap.add_argument("--pairs", type=int, help="first N pairs only (dry run)")
    ap.add_argument("--data", type=pathlib.Path, default=ROOT / "data" / "judge_redo")
    ap.add_argument("--yes", action="store_true", help="spend money; without it only the estimate is printed")
    a = ap.parse_args(argv)
    if a.cmd == "models":
        lines = ["# OpenRouter judge models", "", "| Judge | Model id | Provider | Quantization | Logprobs | $ per 1M prompt tokens | $ per 1M output tokens |", "|---|---|---|---|---|---|---|"]
        for j, why in NOT_ON_OPENROUTER.items():
            lines.append(f"| {j} | — | {why} | — | — | — | — |")
        for j, m in MODELS.items():
            try:
                info = model_info(m)
            except urllib.error.HTTPError as e:
                lines.append(f"| {j} | {m} | not found on OpenRouter (HTTP {e.code}) | — | — | — | — |")
                continue
            for e in info["endpoints"]:
                lines.append(f"| {j} | {m} | {e['provider']} | {e['quantization']} | {'yes' if e['logprobs'] else 'no'} | "
                             f"{e['prompt_price'] * 1e6:.2f} | {e['completion_price'] * 1e6:.2f} |")
        out = ROOT / "results" / "judge_redo" / "openrouter_models.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        return
    if not a.judge:
        raise SystemExit("run needs --judge")
    if a.judge in NOT_ON_OPENROUTER:
        raise SystemExit(NOT_ON_OPENROUTER[a.judge])
    info = model_info(MODELS[a.judge])
    quant, logprobs, prices = QUANT, True, None
    for quant, logprobs in ((QUANT, True), ([], True), (QUANT, False), ([], False)):  # most like the cluster first
        prices = prices_for(info, quant, logprobs)
        if prices:
            break
    if prices is None:
        raise SystemExit(f"no provider serves {MODELS[a.judge]}; not run")
    print(f"{a.judge}: providers {'in fp8' if quant else 'of any precision'}, "
          f"{'with probabilities' if logprobs else 'WITHOUT probabilities (answer letter only)'}")
    items, groups = load(a.data, a.pairs)
    guard = Guard(a.data / "openrouter_spend.json")
    if not a.yes:
        todo = 2 * len(groups)
        toks = [sum(tokens(m["content"]) for m in messages(items[p], g[0]["joke"], g[1]["joke"])) for p, g in groups.items()] * 2
        print(f"{a.judge}: up to {todo} calls, estimate ${estimate(toks, *prices):.4f}, spent so far ${guard.total:.4f}. "
              "Nothing sent. Add --yes to run.")
        return
    OpenRouterJudge(a.judge, api_key(), guard, quantizations=quant, logprobs=logprobs).run(items, groups, a.data / f"tryout_{a.judge}.jsonl", prices)
    print(f"done; total OpenRouter spend ${guard.total:.4f}")


if __name__ == "__main__":
    main()
