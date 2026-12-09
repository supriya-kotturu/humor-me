"""Spending guard for the OpenRouter judge: a hard $5.00 limit over all runs, checked before and after every call.

The running total lives in data/judge_redo/openrouter_spend.json, so it survives restarts. Notices at $1, $2.50 and $4.
Set the same $5 credit limit on the key in OpenRouter's settings as a second safety net.
"""
import json
import math
import pathlib

LIMIT = 5.00
NOTICES = (1.00, 2.50, 4.00)


class CostWarning(SystemExit):
    pass


def warning(amount: float, limit: float = LIMIT) -> str:
    return f"COST WARNING: projected/actual spend ${amount:.2f} exceeds the ${limit:.2f} limit. Stopped. Waiting for the user."


def tokens(text: str) -> int:
    """A safe overestimate of a prompt's tokens: one per 3 characters, plus 20%."""
    return math.ceil(math.ceil(len(text) / 3) * 1.2)


def estimate(prompt_tokens: list[int], prompt_price: float, completion_price: float, out_tokens: int = 1) -> float:
    """Cost of a run: every call's prompt tokens at the prompt price, plus its output tokens at the completion price."""
    return sum(t * prompt_price + out_tokens * completion_price for t in prompt_tokens)


class Guard:
    def __init__(self, path: pathlib.Path, limit: float = LIMIT, out=print):
        self.path, self.limit, self.out = pathlib.Path(path), limit, out
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {"total": 0.0, "calls": 0, "estimated_calls": 0}

    @property
    def total(self) -> float:
        return self.state["total"]

    def check_plan(self, projected: float):
        """Before a run: stop if what is spent plus the run's estimate passes the limit."""
        self.out(f"estimate for this run: ${projected:.4f}; spent so far: ${self.total:.4f}; limit ${self.limit:.2f}")
        if self.total + projected > self.limit:
            self.out(warning(self.total + projected, self.limit))
            raise CostWarning(warning(self.total + projected, self.limit))

    def add(self, cost: float | None, fallback: float):
        """After a call: add its reported cost (or the estimate when the cost is missing), save, warn, stop at the limit."""
        before = self.total
        self.state["total"] = before + (cost if cost is not None else fallback)
        self.state["calls"] += 1
        self.state["estimated_calls"] += cost is None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.state, indent=1))
        for n in NOTICES:
            if before < n <= self.total:
                self.out(f"notice: OpenRouter spend has passed ${n:.2f} (now ${self.total:.4f})")
        if self.total >= self.limit:
            self.out(warning(self.total, self.limit))
            raise CostWarning(warning(self.total, self.limit))
