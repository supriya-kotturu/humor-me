"""Forced opening stems (D-130): the words line 1 of a bit must start with, drawn per show without replacement, and the
checks that keep the writer's two openers ("I was built", "I just") from coming back one clause later. Pure and seeded, so
the logged probability stays exact (invariant 6)."""
import hashlib
import random
import re

SET_ID = "stems-v1"
# One opening move each, written for the robot. No two share their first three words, so two bits can never share a
# three-word opener (the repeat Exp 43 counted).
STEMS = ("Nobody tells you", "So last week", "Can we talk about", "People keep asking me", "Here's what bothers me",
         "My owner", "The worst part of", "Have you ever noticed", "I have a confession", "Every morning")

GRAMMAR = "grammar"  # Ollama only: the stem is enforced while the model samples
PROMPT = "prompt"  # the stem is only asked for in the prompt, then checked in `parse`
STEM_MODES = (GRAMMAR, PROMPT)

HABIT_WORDS = 8  # how far after the stem the habit check looks
# Judgment call, not measured: the characters a grammar-forced opener may use. Letters, digits and the punctuation a
# spoken line needs; curly quotes and dashes are left out because the llama.cpp converter rejects escapes in a class.
OPENER_CLASS = "[a-zA-Z0-9 ,.'?!:;-]"
OPENER_MIN, OPENER_MAX = 10, 220  # a cap of 160 cut an opener mid-word in the first test; the rules say under 30 words

_TOKEN = re.compile(r"[\w']+|[.,;:!?–—-]")
_PUNCT = frozenset(".,;:!?–—-")
# A word before "I just" that makes it the start of a new clause ("and I just", "that I just").
_CLAUSE_WORDS = frozenset({"and", "but", "so", "because", "when", "while", "that", "then", "if", "after", "before", "since"})


def stems_hash() -> str:
    return hashlib.sha256("\n".join(STEMS).encode()).hexdigest()


def opener_pattern(stem: str) -> str:
    """The `pattern` of the grammar-forced opener: the stem, a space, a letter, then a bounded run of allowed
    characters. Never `.*` (the model never closes the string: token repeat limit) and never a backslash inside a class
    (the converter rejects it); the stem's own regex characters are escaped, and a space or apostrophe is not."""
    escaped = re.sub(r"([.^$*+?{}\[\]\\|()])", r"\\\1", stem)
    return f"^{escaped} [a-zA-Z]{OPENER_CLASS}{{{OPENER_MIN},{OPENER_MAX}}}$"


def starts_with(line: str, stem: str) -> bool:
    """Line 1 starts with the stem's words (case-insensitive), ending at a word boundary."""
    line = line.strip()
    return line.lower().startswith(stem.lower()) and not line[len(stem):len(stem) + 1].isalnum()


def habit(line: str, stem: str) -> bool:
    """True when line 1 falls back on the writer's habit within the first HABIT_WORDS words after the stem: "I was
    built" anywhere in them, or "I just" opening a clause, that is as the first words after the stem, after punctuation,
    or after a clause word ("and", "but", "so", "because", "when", "while", "that", "then", "if", "after", "before",
    "since"). "So last week I was built to..." and "So last week, I just..." are habits; "So last week my toaster..." and
    "Nobody tells you what I just did" are not (the second "I just" follows "what", a mid-clause word)."""
    tail = line.strip()
    tail = tail[len(stem):] if starts_with(tail, stem) else tail
    tokens: list[str] = []
    words = 0
    for t in _TOKEN.findall(tail.lower().replace("’", "'")):
        if t not in _PUNCT:
            if words == HABIT_WORDS:
                break
            words += 1
        tokens.append(t)
    if re.search(r"\bi was built\b", " ".join(tokens)):
        return True
    for i in range(len(tokens) - 1):
        if tokens[i] == "i" and tokens[i + 1] == "just" and (i == 0 or tokens[i - 1] in _PUNCT or tokens[i - 1] in _CLAUSE_WORDS):
            return True
    return False


class StemDraw:
    """One per show. A bit's stem is drawn uniformly from the stems this show has not spent, with a generator seeded by
    (show seed, bit), so asking again for the same bit gives the same stem and the K calls of a bit share it. A stem is
    spent only when a thread of its bit is played (`spend`): a guess that is thrown away uses none up. With every stem
    spent (a show of more than len(STEMS) played bits) the draw starts over from all of them. `prob` is what the draw was
    from the pool it saw, 1/len(pool): the propensity that makes off-policy evaluation of later shows possible."""

    def __init__(self, seed: int | None = None, stems: tuple[str, ...] = STEMS):
        self.seed = random.SystemRandom().getrandbits(32) if seed is None else seed
        self.stems = stems
        self._spent: dict[int, str] = {}

    def draw(self, bit: int) -> dict:
        used = set(self._spent.values())
        pool = [s for s in self.stems if s not in used] or list(self.stems)
        return {"stem": random.Random(f"{self.seed}:{bit}").choice(pool), "prob": 1 / len(pool), "set": SET_ID}

    def spend(self, bit: int, drawn: dict) -> None:
        """The bit's thread was played: its stem is spent. A second call for the same bit does nothing."""
        self._spent.setdefault(bit, drawn["stem"])
