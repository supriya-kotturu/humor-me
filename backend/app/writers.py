"""The joke writers the operator can pick per show (D-127). The list and its order are the user's call."""
import logging
import os

import httpx

from app import distinct, generate, llm, openings

log = logging.getLogger(__name__)
CHOICES: tuple[tuple[str, str], ...] = (
    ("humor-qwen3-B", "B: trained (SFT, then DPO toward Claude Haiku's picks); won the blind vote, repeats its openers most"),
    ("qwen3:4b-instruct", "A: untrained qwen3 (the base); more varied openers"),
    ("humor-qwen3-C", "C: trained on 120 human-ranked pairs; most varied openers, tied the base on votes"),
)
MODELS = tuple(m for m, _ in CHOICES)
# The writer prompt versions the operator can pick per show (D-129). Order is the user's call; keys must be in generate.PROMPTS.
PROMPT_CHOICES: tuple[tuple[str, str], ...] = (
    ("gen-v5", "v5: one connected bit, each line builds on the last (live since Nov 26)"),
    ("gen-v6", "v6: v5 + show memory: the writer is told how earlier bits opened and what they were about (Exp 43: barely cut repeats with B)"),
    ("gen-v7", "v7: v5 + a forced opening: line 1 must start with a stem drawn for the bit, none repeated in a show (D-130, candidate until Exp 44)"),
    ("gen-v4", "v4: older baseline, lines need not connect"),
)
# How gen-v7's stem is enforced (D-130): in the sampling grammar (Ollama), or only asked for in the prompt and checked.
STEM_MODE_CHOICES: tuple[tuple[str, str], ...] = (
    (openings.GRAMMAR, "grammar: the model cannot write line 1 without the stem"),
    (openings.PROMPT, "prompt: the stem is asked for, a reply without it is rejected"),
)
PROMPT_IDS = tuple(p for p, _ in PROMPT_CHOICES)
HTTP_TIMEOUT_S = 5.0


def enabled() -> bool:
    return (llm.setting("JOKE_SOURCE", "bank") == "llm"
            and (os.environ.get("JOKE_WRITER_PROVIDER") or "gemini") == "ollama")


def default() -> str:
    """An old `.env` still naming bonsai gets B, not a writer the picker does not offer."""
    named = os.environ.get("JOKE_WRITER_MODEL", "")
    return named if named in MODELS else MODELS[0]


def resolve(requested: str | None) -> str:
    if not requested:
        return default()
    if requested not in MODELS:
        raise ValueError(f"unknown writer {requested!r}: expected one of {', '.join(MODELS)}")
    return requested


def default_prompt() -> str:
    """PROMPT_ID when it names an offered version, else gen-v5."""
    return generate.PROMPT_ID if generate.PROMPT_ID in PROMPT_IDS else "gen-v5"


def resolve_prompt(requested: str | None) -> str:
    if not requested:
        return default_prompt()
    if requested not in PROMPT_IDS:
        raise ValueError(f"unknown writer version {requested!r}: expected one of {', '.join(PROMPT_IDS)}")
    return requested


def resolve_stem_mode(requested: str | None) -> str:
    """How gen-v7's stem is enforced; the grammar unless the operator asks for the prompt alone."""
    if not requested:
        return openings.GRAMMAR
    if requested not in openings.STEM_MODES:
        raise ValueError(f"unknown stem mode {requested!r}: expected one of {', '.join(openings.STEM_MODES)}")
    return requested


def resolve_pick(requested: bool | None) -> str:
    """The pick rule for a show: the checkbox when sent, else DISTINCT_PICK."""
    if requested is None:
        return distinct.pick_rule()
    return distinct.DISTINCT if requested else distinct.UNIFORM


def ollama_root() -> str:
    return (os.environ.get("OLLAMA_URL") or llm.OLLAMA_URL).rstrip("/").removesuffix("/v1")


def _post(url: str, body: dict) -> None:
    httpx.post(url, json=body, timeout=HTTP_TIMEOUT_S).raise_for_status()


def listing(http=generate._ollama_json) -> dict:
    """What the picker shows. Never raises: an unreachable Ollama lists every writer as not installed."""
    if not enabled():
        return {"enabled": False, "default": None, "writers": []}
    out: dict = {"enabled": True, "default": default(),
                 "prompts": [{"id": p, "label": label} for p, label in PROMPT_CHOICES], "default_prompt": default_prompt(),
                 "distinct_default": distinct.pick_rule() == distinct.DISTINCT,
                 "stem_modes": [{"id": m, "label": label} for m, label in STEM_MODE_CHOICES], "default_stem_mode": openings.GRAMMAR}
    try:
        tags = http(f"{ollama_root()}/api/tags").get("models") or []
        have = {generate._tagged(n) for m in tags for n in (m.get("name", ""), m.get("model", "")) if n}
        error = None
    except Exception as e:  # noqa: BLE001 - the page must still render
        have, error = set(), f"{type(e).__name__}: {e}"[:120]
    out["writers"] = [{"model": m, "label": label, "installed": generate._tagged(m) in have} for m, label in CHOICES]
    if error:
        out["error"] = error
    return out


def unload_others(keep: str, http=generate._ollama_json, post=_post) -> list[str]:
    """Frees the VRAM of the previous show's writer: Ollama keeps it loaded for 5 minutes, and two writers plus Kokoro
    do not fit 8 GB, so warm-up would refuse (D-97, D-109). Only writers are touched. Judgment call, not measured."""
    root = ollama_root()
    mine = {generate._tagged(m) for m in (*MODELS, llm.OLLAMA_MODEL)} - {generate._tagged(keep)}
    unloaded: list[str] = []
    try:
        loaded = http(f"{root}/api/ps").get("models") or []
    except Exception as e:  # noqa: BLE001
        log.warning("could not list loaded models: %s", e)
        return unloaded
    for m in loaded:
        name = m.get("name") or m.get("model", "")
        if generate._tagged(name) not in mine:
            continue
        try:
            post(f"{root}/api/generate", {"model": name, "keep_alive": 0})
            unloaded.append(name)
        except Exception as e:  # noqa: BLE001
            log.warning("could not unload %s: %s", name, e)
    return unloaded
