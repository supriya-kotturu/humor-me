"""The joke writers the operator can pick per show (D-127). The list and its order are the user's call."""
import logging
import os

import httpx

from app import distinct, generate, llm

log = logging.getLogger(__name__)
CHOICES: tuple[tuple[str, str], ...] = (  # B first (the default) until D-142's vote; the rest in Exp 50's Opus ranking (D-141)
    ("humor-qwen3-B", "B: trained to be funnier (recommended); won the audience vote, but repeats itself more"),
    ("humor-qwen3-S2-with-one-epoch-then-DPO", "S2-with-one-epoch-then-DPO: S2e1 then trained to be funnier, 2 rounds; tied with B as Opus's top pick (Exp 50)"),
    ("humor-qwen3-S2", "S2: trained on varied topics instead of robot bits (2 rounds of training)"),
    ("humor-qwen3-S2e4", "S2, 4 rounds: over-trained test version; repeats openers the most"),
    ("qwen3:4b-instruct", "A: the untrained base model; more variety"),
    ("humor-qwen3-C", "C: trained on people's rankings; most variety, as funny as A"),
    ("humor-qwen3-S", "S: B's first training step only (trained on robot-heavy bits), before the funnier-than training"),
    ("humor-qwen3-S2e1", "S2e1: S2 stopped after 1 round, before it starts memorising"),
)
MODELS = tuple(m for m, _ in CHOICES)
# The writer prompt versions the operator can pick per show (D-129). Order is the user's call; keys must be in generate.PROMPTS.
PROMPT_CHOICES: tuple[tuple[str, str], ...] = (
    ("gen-v5", "Standard: each line builds on the last"),
    ("gen-v6", "With memory: also told what earlier bits were about"),
    ("gen-v4", "Older: lines don't have to connect"),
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
                 "distinct_default": distinct.pick_rule() == distinct.DISTINCT}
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
