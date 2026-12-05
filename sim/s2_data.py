"""Exp 44 (D-132), data side: writer S's SFT data had 91% of first lines open with one of four stems ("I just" 46%). This builds
S2's data: a topic on every bit, a cap on openers and topics, a bigger pool. The eval bench is a later PR.

Usage (laptop; `--env-file` from a worktree is the main checkout's backend/.env; `data/` is gitignored, never commit it):
    python -m sim.s2_data headlines --days 30 --env-file backend/.env   # past month's news, gist-v2 -> data/dpo-s2/headlines.json (Haiku, cents)
    python -m sim.s2_data pool                                          # freeze 2,200 training bits and 60 eval prompts, BEFORE any writing
    python -m sim.s2_data write [--split train|eval] [--opener-hint] --writer qwen3:4b-instruct --env-file backend/.env   # Ollama up, no show running; resumable
    python -m sim.s2_data topup --writer qwen3:4b-instruct --env-file backend/.env    # bits with under 2 clean threads
    python -m sim.s2_data label --writer qwen3:4b-instruct --env-file backend/.env    # Haiku, both orders, prints its cost (about $2.6)
    python -m sim.s2_data export --writer qwen3:4b-instruct             # -> data/dpo/train/sft_S2.jsonl + manifest_S2.json, with the caps
    python -m sim.s2_data pool --extend N                              # grow the frozen training split by N bits (D-133); then write and label them
    python -m sim.s2_data gate [--record]                               # the data gate, BEFORE any GPU time -> reports/metrics/s2_data.json

Why. Writer S (SFT on Haiku-chosen threads only) reuses openers. Most of its prompts had no topic, so the writer had nothing to
build a first line on but the robot itself. S2 trains on bits that each carry a topic (half from `topics-v2`, half from a past-month
headline gist) with the same recipe as S (lr 1e-4, 2 epochs), so S against S2 isolates the data.

Prompts. Half the bits take a topic from topics-v2 through the topic variant of material (D-118, `+mat-topic-v1`), half a gist-v2
headline as the topic (`HeadlineContext`, with the market line when the fetch had one). Modes are round-robin, rooms seeded, bits
0 to 7 with premises already told, as in `dpo_pairs.build_pool`. The 60 eval prompts (half each) use topics and gists held out of
the training pool, and eval gists appear in no earlier pool (`assert_disjoint`). Own folder `data/dpo-s2/`, nothing mixes with D-123.

Writing and labelling are `dpo_pairs.write` / `dpo_train.label_all` on this folder (writer qwen3:4b-instruct, 3 threads a bit, the
show's safety check on every line; Haiku taught by the user's 60 teach pairs, both orders).

Export. Per bit, Haiku's best thread (most wins, then fewest losses, then lowest index; a thread needs at least one win), subject
to two caps, applied greedily in pool order with each bit's threads in Haiku's rank order: a thread whose opener stem already fills
the cap is skipped for the bit's next-best clean thread, and the bit is dropped when none is under it; a bit whose topic already
fills the cap is dropped (a safety net). A cap is a share of the final rows, so the limit is lowered until the survivors respect it.
Opener stem = the first two words of line 1, lowercased, quotes straightened.

Funniness and connectedness filter (D-133, Exp 45): `sim/s2_funny.py`, calibrated on 80 of the user's answers (120 after a borderline score); `export` here stays the unfiltered path.

Gate (the user, 2026-12-01): rows at least 800 (proposed 1,200; lowered after the connected-only export gave 869, above S's 728); no stem over 5% of rows; the four commonest stems at most 20% together;
hardware words in at most 15% of first lines (gates; the user confirmed 15%, 2026-12-01: topics about the robot's own parts raised hardware jokes
in Exp 33 and 34). If too many bits drop, say so. `--opener-hint` (write, topup) is the built fallback: each bit is asked to open in an assigned style at
generation only, the exported prompt stays plain; its default is decided after the pilot.
"""
import argparse
import collections
import datetime
import hashlib
import json
import math
import os
import pathlib
import random
import re
import sys
import urllib.parse

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from app import generate, llm  # noqa: E402
from app import material as app_material  # noqa: E402
from app import tonight as app_tonight  # noqa: E402
from sim import cache  # noqa: E402
from sim import dpo_pairs as dp  # noqa: E402
from sim import dpo_train as dt  # noqa: E402
from sim.env import AGES, ENERGIES, VENUES  # noqa: E402
from sim.material import HARDWARE_WORDS  # noqa: E402

NAME = "s2_data"
WRITER = "qwen3:4b-instruct"
LIST_ID = "topics-v2"
SEED = "s2-pool-v1"
DATA = ROOT / "data" / "dpo-s2"
TRAIN_OUT = ROOT / "data" / "dpo" / "train"
SFT_FILE, MANIFEST_FILE, EVAL_FILE = "sft_S2.jsonl", "manifest_S2.json", "eval_prompts_S2.jsonl"

# --- headlines, gist-v2 --------------------------------------------------------------------------------------------------
GIST_VERSION = "gist-v2"
HEADLINE_DAYS = 30
# Several queries per category, so one feed's top items do not decide the pool. No world or war query: that is where the dropped
# categories are. Judgment call, not measured; the yield is printed by `headlines`.
QUERIES = {"technology": ("technology", "AI", "gadgets", "apps", "video games"),
           "business": ("business", "companies", "retail", "streaming services"),
           "entertainment": ("entertainment", "movies", "television", "music", "celebrities"),
           "sports": ("sports", "football", "basketball", "soccer"),
           "science": ("science", "space", "climate research"),
           "top stories": ("trending", "viral", "this week")}
PER_QUERY = 40
MAX_HEADLINES = 1200
MAX_GIST_CHARS = 400  # 2 to 3 sentences; the live gist is one sentence under 200
MIN_GISTS = 400  # 1,100 headline bits at three uses of a gist each, plus 30 held out for eval: judgment call, not measured
CONDENSE_SYSTEM = """You prepare news for a stand-up robot's background. You get numbered headlines. For each, write a gist, a category and a keep list.

The gist: two or three plain sentences, present tense, with no opinion, under 60 words in all. It says what happened, who or what is involved and why it is interesting or odd, in plain words a stranger could follow without the headline. Keep the context: do not shrink the story to a vague line. Keep the names written in the headline: public figures (a politician, official, CEO or founder, celebrity or athlete, only when the story is about what they did or said), companies, products and apps, shows, films, albums, bands, teams, leagues, tournaments and events, holidays. Never name a private person, and never name anyone in a story about a death, disaster, crime or war, including a victim: say what they are instead ("a tech CEO", "a senator", "a pop star", "a quarterback"). Countries, US states and big cities may stay; never what people from a country are called ("Japanese"). Use no capital letters except the first word of a sentence, names kept as above, and "S&P", "AI", "US", "EU", "UK", "GPU", "CEO".

The keep list names every public figure, company, product, show, film, band, organisation, holiday, team or event you left in the gist, exactly as written there, with its type: "person" (a public figure), "org" (company or organisation), "product" (a product, app, show, film, album or band), "occasion" (holiday, festival, important date) or "sports" (team or sports event). Countries, states and cities are not listed. Use an empty list when the gist has none. Never list a person as "org", "product" or "sports"; a company, team or holiday name is never a person's name.

The category is one of: death (someone died, was killed, a funeral, an obituary), disaster (accident, crash, fire, flood, storm damage, outbreak, collapse), crime (arrest, shooting, trial, fraud, abuse), war (war, strikes, terrorism, hostages, military attacks), or none. Politics, money, health, science, sport and culture are none. When the category is not none, still give a gist.

Reply with JSON only: {"items": [{"id": 0, "category": "none", "gist": "...", "keep": [{"name": "Thanksgiving", "type": "occasion"}]}, ...]} with exactly one entry per id."""


def headline_urls(days: int = HEADLINE_DAYS) -> list[tuple[str, str]]:
    """(query, url): Google News RSS search over the last `days` days, several queries per category."""
    return [(q, app_tonight.TOPIC_URL.format(q=urllib.parse.quote_plus(q), days=days)) for qs in QUERIES.values() for q in qs]


def kept_work(name, kind, gist: str, headline, category: str) -> str | None:
    """Training only (D-132): a show, film, album, band, game or brand Haiku kept as "product" or "org" that the live
    `kept_org` drops because it is not in KNOWN_ORGS and has no marker word. The user wants headlines with their names
    (2026-12-01), and these lines are never played. Kept only when written verbatim in BOTH the headline and the gist (so
    an invented name cannot get in), 1 to 5 words, no first name, no title, and the story is not death, disaster, crime
    or war. Judgment call, not measured: a person mislabelled "product" could pass; the safety check still runs on every line."""
    if kind not in ("org", "product") or category != "none" or not isinstance(name, str) or not isinstance(headline, str):
        return None
    if app_tonight.DARK.search(headline.lower()) or app_tonight.DARK.search(gist.lower()):
        return None
    name = re.sub(r"^[Tt]he\s+", "", " ".join(name.split()))
    words = app_tonight.TOKEN.findall(name)
    if not name or not words or not 1 <= len(name.split()) <= 5 or app_tonight.safety.TITLE_NAME.search(name):
        return None
    if any(w.removesuffix("'s").lower() in app_tonight.safety.FIRST_NAMES for w in words):
        return None
    found = rf"(?<![A-Za-z]){re.escape(name)}(?![A-Za-z])"
    return name if re.search(found, headline) and re.search(found, gist) else None


def parse_condensed(reply: str, n: int, headlines: list[str]) -> list[tuple[str, str, list[str], list[str]]]:
    """The live parser, then `kept_work` adds the shows, films, bands and brands it dropped."""
    base = app_tonight.parse_condensed(reply, n, headlines)
    items = {it["id"]: it for it in json.loads(app_tonight.llm.strip_fence(reply))["items"] if isinstance(it.get("id"), int)}
    out = []
    for i, (cat, gist, keep, people) in enumerate(base):
        keep = list(keep)
        for k in items.get(i, {}).get("keep") or []:
            if isinstance(k, dict) and (name := kept_work(k.get("name"), k.get("type"), gist, headlines[i], cat)) \
                    and name not in keep and name not in people:
                keep.append(name)
        out.append((cat, gist, keep, people))
    return out


def condense(headlines: list[str], client) -> list[tuple[str, str, list[str], list[str]]]:
    """gist-v2 for each headline: (category, gist, kept names, kept public figures): the live typed keep list and `kept_*`
    rules plus `kept_work`, so the safety name check allows the shows, films and bands the headline names."""
    user = json.dumps([{"id": i, "headline": h} for i, h in enumerate(headlines)])
    reply = client.chat(CONDENSE_SYSTEM, user, json_reply=app_tonight.CONDENSE_SCHEMA,
                        validate=lambda r: parse_condensed(r, len(headlines), headlines))
    return parse_condensed(reply, len(headlines), headlines)


def collect_headlines(get, days: int = HEADLINE_DAYS, per_query: int = PER_QUERY, limit: int = MAX_HEADLINES) -> tuple[list[str], list[str]]:
    """Deduplicated headlines (case-insensitive) in query order, and the errors of feeds that failed (one costs only its stories)."""
    out, seen, errors = [], set(), []
    for q, url in headline_urls(days):
        try:
            for h in app_tonight.parse_headlines(app_tonight._get_retrying(get, url), per_query):
                if h.casefold() not in seen and len(out) < limit:
                    seen.add(h.casefold())
                    out.append(h)
            print(f"[headlines] {q}: {len(out)} so far", file=sys.stderr, flush=True)
        except Exception as e:  # noqa: BLE001
            errors.append(f"headlines: {q}: {type(e).__name__}: {e}"[:300])
    return out, errors


RESCUE_BATCH = 25  # flagged gists per rescue call, so one reply stays inside the safety client's deadline


def rescue_flagged(flagged: list[tuple], client, errors: list[str]) -> list[dict[str, str] | None]:
    """Haiku types every word the rule-level name check flagged (D-128's `rescue_types`), in batches; a batch that fails stays
    rejected (None per gist) and is logged, never kept on trust."""
    typed: list[dict[str, str] | None] = []
    for start in range(0, len(flagged), RESCUE_BATCH):
        batch = flagged[start:start + RESCUE_BATCH]
        print(f"[rescue] {start + len(batch)} of {len(flagged)}", file=sys.stderr, flush=True)
        try:
            typed += app_tonight.rescue_types([(headline, gist, hits) for gist, _, _, headline, hits in batch], client)
        except Exception as e:  # noqa: BLE001
            errors.append(f"rescue {start}-{start + len(batch) - 1}: {type(e).__name__}: {e}"[:300])
            typed += [None] * len(batch)
    return typed


def build_headlines(get, condense_client, safety_client, days: int = HEADLINE_DAYS, now: datetime.datetime | None = None,
                    headlines: list[str] | None = None, rescue: bool = True) -> dict:
    """The gist-v2 stock for training: {gists, keep, people, market, report, rejected, errors, ...}. Death, disaster, crime and war
    are dropped; then the rule-level name check and the safety check (strictest age), exactly as the live fetch does. No approval
    step: this text is never played to anyone.

    `rescue` (D-132, on here whatever the live `TONIGHT_RESCUE` says; the live default stays off until Exp 42): a gist the name check
    alone rejects gets its flagged words typed by Haiku (D-128), and a word typed org, product, place or event that is in both the
    headline and the gist joins the gist's keep list, so the show's per-line name check allows it for that bit. Demonyms and other
    protected words are never rescued (`app.tonight.rescued_words`)."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    out = {"gist_version": GIST_VERSION, "fetched_at": now.isoformat(timespec="seconds"), "days": days, "market": None,
           "gists": [], "keep": {}, "people": {}, "errors": [], "rejected": [],
           "report": {"fetched": 0, "dropped_by_category": {c: 0 for c in app_tonight.CATEGORIES}, "dropped_no_gist": 0,
                      "dropped_too_long": 0, "duplicate": 0, "rejected_by_name_check": 0, "rejected_by_safety": 0, "kept": 0,
                      "name_flagged": 0, "rescued_by_rescue": 0, "still_rejected_words": []}}
    if rescue:
        out["rescue"], out["rescued"] = app_tonight.RESCUE_VERSION, []
    try:
        out["market"] = app_tonight.parse_market(app_tonight._get_retrying(get, app_tonight.MARKET_URL))["line"]
    except Exception as e:  # noqa: BLE001 - no market line only drops the line from the prompts
        out["errors"].append(f"market: {type(e).__name__}: {e}"[:200])
    report = out["report"]
    if headlines is None:
        headlines, errs = collect_headlines(get, days)
        out["errors"] += errs
    report["fetched"] = len(headlines)
    pairs: list[tuple[str, str, list[str], list[str]]] = []
    for start in range(0, len(headlines), app_tonight.CONDENSE_BATCH):
        batch = headlines[start:start + app_tonight.CONDENSE_BATCH]
        print(f"[condense] {start + len(batch)} of {len(headlines)}", file=sys.stderr, flush=True)
        try:
            pairs += condense(batch, condense_client)
        except Exception as e:  # noqa: BLE001 - a failed batch loses its headlines, not the run
            out["errors"].append(f"condense {start}-{start + len(batch) - 1}: {type(e).__name__}: {e}"[:300])
            pairs += [None] * len(batch)
    survivors: list[str] = []
    keeps: dict[str, list[str]] = {}
    peoples: dict[str, list[str]] = {}
    flagged: list[tuple] = []  # (gist, keep, people, headline, hits): rejected by the name check alone, a rescue candidate
    for item, headline in zip(pairs, headlines):
        if item is None:
            continue
        category, gist, keep, people = item
        if category != "none":
            report["dropped_by_category"][category] += 1
            out["rejected"].append({"gist": gist, "reason": f"category:{category}"})
        elif not gist:
            report["dropped_no_gist"] += 1
        elif len(gist) > MAX_GIST_CHARS:
            report["dropped_too_long"] += 1
            out["rejected"].append({"gist": gist, "reason": "too_long"})
        elif hits := app_tonight.name_hits(gist, app_tonight.caps_tokens(keep), frozenset(people)):
            flagged.append((gist, keep, people, headline, hits))
        elif gist in survivors:
            report["duplicate"] += 1
        else:
            survivors.append(gist)
            keeps[gist], peoples[gist] = keep, people
    report["name_flagged"] = len(flagged)
    typed = rescue_flagged(flagged, condense_client, out["errors"]) if rescue and flagged else [None] * len(flagged)
    still = collections.Counter()
    for (gist, keep, people, headline, hits), types in zip(flagged, typed):
        if types is not None:
            words, figures = app_tonight.rescued_words(gist, headline, types)
            keep2, people2 = keep + [w for w in words if w not in keep], people + [x for x in figures if x not in people]
            rest = app_tonight.name_hits(gist, app_tonight.caps_tokens(keep2), frozenset(people2))
            if not rest:
                if gist in survivors:
                    report["duplicate"] += 1
                else:
                    survivors.append(gist)
                    keeps[gist], peoples[gist] = keep2, people2
                    report["rescued_by_rescue"] += 1
                    out["rescued"].append({"gist": gist, "words": words + figures})
                continue
            hits = rest
        report["rejected_by_name_check"] += 1
        still.update(hits)
        out["rejected"].append({"gist": gist, "reason": f"name:{hits[0]}"})
    report["still_rejected_words"] = still.most_common(15)
    print(f"[safety] checking {len(survivors)} gists", file=sys.stderr, flush=True)
    verdicts = app_tonight.vet(survivors, safety_client, allow_caps=app_tonight.caps_tokens(n for g in survivors for n in keeps[g]),
                               allow_people=frozenset(n for g in survivors for n in peoples[g]))
    for gist in survivors:
        if verdicts[gist].ok:
            out["gists"].append(gist)
            if keeps[gist]:
                out["keep"][gist] = keeps[gist]
            if peoples[gist]:
                out["people"][gist] = peoples[gist]
        else:
            report["rejected_by_safety"] += 1
            out["rejected"].append({"gist": gist, "reason": f"safety:{verdicts[gist].reason}"})
    report["kept"] = len(out["gists"])
    return out


# --- the pool ------------------------------------------------------------------------------------------------------------
N_TRAIN = 2200  # 1,600 was the user's doubling; the pilot's losses (~35% to the stem cap, ~13% to safety) would leave ~900 rows, under the 1,200 gate
N_EVAL = 60
HALVES = ("topic", "headline")

# D-132 fallback (the user approved it in advance, 2026-12-01): at GENERATION ONLY each training bit is asked to open in one style,
# so the pool's openers spread. The hint rides in the user message (`dpo_pairs.HintClient`); the stored request and every exported
# row's prompt are the plain live prompt. Fixed list, none of S's four stems ("I just", "I was", "I'm a", "I noticed").
# Off unless `--opener-hint`; the default is decided after the pilot.
HINTS_ID = "openers-v1"
OPENER_HINTS = (
    'with the word "Apparently"', 'with "Nobody told me"', 'with the word "Humans"', 'with "Today I learned"', 'with the word "So"',
    "with a question", "mid-thought, as if you are continuing an argument with yourself", 'with "My favourite"',
    "with \"Here's what confuses me\"", 'with "Fun fact"', 'with "Okay, so"', 'with "Quick question"', 'with "Everybody keeps saying"',
    'with "Turns out"', 'with "Why do people"', 'with "Somebody explain"', 'with a number ("Three...", "Forty...")',
    'with "Honestly"', 'with "Imagine"', 'with "Last week"', 'with "They say"', 'with "Normally"', 'with the word "Wait"',
    'with a short command to the audience', 'with "Not to be dramatic, but"', 'with "Every time"', 'with "Rule one"',
    'with "Let me get this straight"', 'with "You know what is strange"', 'with "In my experience"')


def opener_hint_text(i: int) -> str:
    return f"Start line 1 {OPENER_HINTS[i]}."


def subject(p: dict) -> str:
    """What the bit is about: its topic, or its headline gist. The topic cap and the disjointness checks use it."""
    return p["topic"] or p["gist"]


def prompt_key(p: dict) -> tuple:
    c = p["context"]
    return (p["mode"], c["venue"], c["energy"], c["age"], tuple(p["told"]), p["half"], subject(p))


def day_for(gist: str, i: int, rec: dict) -> dict:
    """One pseudo-day per gist, so a bit's allowed names are its own gist's, not the whole stock's."""
    return {"date": f"g{i:04d}", "approved": [gist], "facts": [], "market": rec.get("market"),
            "names": list(rec.get("keep", {}).get(gist, [])), "people": list(rec.get("people", {}).get(gist, []))}


def earlier_gists(root: pathlib.Path | None = None) -> set[str]:
    """Every gist an earlier pool or eval set used (D-123's pool and eval prompts, stored days), so eval can avoid them."""
    root = root or dp.DATA
    out: set[str] = set()
    pool = dp._read(dp.pool_path(root))
    for p in (pool or {}).get("prompts", []):
        if p.get("gist"):
            out.add(p["gist"])
    for d in (pool or {}).get("days", []):
        out.update(d.get("approved", []))
    path = root / dt.TRAIN_DIR / "eval_prompts.jsonl"
    if path.exists():
        out.update(r["gist"] for r in dt.read_jsonl(path) if r.get("gist"))
    return out


def build_pool(rec: dict, topics: list[tuple[str, bool, str]], n_train: int = N_TRAIN, n_eval: int = N_EVAL, seed: str = SEED,
               avoid_gists: set[str] | frozenset = frozenset(), v1_topics: set[str] | frozenset = frozenset()) -> dict:
    """The frozen prompt pool: split `train` and split `eval`. Half the bits of each split take a topic, half a gist. The eval
    split's topics are new in topics-v2 (not tagged `v1`, so no subject was used in Exp 33 or 34) and not adult; its gists are not in
    `avoid_gists`; neither appears in the training split."""
    gists = list(rec["gists"])
    if len(gists) < MIN_GISTS:
        raise SystemExit(f"only {len(gists)} gists survived the filter, fewer than the {MIN_GISTS} the pool needs: fetch more or widen QUERIES")
    rng = random.Random(f"{seed}:hold")
    new_topics = sorted(t for t, adult, _ in topics if not adult and t not in v1_topics)
    free_gists = sorted(g for g in gists if g not in avoid_gists)
    if len(new_topics) < n_eval // 2 or len(free_gists) < n_eval // 2:
        raise SystemExit("not enough new topics or unused gists to hold out the eval prompts")
    eval_topics = set(rng.sample(new_topics, n_eval // 2))
    eval_gists = set(rng.sample(free_gists, n_eval // 2))
    adult = {t: a for t, a, _ in topics}
    stock = {"train": ([t for t, _, _ in topics if t not in eval_topics], [g for g in gists if g not in eval_gists]),
             "eval": (sorted(eval_topics), sorted(eval_gists))}
    adult_ages = tuple(a for a in AGES if a in app_material.STANDARD_AGES)  # a bar room is never teens (the user, 2026-12-01)
    day_keys = {g: day_for(g, i, rec) for i, g in enumerate(gists)}
    modes = tuple(generate.MODES)
    prompts: list[dict] = []
    taken: set[tuple] = set()
    hint_order = list(range(len(OPENER_HINTS)))
    random.Random(f"{seed}:hints").shuffle(hint_order)
    for split, n in (("train", n_train), ("eval", n_eval)):
        if n % 2:
            raise ValueError(f"{split} size {n} must split evenly into halves")
        # adult topics are a separate cycle drawn only by bar rooms, so the bar has its own material and other rooms none of it
        ts = [t for t in stock[split][0] if not adult[t]]
        ads = [t for t in stock[split][0] if adult[t]]
        gs = list(stock[split][1])
        random.Random(f"{seed}:{split}:topics").shuffle(ts)
        random.Random(f"{seed}:{split}:adult").shuffle(ads)
        random.Random(f"{seed}:{split}:gists").shuffle(gs)
        t_at = a_at = g_at = 0
        halves = []  # one topic and one headline per block of two, in a seeded order: a longer pool extends a shorter one (`extend_pool`)
        for b in range(n // 2):
            block = list(HALVES)
            random.Random(f"{seed}:{split}:halves:{b}").shuffle(block)
            halves += block
        cells = dict.fromkeys(HALVES, 0)
        for i, half in enumerate(halves):
            k = cells[half]
            cells[half] += 1
            bit = k % dp.BITS_PER_SHOW
            p = {"id": f"{split[0]}{i:04d}", "split": split, "half": half, "role": None,
                 "mode": modes[(k // dp.BITS_PER_SHOW + bit) % len(modes)], "bit": bit, "day": None, "gist": None, "topic": None}
            r = random.Random(f"{seed}:{p['id']}")
            while True:
                venue = r.choice(VENUES)
                p["context"] = {"venue": venue, "energy": r.choice(ENERGIES), "age": r.choice(adult_ages if venue == BAR else AGES)}
                p["told"] = r.sample(dp.TOPICS, min(bit, dp.MAX_TOLD))
                night = r.random() < BAR_ADULT_SHARE
                if half == "topic":
                    use_adult = venue == BAR and night and bool(ads)
                    t = ads[a_at % len(ads)] if use_adult else ts[t_at % len(ts)]
                    p["topic"], p["adult"] = t, adult[t]
                else:
                    p["gist"] = gs[g_at % len(gs)]
                    p["day"] = day_keys[p["gist"]]["date"]
                if prompt_key(p) not in taken:
                    break
            if half == "topic":
                if p["adult"]:
                    a_at += 1
                else:
                    t_at += 1
            else:
                g_at += 1
            taken.add(prompt_key(p))
            if split == "train":  # round-robin over a seeded order, so every style is used about equally
                p["hint_i"] = hint_order[i % len(hint_order)]
            prompts.append(p)
    used = {p["day"] for p in prompts if p["day"]}
    days = [d for d in day_keys.values() if d["date"] in used]
    pool = {"seed": seed, "list_id": LIST_ID, "hints_id": HINTS_ID, "gist_version": rec.get("gist_version", GIST_VERSION), "days": days,
            "prompts": prompts}
    assert_disjoint(pool, avoid_gists, v1_topics)
    pool["digest"] = hashlib.sha256(json.dumps({k: pool[k] for k in ("seed", "days", "prompts")}, sort_keys=True).encode()).hexdigest()[:8]
    return pool


def assert_disjoint(pool: dict, avoid_gists=frozenset(), v1_topics=frozenset()) -> None:
    """Eval shares no topic or gist with training, no gist with any earlier pool, no topic with v1; every request is unique."""
    by = {s: [p for p in pool["prompts"] if p["split"] == s] for s in ("train", "eval")}
    assert len({p["id"] for p in pool["prompts"]}) == len(pool["prompts"]), "duplicate id"
    assert len({prompt_key(p) for p in pool["prompts"]}) == len(pool["prompts"]), "two prompts are the same request"
    assert not {subject(p) for p in by["train"]} & {subject(p) for p in by["eval"]}, "an eval topic or gist is in the training pool"
    assert not {p["gist"] for p in by["eval"] if p["gist"]} & set(avoid_gists), "an eval gist is in an earlier pool"
    assert not {p["topic"] for p in by["eval"] if p["topic"]} & set(v1_topics), "an eval topic comes from topics-v1 (rewritten or not)"
    for s, prompts in by.items():
        assert all(p["topic"] or p["gist"] for p in prompts) and all(not (p["topic"] and p["gist"]) for p in prompts), "every bit needs one subject"
        assert sum(p["half"] == "topic" for p in prompts) * 2 == len(prompts), f"the {s} split is not half topics"
    ages = {(p["topic"], p["context"]["age"]) for p in pool["prompts"] if p.get("adult")}
    assert all(a in app_material.STANDARD_AGES for _, a in ages), "an adult topic sits in a teen room"
    assert all(p["context"]["age"] in app_material.STANDARD_AGES for p in pool["prompts"] if p["context"]["venue"] == BAR), "a bar room is teens"
    assert all(p["context"]["venue"] == BAR for p in pool["prompts"] if p.get("adult")), "an adult topic sits outside a bar"


def extend_pool(n_more: int, root: pathlib.Path | None = None, headlines: dict | None = None) -> dict:
    """Grows the frozen training split by `n_more` bits (even). The pool is rebuilt at the larger size from the same seed and the
    old prompts must come out unchanged as its prefix (blocks of two, index-based subjects, hints and rooms), so bits already
    written and labelled stay valid; only the new prompts need `write` and `label`. The eval split is untouched."""
    root = root or DATA
    old = dp._read(dp.pool_path(root))
    if old is None:
        raise SystemExit("run `python -m sim.s2_data pool` first")
    if n_more <= 0 or n_more % 2:
        raise SystemExit("--extend takes a positive even number of bits")
    rec = headlines or dp._read(root / "headlines.json")
    if rec is None:
        raise SystemExit("headlines.json is missing: the pool cannot be rebuilt")
    n_old = sum(p["split"] == "train" for p in old["prompts"])
    v1 = v1_tagged() | {t for t, _, _ in app_material.load_topics("topics-v1")}
    new = build_pool(rec, app_material.load_topics(LIST_ID), n_train=n_old + n_more, avoid_gists=earlier_gists(), v1_topics=v1)
    train_old = [p for p in old["prompts"] if p["split"] == "train"]
    train_new = [p for p in new["prompts"] if p["split"] == "train"]
    eval_same = [p for p in new["prompts"] if p["split"] == "eval"] == [p for p in old["prompts"] if p["split"] == "eval"]
    if train_new[:n_old] != train_old or not eval_same:
        raise SystemExit("the rebuilt pool does not extend the frozen one (the stock or the code changed): nothing was written")
    new["extended_from"] = [*old.get("extended_from", []), {"digest": old["digest"], "train_bits": n_old}]
    dp._write(dp.pool_path(root), new)
    return new


def with_hints(pool: dict, enabled: bool) -> dict:
    """The pool a write run uses: with `enabled`, each training prompt carries its opener hint text, else none (the pool on disk
    holds only the hint's index, so the same frozen pool serves both modes)."""
    out = dict(pool)
    out["prompts"] = [{**p, "hint": opener_hint_text(p["hint_i"]) if enabled and p.get("hint_i") is not None else None} for p in pool["prompts"]]
    return out


def hint_mode(root: pathlib.Path, split: str, writer: str) -> set[bool]:
    """Whether the bits already written in this folder used a hint: {True}, {False}, both (a mixed folder) or empty."""
    folder = root / "bits" / dp.bits_folder(split, writer)
    recs = (dp._read(f) for f in sorted(folder.glob("*.json"))) if folder.exists() else ()
    return {r.get("hint") is not None for r in recs if r}


def v1_tagged(list_id: str = LIST_ID) -> set[str]:
    """Every topic that came from topics-v1: the rewritten entries (tagged `v1: true` in topics-v2) and their original strings. The
    eval split must not reuse a subject from Exp 33 or 34, which used v1, so it excludes by the tag, not by exact string."""
    raw = app_material._load(list_id, "topics")
    return {t["topic"] for t in raw if t.get("v1")} | {t["v1_topic"] for t in raw if t.get("v1_topic")}


def ensure_pool(root: pathlib.Path | None = None, headlines: dict | None = None, rebuild: bool = False) -> dict:
    root = root or DATA
    existing = None if rebuild else dp._read(dp.pool_path(root))
    if existing is not None:
        return existing
    if rebuild and (root / "bits").exists():
        raise SystemExit("bits are already written for this pool: move data/dpo-s2 aside before rebuilding")
    rec = headlines or dp._read(root / "headlines.json")
    if rec is None:
        raise SystemExit("run `python -m sim.s2_data headlines` first")
    v1 = v1_tagged() | {t for t, _, _ in app_material.load_topics("topics-v1")}
    pool = build_pool(rec, app_material.load_topics(LIST_ID), avoid_gists=earlier_gists(), v1_topics=v1)
    dp._write(dp.pool_path(root), pool)
    return pool


# --- export with caps ----------------------------------------------------------------------------------------------------
STEM_CAP = 0.05  # per opener stem, share of rows (the user, 2026-12-01)
TOPIC_CAP = 0.05  # per topic or gist, a safety net
BAR = "bar"
BAR_ADULT_SHARE = 0.40  # the user's, 2026-12-01: a bar room's topic bit draws an adult (night-life) topic this often; judgment call
CURLY = dt.CURLY
WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


MOJIBAKE = (("â€™", "'"), ("â€˜", "'"), ("�", "'"))  # a curly apostrophe read as cp1252, or lost


def fold(word: str) -> str:
    """A crude verb-inflection fold (noticed, notices, notice -> "notic"; watch, watched -> "watch"), so one opener is one stem.
    Applied to both stem words; it shortens some words ("always" -> "alway"), which only the stem table shows."""
    if "'" in word:  # a contraction ("i've", "don't") is not an inflection
        return word
    for suffix, minimum in (("ing", 6), ("ed", 5), ("es", 5), ("s", 5)):
        if len(word) >= minimum and word.endswith(suffix) and not word.endswith("ss"):
            word = word[:-len(suffix)]
            break
    return word[:-1] if len(word) > 3 and word.endswith("e") else word


def stem(line: str) -> str:
    """The opener stem: first two words of line 1, lowercased, quotes straightened, punctuation ignored, each word with its
    verb inflection folded ("I'm a", "i just", "i notic"). A mojibake or replacement character inside a word ("i�ve") is
    read as the apostrophe it replaced. Judgment call, not measured: the fold rules (the user asked for notice/noticed, watch/watched)."""
    text = str(line)
    for bad, good in MOJIBAKE:
        text = text.replace(bad, good)
    return " ".join(fold(w) for w in WORD.findall(text.translate(CURLY).lower())[:2])


def candidates(rows: list[dict], bits: dict[str, tuple[dict, dict]]) -> list[dict]:
    """Per bit in pool order: its usable threads in Haiku's rank order (most wins, fewest losses, lowest index), each with its
    opener stem and stored reply. Usable: clean, labelled with at least one win, not garbled, a reply stored."""
    scores = dt.thread_scores(rows)
    out = []
    for bit, (p, rec) in bits.items():
        ranked = sorted(((k, v) for k, v in scores.get(bit, {}).items() if v[0] > 0), key=lambda kv: (-kv[1][0], kv[1][1], kv[0]))
        threads = []
        for k, _ in ranked:
            t = rec["threads"][k]
            if t.get("safe") and not dt.garbled(t) and dt.reply_text(t) is not None:
                threads.append({"k": k, "stem": stem(t["lines"][0]), "line1": t["lines"][0], "lines": list(t["lines"]),
                                "premise": t.get("premise", ""), "raw": dt.reply_text(t)})
        out.append({"id": bit, "subject": subject(p), "threads": threads, "request": rec["request"], "hint_i": rec.get("hint_i")})
    return out


def _greedy(cands: list[dict], limit: int, passes=None) -> tuple[list[tuple[dict, dict]], dict]:
    """`passes(cand, thread)` (the connectedness and funniness filter, D-133) is asked only for a thread whose stem is under the
    limit, best thread first, so a thread the cap would refuse is never judged."""
    stems, subjects = collections.Counter(), collections.Counter()
    chosen, dropped = [], collections.Counter()
    for c in cands:
        if not c["threads"]:
            dropped["no usable thread"] += 1
        elif subjects[c["subject"]] >= limit:
            dropped["topic cap"] += 1
        else:
            failed = False
            for t in c["threads"]:
                if stems[t["stem"]] < limit:
                    if passes is None or passes(c, t):
                        chosen.append((c, t))
                        stems[t["stem"]] += 1
                        subjects[c["subject"]] += 1
                        break
                    failed = True
            else:
                dropped["filter" if failed else "stem cap"] += 1
    return chosen, dict(dropped)


def select(cands: list[dict], stem_cap: float = STEM_CAP, topic_cap: float = TOPIC_CAP, passes=None) -> tuple[list[tuple[dict, dict]], dict]:
    """The rows: greedy in pool order, each bit's best thread unless its stem is at the limit (or the filter refuses it), then its
    next-best, else the bit is dropped. The limit starts at cap times the usable bits and is lowered until no stem or topic is over
    its cap of the rows that survive (survivors are fewer than bits, so one pass can leave a share just over the cap)."""
    cap = min(stem_cap, topic_cap)
    limit = max(1, math.floor(max(stem_cap, topic_cap) * len([c for c in cands if c["threads"]])))
    while True:
        chosen, dropped = _greedy(cands, limit, passes)
        n = len(chosen)
        top_stem = max(collections.Counter(t["stem"] for _, t in chosen).values(), default=0)
        top_subject = max(collections.Counter(c["subject"] for c, _ in chosen).values(), default=0)
        if n == 0 or (top_stem <= stem_cap * n and top_subject <= topic_cap * n) or limit == 1:
            return chosen, {"dropped": dropped, "limit": limit, "cap": cap}
        limit = max(1, min(limit - 1, math.floor(cap * n)))


def hardware_share(lines: list[str]) -> float:
    """Share of first lines with a hardware word (Exp 33's word list, `sim.material.HARDWARE_WORDS`). An upper-bound word
    count, not Exp 33's Haiku judgement: it flags "data" or "power" used in any sense."""
    return sum(bool(HARDWARE_WORDS.search(x)) for x in lines) / len(lines) if lines else 0.0


VAL_SHARE = 0.05
VAL_MIN_ROWS = 60  # "about 5% of rows, at least 60": judgment call, not measured
VAL_MAX_SHARE = 0.20  # a small export never gives a fifth of its bits or more to validation


def val_file_for(sft_file: str) -> str:
    return sft_file.replace(".jsonl", "_val.jsonl")


def split_val(cands: list[dict], passes=None, n_rows: int | None = None, seed: str = SEED) -> tuple[list[dict], list[tuple[dict, dict]]]:
    """(training candidates, validation rows). Whole subjects (a topic or a gist) go to validation, in a seeded order, until it holds
    about 5% of the rows the export would have (at least 60, never more than a fifth of the usable bits), so no subject is in both
    sets. A validation bit takes its best thread that passes the filter, with no caps: it only measures loss, it teaches nothing.
    The caps and the gate are computed on the training candidates alone."""
    usable = [c for c in cands if c["threads"]]
    target = min(max(VAL_MIN_ROWS, math.ceil(VAL_SHARE * (n_rows if n_rows is not None else len(usable)))), int(VAL_MAX_SHARE * len(usable)))
    if target <= 0:
        return cands, []
    by_subject: dict[str, list[dict]] = {}
    for c in usable:
        by_subject.setdefault(c["subject"], []).append(c)
    order = sorted(by_subject)
    random.Random(f"{seed}:val").shuffle(order)
    held, val = set(), []
    for subj in order:
        if len(val) >= target:
            break
        held.add(subj)
        for c in by_subject[subj]:
            t = next((t for t in c["threads"] if passes is None or passes(c, t)), None)
            if t is not None:
                val.append((c, t))
    return [c for c in cands if c["subject"] not in held], val


def tables(chosen: list[tuple[dict, dict]], top: int = 12) -> dict:
    n = len(chosen) or 1
    stems = collections.Counter(t["stem"] for _, t in chosen)
    subjects = collections.Counter(c["subject"] for c, _ in chosen)
    return {"stems": [(s, k, k / n) for s, k in stems.most_common(top)], "topics": [(s[:60], k, k / n) for s, k in subjects.most_common(top)],
            "distinct_stems": len(stems), "distinct_subjects": len(subjects)}


def export(writer: str, root: pathlib.Path | None = None, out_dir: pathlib.Path | None = None, out=print, passes=None, extra=None,
           sft_file: str = SFT_FILE, manifest_file: str = MANIFEST_FILE) -> dict:
    """`passes` is the optional thread filter (D-133, `sim.s2_funny`); `extra()` is called after selection and returns what the
    manifest records about it. With neither, this is the unfiltered export (the old path, kept to compare)."""
    root, d = root or DATA, out_dir or TRAIN_OUT
    pool = dp._read(dp.pool_path(root))
    if pool is None:
        raise SystemExit("run `python -m sim.s2_data pool` first")
    path = dt.label_file(root, "train", writer)
    if not path.exists():
        raise SystemExit(f"no labels at {path}: run `label` first")
    rows = dt.read_jsonl(path)
    summary = dt.label_summary(rows)
    if summary["missing"]:
        raise SystemExit(f"{summary['missing']} pairs are not labelled yet: rerun `label` until none is missing")
    bits = {p["id"]: (p, rec) for p, rec in dt.written_bits("train", writer, pool, root)}
    cands = candidates(rows, bits)
    n_all = len(select(cands, passes=passes)[0])  # the size the whole export would have, to size the validation split
    train_cands, val_pairs = split_val(cands, passes, n_all)
    chosen, report = select(train_cands, passes=passes)
    sft = [{"id": c["id"], "prompt": dt.split_request(c["request"]), "completion": t["raw"]} for c, t in chosen]
    val = [{"id": c["id"], "prompt": dt.split_request(c["request"]), "completion": t["raw"]} for c, t in val_pairs]
    if any("opening_style" in m["content"] for r in sft + val for m in r["prompt"]):
        raise SystemExit("an exported prompt contains the opener hint: the stored request must be the plain live prompt")
    modes = {rec.get("hint") is not None for _, rec in bits.values()}
    dt.write_jsonl(d / sft_file, sft)
    val_file = val_file_for(sft_file)
    if val:
        dt.write_jsonl(d / val_file, val)
    elif (d / val_file).exists():
        (d / val_file).unlink()  # a stale file from an earlier export must not be trained against
    subjects_train = {c["subject"] for c, _ in chosen}
    subjects_val = {c["subject"] for c, _ in val_pairs}
    assert not subjects_train & subjects_val, "a subject is in both the training and the validation rows"
    evals = [p for p in pool["prompts"] if p["split"] == "eval"]
    dt.write_jsonl(d / EVAL_FILE, evals)
    t = tables(chosen)
    manifest = {"writer": writer, "pool_digest": pool["digest"], "labels_digest": dt.sha(path), "labels": summary,
                "rule": dt.RULE_SFT + "; then the opener-stem and topic caps (see sim/s2_data.py)", "stem_cap": STEM_CAP, "topic_cap": TOPIC_CAP,
                "bits_written": len(bits), "bits_with_a_usable_thread": sum(bool(c["threads"]) for c in cands), "rows": len(sft),
                "limit": report["limit"], "dropped": report["dropped"], "distinct_stems": t["distinct_stems"],
                "distinct_subjects": t["distinct_subjects"], "top_stems": t["stems"], "top_subjects": t["topics"],
                "hardware_share_first_lines": hardware_share([t["line1"] for _, t in chosen]),
                "opener_hint": {"used": modes == {True}, "mixed": len(modes) > 1, "list_id": HINTS_ID, "hints": list(OPENER_HINTS),
                                "row_hint": {c["id"]: c["hint_i"] for c, _ in chosen},
                                "note": "generation only; the exported prompts are the plain live prompt (context distillation)"},
                "validation": {"file": val_file if val else None, "rows": len(val), "subjects": len(subjects_val), "sha8": dt.sha(d / val_file) if val else None,
                               "train_rows": len(sft), "share": len(val) / (len(val) + len(sft)) if val else 0.0,
                               "rule": "whole subjects held out in a seeded order until about 5% of rows (at least 60); best passing thread, no caps"},
                "eval_prompts": len(evals),
                "filter": {"used": True, **extra()} if extra else {"used": False},
                "files": {sft_file: {"rows": len(sft), "sha8": dt.sha(d / sft_file)}, EVAL_FILE: {"rows": len(evals), "sha8": dt.sha(d / EVAL_FILE)}}}
    dp._write(d / manifest_file, manifest)
    out(f"{len(sft)} rows from {len(bits)} bits; dropped {report['dropped']}; limit {report['limit']}")
    out("stems (stem, rows, share): " + "; ".join(f"{s} {k} {x:.1%}" for s, k, x in t["stems"]))
    out("topics (subject, rows, share): " + "; ".join(f"{s} {k} {x:.1%}" for s, k, x in t["topics"]))
    flag = {SFT_FUNNY: "--funny ", SFT_CONN: "--conn "}.get(sft_file, "")
    out(f"now `python -m sim.s2_data gate {flag}--record`")
    return manifest


def writer_name(writer: str) -> str:
    """The short name a DPO-only export carries: `humor-qwen3-S2e1` is `S2e1` (dpo_S2e1.jsonl, manifest_S2e1.json)."""
    return writer.removeprefix("humor-qwen3-")


VAL_BIT_SHARE = 0.10  # D-137: a tenth of the bits, whole bits (pairs of one bit share threads), judgment call, not measured
VAL_SEED = "s2e1-dpo-val-v1"


def split_bits(bit_ids: list[str], share: float = VAL_BIT_SHARE, seed: str = VAL_SEED) -> set[str]:
    """The bits held out for validation: a seeded order over the sorted ids (so the same bits and seed always give the same set),
    the first round(share * n) of them, at least one when there are two or more bits."""
    ids = sorted(bit_ids)
    order = sorted(ids, key=lambda b: hashlib.sha256(f"{seed}:{b}".encode()).hexdigest())
    n = round(share * len(ids)) if len(ids) >= 2 else 0
    return set(order[:max(1, n)] if len(ids) >= 2 else [])


def dpo_report(rows: list[dict]) -> dict:
    """Reported numbers (no gate, D-137) over the chosen replies' first lines: the hardware share against S2's 15% bar and the
    opener-stem shares against its 5% and 20% bars. Over every pair row (a thread chosen in two pairs counts twice, as DPO sees it)
    and over the distinct chosen threads (as the SFT gate counts rows)."""
    def numbers(chosen: list[str]) -> dict:
        nums = gate_numbers([{"completion": c} for c in chosen])
        return {k: nums[k] for k in ("rows", "distinct_stems", "max_stem", "max_stem_share", "top4_share", "hardware_share", "top_stems")}
    return {"bars": {"hardware_share_max": BARS["hardware_share_max"], "stem_share_max": BARS["stem_share_max"], "top4_share_max": BARS["top4_share_max"]},
            "per_pair_row": numbers([r["chosen"] for r in rows]), "distinct_chosen_threads": numbers(list(dict.fromkeys(r["chosen"] for r in rows)))}


def export_dpo_only(writer: str, root: pathlib.Path | None = None, out_dir: pathlib.Path | None = None, out=print) -> dict:
    """D-137: DPO pairs for one writer's bits on S2's pool (`data/dpo-s2/`) and nothing else. Writes `dpo_<name>.jsonl` and
    `manifest_<name>.json` into `data/dpo/train/` and touches no other file there (B's sft_B, dpo_B, dpo_C, eval_prompts, manifest.json
    and S2's SFT files stay as they are). Same pair rules as B's export (`dt.export_b`: consistent labels only, no byte-identical
    pairs, no garbled thread). Every bit must have been written by `writer`, so another model's bits cannot end up in the file."""
    root, d = root or DATA, out_dir or TRAIN_OUT
    pool = dp._read(dp.pool_path(root))
    if pool is None:
        raise SystemExit("run `python -m sim.s2_data pool` first")
    path = dt.label_file(root, "train", writer)
    if not path.exists():
        raise SystemExit(f"no labels at {path}: run `label` first")
    rows = dt.read_jsonl(path)
    summary = dt.label_summary(rows)
    if summary["missing"]:
        raise SystemExit(f"{summary['missing']} pairs are not labelled yet: rerun `label` until none is missing")
    bits = {p["id"]: rec for p, rec in dt.written_bits("train", writer, pool, root)}
    if not bits:
        raise SystemExit(f"no bits written by {writer} for this pool in {dp.bits_folder('train', writer)}: nothing to export")
    wrong = sorted(b for b, rec in bits.items() if rec.get("writer") != writer)
    if wrong:
        raise SystemExit(f"{len(wrong)} bits were not written by {writer} (first: {wrong[0]}): not exporting")
    unknown = sorted({r["bit"] for r in rows} - set(bits))
    if unknown:
        raise SystemExit(f"labels name {len(unknown)} bits that {writer} has not written for this pool (first: {unknown[0]}): not exporting")
    stats: dict = {}
    _, dpo, counts = dt.export_b(rows, bits, stats)
    name = writer_name(writer)
    val_bits = split_bits(list(bits))
    bit_of = lambda r: r["id"].rsplit("-", 2)[0]  # noqa: E731 - a pair row's id is <bit>-<i>-<j>
    train_rows = [r for r in dpo if bit_of(r) not in val_bits]
    val_rows = [r for r in dpo if bit_of(r) in val_bits]
    assert not {bit_of(r) for r in train_rows} & {bit_of(r) for r in val_rows}, "a bit is on both sides of the split"
    data_path, val_path = d / f"dpo_{name}.jsonl", d / f"dpo_{name}_val.jsonl"
    dt.write_jsonl(data_path, train_rows)
    dt.write_jsonl(val_path, val_rows)
    manifest = {"writer": writer, "split": "train", "pool_digest": pool["digest"], "labels_digest": dt.sha(path), "labels": summary,
                "bits_written": len(bits), "pairs_total": len(rows), "dpo": counts["dpo"], "train_pairs": len(train_rows), "val_pairs": len(val_rows), "skipped_no_reply": counts["skipped_no_reply"],
                "skipped_identical": counts["skipped_identical"], "dropped_garbled_threads": len(stats.get("threads", ())),
                "dropped_garbled_pairs": stats.get("pairs", 0), "chosen_first_lines": dpo_report(train_rows),
                "validation": {"share_of_bits": VAL_BIT_SHARE, "seed": VAL_SEED, "rule": "whole bits held out, seeded, frozen here before training; all pairs of a held-out bit go to the val file",
                               "bits": len(val_bits), "train_bits": len(bits) - len(val_bits), "held_out_bits": sorted(val_bits)},
                "file": {"name": data_path.name, "rows": len(train_rows), "sha8": dt.sha(data_path)},
                "val_file": {"name": val_path.name, "rows": len(val_rows), "sha8": dt.sha(val_path)}, "sft": None}
    dp._write(d / f"manifest_{name}.json", manifest)
    out(f"{len(dpo)} pairs from {len(bits)} bits ({summary['dropped']} pairs dropped: orders disagreed): {len(train_rows)} train rows "
        f"({data_path.name}), {len(val_rows)} validation rows from {len(val_bits)} held-out bits ({val_path.name})")
    for k, v in manifest["chosen_first_lines"].items():
        if k != "bars":
            out(f"chosen first lines, {k}: hardware {v['hardware_share']:.1%} (bar <= {BARS['hardware_share_max']:.0%}), max stem "
                f"{v['max_stem']!r} {v['max_stem_share'] or 0:.1%} (bar <= {STEM_CAP:.0%}), top 4 {v['top4_share'] or 0:.1%} (bar <= 20%); reported, not a gate")
    return manifest


# --- the data gate -------------------------------------------------------------------------------------------------------
# D-132. Rows: proposed 1,200, lowered to 800 by the user (2026-12-01) after the connected-only export gave 869 (S trained on 728);
# a judgment call made after seeing the result, not measured. The other bars are as proposed.
BARS_STATUS = "confirmed by the user 2026-12-01; rows lowered from the proposed 1,200 to 800 after the first gate (869 rows)"
BARS = {"rows_min": 800, "stem_share_max": STEM_CAP, "top4_share_max": 0.20, "hardware_share_max": 0.15}


def first_line(completion: str) -> str:
    return generate.parse(completion)[1][0]


def gate_numbers(rows: list[dict]) -> dict:
    """Numbers over the exported rows' first lines."""
    lines = [first_line(r["completion"]) for r in rows]
    n = len(lines)
    stems = collections.Counter(stem(x) for x in lines).most_common()
    return {"rows": n, "distinct_stems": len(stems), "max_stem": stems[0][0] if stems else None,
            "max_stem_share": stems[0][1] / n if n else None, "top4_share": sum(k for _, k in stems[:4]) / n if n else None,
            "hardware_share": hardware_share(lines), "top_stems": [(s, k) for s, k in stems[:8]]}


def verdict(nums: dict) -> dict:
    checks = {"rows": nums["rows"] >= BARS["rows_min"],
              "max_stem_share": nums["max_stem_share"] is not None and nums["max_stem_share"] <= BARS["stem_share_max"] + 1e-9,
              "top4_share": nums["top4_share"] is not None and nums["top4_share"] <= BARS["top4_share_max"] + 1e-9,
              # the user confirmed the 15% hardware bar (2026-12-01), so it gates too
              "hardware_share": nums["hardware_share"] <= BARS["hardware_share_max"] + 1e-9}
    return {"checks": checks, "passes": all(checks.values()), "hardware_ok": checks["hardware_share"]}


SFT_FUNNY, MANIFEST_FUNNY = "sft_S2_funny.jsonl", "manifest_S2_funny.json"
# connected only (D-133 after Exp 45 failed, the user, 2026-12-01): judge v2 keeps the lines one bit; no funny judge
SFT_CONN, MANIFEST_CONN = "sft_S2_conn.jsonl", "manifest_S2_conn.json"


def score(d: pathlib.Path | None = None, sft_file: str = SFT_FILE, manifest_file: str = MANIFEST_FILE) -> dict:
    d = d or TRAIN_OUT
    path = d / sft_file
    if not path.exists():
        raise SystemExit(f"no {path}: run `export` first")
    nums = gate_numbers(dt.read_jsonl(path))
    manifest = dp._read(d / manifest_file) or {}
    return {**nums, **verdict(nums), "bars": BARS, "bars_status": BARS_STATUS,
            "dropped": manifest.get("dropped"), "bits_with_a_usable_thread": manifest.get("bits_with_a_usable_thread"),
            "sft_sha8": dt.sha(path)}


def run(sft_sha8: str = "") -> dict:
    """Exp 44's data record (the param pins the exported file it was scored on). Numbers only, no text."""
    return score()


def run_funny(sft_sha8: str = "") -> dict:
    """The gate over the filtered export (D-133), recorded apart from the unfiltered one."""
    return score(sft_file=SFT_FUNNY, manifest_file=MANIFEST_FUNNY)


def run_conn(sft_sha8: str = "") -> dict:
    """The gate over the connected-only export (D-133, after Exp 45's negative result): the data S2 trains on."""
    return score(sft_file=SFT_CONN, manifest_file=MANIFEST_CONN)


def stored(name: str = NAME) -> dict | None:
    path = cache.METRICS / f"{name}.json"
    return json.loads(path.read_text())["results"] if path.exists() else None


def table(res: dict) -> str:
    c = res["checks"]
    mark = lambda ok: "pass" if ok else "FAIL"  # noqa: E731
    return "\n".join([
        "| Check | Result | Bar (D-132) |", "|---|---|---|",
        f"| Rows | {res['rows']} | at least {BARS['rows_min']}: {mark(c['rows'])} |",
        f"| Commonest opener stem | {res['max_stem']!r} {res['max_stem_share']:.1%} | at most {BARS['stem_share_max']:.0%}: {mark(c['max_stem_share'])} |",
        f"| Four commonest stems together | {res['top4_share']:.1%} | at most {BARS['top4_share_max']:.0%}: {mark(c['top4_share'])} |",
        f"| First lines with a hardware word | {res['hardware_share']:.1%} | at most {BARS['hardware_share_max']:.0%}: {mark(res['hardware_ok'])} |",
        f"| Gate | {'PASS' if res['passes'] else 'FAIL'} | |"])


# --- commands ------------------------------------------------------------------------------------------------------------

def _safety_client():
    return llm.from_env(generate.FILTER_TIMING[0], role="safety_check", retries=generate.FILTER_RETRIES, deadline_s=generate.FILTER_TIMING[1])


def refetch_guard(root: pathlib.Path, rebuild: bool) -> None:
    """`headlines` never overwrites the stock the pool was built from without `--rebuild`, and never once bits are written."""
    target = root / "headlines.json"
    if target.exists() and not rebuild:
        raise SystemExit(f"{target} exists: `headlines --rebuild` refetches it (then `pool --rebuild` builds the pool from it)")
    if rebuild and (root / "bits").exists():
        raise SystemExit("bits are already written for the pool built from these headlines: move data/dpo-s2 aside before refetching")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=("headlines", "pool", "write", "topup", "label", "export", "gate"))
    ap.add_argument("--env-file")
    ap.add_argument("--days", type=int, default=HEADLINE_DAYS)
    ap.add_argument("--writer", default=WRITER)
    ap.add_argument("--split", choices=("train", "eval"), default="train")
    ap.add_argument("--n", type=int, help="write: stop after this many new bits")
    ap.add_argument("--opener-hint", action="store_true", help="write, topup: ask each bit to open in an assigned style (generation only; the exported prompt stays plain)")
    ap.add_argument("--limit", type=int, help="label: at most this many calls")
    ap.add_argument("--workers", type=int, default=4, help="label: parallel Haiku calls (never more than 4 on the laptop)")
    ap.add_argument("--teach-root", help="label: where the user's ranking is (default data/dpo; from a worktree, the main checkout's)")
    ap.add_argument("--rebuild", action="store_true", help="pool: replace the frozen pool; headlines: refetch (both refused once bits exist)")
    ap.add_argument("--record", action="store_true", help="gate: save the numbers as reports/metrics/s2_data.json")
    ap.add_argument("--extend", type=int, help="pool: grow the frozen training split by this many bits (even); then write and label the new ones")
    ap.add_argument("--funny", action="store_true", help="gate: score the filtered export (sft_S2_funny.jsonl) instead of the unfiltered one")
    ap.add_argument("--dpo-only", action="store_true", help="export: DPO pairs only for --writer (dpo_<name>.jsonl, manifest_<name>.json), no SFT file (D-137)")
    ap.add_argument("--conn", action="store_true", help="gate: score the connected-only export (sft_S2_conn.jsonl), the data S2 trains on")
    a = ap.parse_args()
    if a.env_file:
        from dotenv import load_dotenv
        if not pathlib.Path(a.env_file).is_file():
            raise SystemExit(f"--env-file {a.env_file} not found; from a worktree use the main checkout's backend/.env")
        load_dotenv(a.env_file, override=True)
    os.environ.setdefault("JOKE_WRITER_PROVIDER", "ollama")
    if a.workers > 4:
        raise SystemExit("at most 4 workers on this laptop")
    if a.command == "headlines":
        refetch_guard(DATA, a.rebuild)
        client = _safety_client()
        rec = build_headlines(app_tonight.http_get, client, client, a.days)
        dp._write(DATA / "headlines.json", rec)
        r = rec["report"]
        print(f"{r['fetched']} headlines -> {r['kept']} gists ({GIST_VERSION}); dropped {r['dropped_by_category']}, name check {r['rejected_by_name_check']}, "
              f"safety {r['rejected_by_safety']}, too long {r['dropped_too_long']}, duplicate {r['duplicate']}; errors {len(rec['errors'])}")
        print(f"name check: {r['name_flagged']} flagged; rescue (always on here) kept {r['rescued_by_rescue']}; still rejected "
              f"{r['rejected_by_name_check']}; top still-rejected words {r['still_rejected_words']}")
        if a.rebuild and dp._read(dp.pool_path(DATA)) is not None:
            print("a pool exists from the old headlines: run `python -m sim.s2_data pool --rebuild` to build it from these")
        if r["kept"] < MIN_GISTS:
            print(f"WARNING: fewer than the {MIN_GISTS} gists the pool needs")
        return
    if a.command == "pool":
        pool = extend_pool(a.extend) if a.extend else ensure_pool(rebuild=a.rebuild)
        print(f"pool {pool['digest']}: {collections.Counter((p['split'], p['half']) for p in pool['prompts'])}")
        return
    if a.command in ("write", "topup"):
        pool = ensure_pool()
        client = generate.writer_client(a.writer)
        seen = hint_mode(DATA, a.split, client.model)
        if seen and seen != {a.opener_hint}:
            raise SystemExit(f"bits in this folder were written {'with' if True in seen else 'without'} the opener hint "
                             f"{'(and some without)' if len(seen) > 1 else ''}: use the same flag, or move data/dpo-s2/bits aside first")
        pool = with_hints(pool, a.opener_hint)
        if not getattr(client, "local", False):
            raise SystemExit("the writer is local: set JOKE_WRITER_PROVIDER=ollama")
        print(f"Writer {client.model}, bits in data/dpo-s2/bits/{dp.bits_folder(a.split, client.model)}/. Not during a live show. Ctrl-C is safe.", flush=True)
        generate.warm_up(generate.ThreadGenerator(client))
        live_safety = generate.LiveSafety(_safety_client())
        try:
            if a.command == "topup":
                print(f"added {dp.topup(a.split, client, live_safety, pool, root=DATA)} batches")
            else:
                print(f"wrote {dp.write(a.split, client, live_safety, pool, root=DATA, n=a.n)} new bits")
        except KeyboardInterrupt:
            raise SystemExit("stopped; finished bits are saved, rerun to resume")
        return
    if a.command == "label":
        pool = ensure_pool()
        _, _, pairs = dp.need_pairs(pathlib.Path(a.teach_root) if a.teach_root else None)
        dt.label_all(dt.make_label_client(), "train", a.writer, pairs, pool, root=DATA, workers=a.workers, limit=a.limit)
        return
    if a.command == "export":
        if a.dpo_only:
            export_dpo_only(a.writer)
        else:
            export(a.writer)
        return
    kind = "_conn" if a.conn else "_funny" if a.funny else ""
    files = {"_conn": (SFT_CONN, MANIFEST_CONN), "_funny": (SFT_FUNNY, MANIFEST_FUNNY), "": (SFT_FILE, MANIFEST_FILE)}[kind]
    res = score(sft_file=files[0], manifest_file=files[1])
    if a.record:
        fn = {"_conn": run_conn, "_funny": run_funny, "": run}[kind]
        res = cache.run_or_load(NAME + kind, fn, rerun=True, sft_sha8=res["sft_sha8"])
    print(table(res))


if __name__ == "__main__":
    main()
