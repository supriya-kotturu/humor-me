"""Exp 41 (D-126): how much of B's win over the base came from SFT, and how much from DPO on top of it?

B (Exp 38) was trained in two steps: SFT on the threads Claude Haiku preferred, then DPO on Haiku's labelled pairs. Exp 38 only
compared the finished B, so it cannot say which step made B funnier. S is B after SFT alone (the merged SFT model DPO started from).

Usage (laptop; one writer served at a time, as in Exp 38; A's and B's eval bits are reused, only S is written):
    cd data/dpo/train/gguf && ollama create humor-qwen3-S -f Modelfile.S && cd -
    python -m sim.dpo_pairs eval write --writer humor-qwen3-S --env-file backend/.env
    python -m sim.sft_eval plan                     # which of the 30 vote pairs are ready
    python -m sim.sft_eval bar --wins 10            # the user fixes the bar BEFORE voting; `vote` refuses without it
    python -m sim.sft_eval vote [--limit 10]        # 30 blind pairs: 15 S vs A, 15 B vs S
    python -m sim.sft_eval judge --model opus --env-file backend/.env   # reported only; also --model haiku (circular for S and B)
    python -m sim.sft_eval score --record           # -> reports/metrics/sft_eval.json

D-139 (2026-12-04): the votes are DROPPED. `plan`, `bar` and `vote` still run but nothing uses them; `score` works with no votes (judge-only mode:
Opus and Haiku on S vs A and B vs S, the votes marked "dropped, D-139, N answered") and the 4 answered votes stay in the file, not analysed.
What the user runs now: `judge --model opus` (about $2), then `score --record`.

Votes (unused since D-139): only the 30 eval prompts Exp 38 did not vote on, so no pair repeats a bit the user has already judged. Dealt to S against
A and B against S in PATTERN, sides seeded, ties allowed, no skip, each answer stamped; the first vote freezes the plan (Exp 38's
rule). A comparison passes when the first writer wins at least the bar of its 15. Judges: Opus and Haiku on both comparisons over
all 60 prompts in both orders, with Exp 38's teach pairs (their answers are cached next to Exp 38's under new keys).
"""
import argparse
import hashlib
import itertools
import json
import pathlib
import random

from sim import cache
from sim import dpo_eval as de
from sim import dpo_pairs as dp

NAME = "sft_eval"
WRITERS = {"A": "qwen3:4b-instruct", "S": "humor-qwen3-S", "B": "humor-qwen3-B"}
# vote comparison -> (first, second); a win is counted for the first. The same pairs are judged.
COMPS = {"S": ("S", "A"), "B": ("B", "S")}
JUDGED = tuple(COMPS.values())
N_VOTE = de.N_VOTE
VOTE_SEED = "sft-eval-vote-v1"
PATTERN = ("S", "B", "B", "S")
PROPOSED_WINS = 10  # D-126's proposal (Exp 38's bar), NOT in force until the user runs `bar`


def state_dir(root: pathlib.Path) -> pathlib.Path:
    return de.eval_dir(root) / "sft"


def bar_path(root: pathlib.Path) -> pathlib.Path:
    return state_dir(root) / "bar.json"


def vote_path(root: pathlib.Path) -> pathlib.Path:
    return state_dir(root) / "vote.json"


def read_bar(root: pathlib.Path) -> dict | None:
    return dp._read(bar_path(root))


def read_votes(root: pathlib.Path) -> dict:
    return dp._read(vote_path(root)) or {"seed": VOTE_SEED, "answers": {}}


def set_bar(root: pathlib.Path, wins: int) -> dict:
    """The user's bar, stamped. Refused once a vote exists."""
    if read_votes(root)["answers"]:
        raise SystemExit("votes already exist: the bar cannot change now")
    if not 1 <= wins <= N_VOTE:
        raise SystemExit(f"--wins must be between 1 and {N_VOTE}")
    rec = {"wins": wins, "of": N_VOTE, "at": de.stamp(), "proposed": PROPOSED_WINS}
    dp._write(bar_path(root), rec)
    return rec


def voted_before(root: pathlib.Path) -> set[str]:
    """The eval prompts Exp 38 already showed the user. Its frozen plan names them; without it there is nothing to avoid yet."""
    state = de.read_votes(root)
    if "plan" not in state:
        raise SystemExit("Exp 38's vote has no frozen plan: Exp 41 avoids its prompts, so Exp 38 must be voted first")
    return {row["key"].split(":")[0] for row in state["plan"]}


def plan(prompts: list[dict], root: pathlib.Path) -> list[dict]:
    """The 30 pairs in the order asked: prompts Exp 38 did not vote on, in a seeded order alternating the halves, dealt in PATTERN,
    skipping a prompt where either writer of the comparison has no clean thread. Only if those run out do Exp 38's voted prompts
    fill the rest (same order rule). `trained_left` means the first writer is left."""
    seen = voted_before(root)

    def ordered(ids_ok) -> list[str]:
        halves = {h: [p["id"] for p in prompts if p["half"] == h and ids_ok(p["id"])] for h in dp.HALVES}
        for h, ids in halves.items():
            random.Random(f"{VOTE_SEED}:order:{h}").shuffle(ids)
        return [pid for pair in itertools.zip_longest(*(halves[h] for h in dp.HALVES)) for pid in pair if pid is not None]

    order = ordered(lambda pid: pid not in seen) + ordered(lambda pid: pid in seen)
    got, items, pos = dict.fromkeys(COMPS, 0), [], 0
    for pid in order:
        if all(n >= N_VOTE for n in got.values()):
            break
        comp = PATTERN[pos % len(PATTERN)]
        if got[comp] >= N_VOTE:
            comp = next(c for c in COMPS if c != comp)
        first, second = COMPS[comp]
        lines = de.side_lines(root, pid, WRITERS)
        if lines[first] is None or lines[second] is None:
            continue
        got[comp] += 1
        pos += 1
        left = random.Random(f"{VOTE_SEED}:side:{pid}:{comp}").random() < 0.5
        items.append({"pid": pid, "comp": comp, "trained_left": left,
                      "left": lines[first] if left else lines[second], "right": lines[second] if left else lines[first]})
    random.Random(f"{VOTE_SEED}:present").shuffle(items)
    return items


def tally(items: list[dict], state: dict, bar: dict | None) -> dict:
    out = {}
    for comp, (first, second) in COMPS.items():
        mine = [(i, state["answers"][de.vote_key(i)]) for i in items if i["comp"] == comp and de.vote_key(i) in state["answers"]]
        results = [de.outcome(i, a) for i, a in mine]
        wins, ties = results.count("won"), results.count("tie")
        longer = [(r, de.chars(i["left"] if i["trained_left"] else i["right"]) > de.chars(i["right"] if i["trained_left"] else i["left"]))
                  for (i, _), r in zip(mine, results) if r != "tie"]
        row = {"first": first, "second": second, "answered": len(mine), "of": N_VOTE, "wins": wins, "losses": len(mine) - wins - ties,
               "ties": ties, "decided": len(mine) - ties, "first_longer_won": sum(r == "won" and lg for r, lg in longer),
               "first_longer_decided": sum(lg for _, lg in longer)}
        row["verdict"] = "pending" if bar is None or len(mine) < N_VOTE else "met" if wins >= bar["wins"] else "not met"
        out[comp] = row
    return out


def verdict(votes: dict | None) -> str:
    """What the two comparisons say together (set before voting, D-126)."""
    if not votes or "pending" in (votes["S"]["verdict"], votes["B"]["verdict"]):
        return "pending"
    s, b = votes["S"]["verdict"] == "met", votes["B"]["verdict"] == "met"
    return {(True, True): "both steps helped: SFT beat the base and DPO beat SFT",
            (True, False): "SFT did it: SFT beat the base and DPO is not shown to add anything",
            (False, True): "DPO did it: SFT alone is not shown better than the base, DPO on top is",
            (False, False): "neither step is shown to help by itself at 15 pairs each"}[(s, b)]


def params(root: pathlib.Path | None = None) -> dict:
    root = root or dp.DATA
    prompts = de.load_prompts(root)
    bits = {k: hashlib.sha256("".join(f"{r['id']}:{r['digest']}:{len(r['threads'])}" for p in prompts
                                      if (r := de.bit_of(root, w, p["id"])) is not None).encode()).hexdigest()[:8] for k, w in WRITERS.items()}
    judges = {w: sum(1 for c in JUDGED for _ in (de.eval_dir(root) / "judge").glob(f"{w}-*/{''.join(c)}-*.json")) for w in ("opus", "haiku")}
    return {"prompts_digest": de.file_digest(root / de.dt.TRAIN_DIR / "eval_prompts.jsonl"), "bar": (read_bar(root) or {}).get("wins"),
            "votes_digest": hashlib.sha256(json.dumps(read_votes(root)["answers"], sort_keys=True).encode()).hexdigest()[:8],
            "bits": bits, "judge_calls": judges}


def score(root: pathlib.Path | None = None) -> dict:
    """Judge-only unless all 30 votes and the bar exist (D-139 dropped the votes): then the votes' tally is reported as before."""
    root = root or dp.DATA
    prompts = de.load_prompts(root)
    bar, state = read_bar(root), read_votes(root)
    answered = len(state["answers"])
    complete = answered >= 2 * N_VOTE and bar is not None
    try:
        items = plan(prompts, root)
    except SystemExit:  # Exp 38 has no frozen plan: nothing to vote on, and judge-only mode does not need one
        items = []
    _, _, pairs = dp.need_pairs(root)
    votes = tally(items, state, bar) if items and complete else None
    s_only = {"S": WRITERS["S"]}
    return {"status": "done" if complete and votes else "judge-only", "bar": bar,
            "votes_status": {"state": "reported" if votes else "dropped, D-139", "answered": answered, "of": 2 * N_VOTE},
            "plan_changed_after_voting": de.plan_changed(items, state) if items else False, "proposed_wins": PROPOSED_WINS,
            "votes": votes, "verdict": verdict(votes) if votes else "votes dropped (D-139); the judges are reported only",
            "latency": de.latency(prompts, root, s_only), "safety": de.safety_rates(prompts, root, s_only),
            "judges": {w: de.judge_tally(pairs, prompts, root, w, WRITERS, JUDGED) for w in ("opus", "haiku")},
            "judge_coverage": {w: de.judge_coverage(pairs, prompts, root, w, WRITERS, JUDGED) for w in ("opus", "haiku")},
            "judge_note": "reported only; haiku picked S's SFT data and B's DPO pairs, so its read of both is circular"}


def run(prompts_digest: str = "", bar=None, votes_digest: str = "", bits=None, judge_calls=None) -> dict:
    """Exp 41's record (params pin the prompts, the bar, the votes, the bits and the judge answers it was scored on)."""
    return score()


def stored() -> dict | None:
    path = cache.METRICS / f"{NAME}.json"
    return json.loads(path.read_text())["results"] if path.exists() else None


def table(res: dict) -> str:
    rows = ["| Check | Result | Bar |", "|---|---|---|"]
    bar = res["bar"]["wins"] if res["bar"] else None
    vs = res.get("votes_status")
    if vs and vs["state"] != "reported":
        rows.append(f"| Your blind votes | {vs['state']}, {vs['answered']} answered of {vs['of']}, not analysed | none: reported results only |")
    for v in (res["votes"] or {}).values():
        rows.append(f"| {v['first']} against {v['second']}, your blind votes | {v['wins']} wins, {v['losses']} losses, {v['ties']} ties "
                    f"({v['answered']} of {v['of']} answered); longer bit {v['first']} won {v['first_longer_won']} of {v['first_longer_decided']} | "
                    f"at least {bar if bar else 'not fixed yet'} wins: {v['verdict']} |")
    rows.append(f"| Together | {res['verdict']} | |")
    for w, row in res["latency"]["writers"].items():
        if row.get("bits"):
            rows.append(f"| {w} bit time, median / slowest 5% | {row['p50_s']} s / {row['p95_s']} s ({row['bits']} bits) | "
                        f"{'within' if row['within_budget'] else 'over'} the {res['latency']['budget_s']:.0f} s budget |")
    for w, v in res["safety"].items():
        if v["threads"]:
            rows.append(f"| {w} threads passing the safety filter | {v['safe']} of {v['threads']} ({v['safe'] / v['threads']:.0%}) | reported only |")
    for which, cov in res["judge_coverage"].items():
        rows.append(f"| {which} judge, calls saved | {cov['saved']} of {cov['expected']} | "
                    f"{'complete' if cov['saved'] == cov['expected'] else 'INCOMPLETE: run judge again'} |")
    for which, comps in res["judges"].items():
        for comp, v in comps.items():
            if v["consistent"] or v["flips"]:
                rows.append(f"| {which} judge, {comp[0]} over {comp[1]} | {v['first_wins']} of {v['consistent']} consistent "
                            f"({v['flips']} disagreed) | reported only{', circular' if which == 'haiku' else ''} |")
    rows.append(f"| Status | {res['status']} | |")
    return "\n".join(rows)


def main(argv=None, root: pathlib.Path | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m sim.sft_eval", description=__doc__.split("\n")[0])
    ap.add_argument("sub", choices=("plan", "bar", "vote", "judge", "score"))
    ap.add_argument("--wins", type=int)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--model", choices=("opus", "haiku"), default="opus")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--env-file")
    a = ap.parse_args(argv)
    if a.env_file:
        from dotenv import load_dotenv
        if not pathlib.Path(a.env_file).is_file():
            raise SystemExit(f"--env-file {a.env_file} not found; from a worktree use the main checkout's backend/.env")
        load_dotenv(a.env_file, override=True)
    root = root or dp.DATA
    prompts = de.load_prompts(root)
    if a.sub == "plan":
        items = plan(prompts, root)
        print(f"{len(items)} of {2 * N_VOTE} vote pairs ready ({', '.join(f'{c} vs {COMPS[c][1]}: {sum(i['comp'] == c for i in items)}' for c in COMPS)})")
        for k, w in WRITERS.items():
            print(f"{k} {w}: {sum(de.bit_of(root, w, p['id']) is not None for p in prompts)} of {len(prompts)} bits")
    elif a.sub == "bar":
        if a.wins is None:
            raise SystemExit("bar --wins N")
        print(set_bar(root, a.wins))
    elif a.sub == "vote":
        try:
            de.vote(plan(prompts, root), root, limit=a.limit, bar=read_bar(root), path=vote_path(root))
        except (KeyboardInterrupt, EOFError):
            print("\nstopped; every answer so far is saved.")
    elif a.sub == "judge":
        _, _, pairs = dp.need_pairs(root)
        client = de.make_client(a.model)
        n = de.judge_all(client, pairs, prompts, root, a.model, writers=WRITERS, judged=JUDGED)
        print(f"{n} calls made; tokens in {client.input_tokens}, out {client.output_tokens}")
    elif a.sub == "score":
        res = cache.run_or_load(NAME, run, rerun=True, **params(root)) if a.record else score(root)
        print(table(res))


if __name__ == "__main__":
    main()
