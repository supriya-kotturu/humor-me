"""Rebuild the director from session logs: replay every finished bit of live shows, in order, through the same
`update` calls the show made. Reward is recomputed from the log, never read from `bit_end.reward`: the bit's `bit_label` row when it has one (D-136),
else the v1 mean of its reaction rows (a log from before the bit rating).
A reaction row counts toward the reward whenever it is in the log, so the live loop must not write reaction rows
for a window that has closed."""
from app.pauses import paused_jokes
from app.reward import reward_v1, reward_v2
from sim.env import AudienceEnv, Context
from sim.policies import EpsilonSoft, LinUCB, prior_means

EPSILON = 0.2


def joke_levels(rows: list[dict], bit: int, keep_paused: bool = False) -> list[int | None]:
    """One level per joke of the bit. Among button rows the last in log order wins, a null timeout included
    (a later press overrides an earlier one, a later timeout does not resurrect it). With no button row, the
    last row of any other source. A joke whose playback overlapped a pause is None whatever was pressed (D-92), unless
    `keep_paused` asks for what the operator really pressed (the key-bias check, which is about the operator)."""
    spoiled = set() if keep_paused else paused_jokes(rows, bit)
    by_joke: dict[int, dict[str, dict]] = {}
    for r in rows:
        if r["event"] == "reaction" and r["bit"] == bit:
            by_joke.setdefault(r["joke"], {})["button" if r["source"] == "button" else "other"] = r
    out = []
    for joke in sorted(by_joke):
        picked = by_joke[joke].get("button") or by_joke[joke]["other"]
        out.append(None if joke in spoiled else picked["level"])
    return out


def bit_reward(rows: list[dict], bit: int, line_reward=reward_v1) -> float | None:
    """The reward of one bit, the single place live and replay agree on (D-136). A bit with any `bit_label` row is
    rated: the last button row wins, else the last row of any source (as `joke_levels`), and a null timeout is no reward
    with no fallback to the line mean. A bit with none is an old log: `line_reward` on its line levels."""
    labels = [r for r in rows if r["event"] == "bit_label" and r["bit"] == bit]
    if not labels:
        return line_reward(joke_levels(rows, bit))
    buttons = [r for r in labels if r["source"] == "button"]
    return reward_v2((buttons or labels)[-1]["level"])


def finished_bits(sessions: list[list[dict]], room: str = "live", reward_fn=reward_v1) -> list[dict]:
    """Every bit with a `bit_end` row, from shows of `room`, shows ordered by `show_start.at`.
    Each item: obs (raw, context as a dict), mode (name), last_reward (recomputed), reward (None = no update)."""
    shows = []
    for rows in sessions:
        start = next((r for r in rows if r["event"] == "show_start"), None)
        if start is None:
            raise ValueError("session has no show_start row")
        if start["room"] == room:
            shows.append((start["at"], rows))
    out = []
    for _, rows in sorted(shows, key=lambda s: s[0]):
        decisions = {r["bit"]: r for r in rows if r["event"] == "bit_decision"}
        for end in (r for r in rows if r["event"] == "bit_end"):
            bit = end["bit"]
            d = decisions[bit]
            previous = bit_reward(rows, bit - 1, reward_fn) if bit - 1 in decisions else None
            out.append({"session": end["session"], "bit": bit, "obs": d["obs"], "mode": d["action"],
                        "last_reward": previous, "reward": bit_reward(rows, bit, reward_fn)})
    return out


def load_director(sessions: list[list[dict]], room: str = "live", reward_fn=reward_v1,
                  seed: int | None = None) -> EpsilonSoft:
    """A fresh uniform-prior LinUCB in an ε = 0.2 wrapper, updated once per finished bit that has a reward.
    `seed` is for the wrapper's exploration draws only (replay uses logged actions); None draws fresh entropy, so
    each show explores differently and the logged pick probabilities stay true across shows."""
    env = AudienceEnv()  # mode order and the prior come from the room config, as in the sim
    modes = {name: i for i, name in enumerate(env.modes)}
    director = EpsilonSoft(LinUCB(prior_means(env, "uniform")), EPSILON, env.n_modes, seed)

    def index(name):
        if name is not None and name not in modes:
            raise ValueError(f"unknown mode {name!r}; sim/audience.yaml has {tuple(modes)}")
        return None if name is None else modes[name]

    for bit in finished_bits(sessions, room, reward_fn):
        if bit["reward"] is None:
            continue
        o = bit["obs"]
        obs = {"t": o["t"], "n_bits": o["n_bits"], "context": Context(**o["context"]),
               "last_mode": index(o["last_mode"]), "last_reward": bit["last_reward"]}
        director.update(obs, index(bit["mode"]), bit["reward"])
    return director
