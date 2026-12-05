"""D-136: the training reward is one rating of the whole bit; replay and the live loop must agree on it."""
import asyncio
import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from app.director import EPSILON, bit_reward, finished_bits, load_director  # noqa: E402
from app.log import SessionLog, read_session  # noqa: E402
from app.protocol import ProtocolError, parse  # noqa: E402
from app.reward import VERSION, reward_v1, reward_v2  # noqa: E402
from app.rooms import REACTION, SimRoom  # noqa: E402
from app.show import UniformSelector, run_show  # noqa: E402
from sim.env import AudienceEnv  # noqa: E402
from sim.policies import EpsilonSoft, LinUCB, prior_means  # noqa: E402
from test_headless_show import CTX, FakeClock, FakeGenerator, FakePlayer, FakeTTS, PassAll, Scripted, same  # noqa: E402
from test_replay import KEYS, START, react  # noqa: E402

ENV = AudienceEnv()


def fresh(seed=1):
    return EpsilonSoft(LinUCB(prior_means(ENV, "uniform")), EPSILON, len(ENV.modes), seed=seed)


class Rater(Scripted):
    """Line levels as Scripted, then a bit rating from `ratings` (None = the timeout ran out)."""

    def __init__(self, levels, ratings, source="button"):
        super().__init__(levels)
        self.ratings, self.source, self.asked = list(ratings), source, []

    async def bit_label(self, bit, timeout):
        self.asked.append((bit, timeout))
        level = self.ratings[(len(self.asked) - 1) % len(self.ratings)]
        return level, KEYS.get(level), 1.5 if level is not None else timeout

    async def bit_hold(self, bit, seconds, clock):
        await clock.sleep(seconds)
        return None


def go(tmp_path, source, d=None, room="live", n_bits=2, **kw):
    tmp_path.mkdir(exist_ok=True)
    clock = FakeClock()
    log = SessionLog(tmp_path)
    kw.setdefault("safety", PassAll())
    asyncio.run(run_show(d or fresh(), room, CTX, generator=FakeGenerator(),
                         selector=UniformSelector(0), tts=FakeTTS(), player=FakePlayer(clock), source=source,
                         clock=clock, log=log, n_bits=n_bits, **kw))
    return read_session(log.path)


def test_reward_v2_is_the_level_over_three_and_none_without_a_rating():
    assert VERSION == 2
    assert [reward_v2(x) for x in (3, 2, 1, 0)] == [1.0, pytest.approx(2 / 3), pytest.approx(1 / 3), 0.0]
    assert reward_v2(None) is None


def test_a_rated_bit_updates_the_director_with_the_rating_not_the_line_mean(tmp_path):
    # a dead middle with a strong closer is still a high bit
    d = fresh()
    rows = go(tmp_path, Rater([0, 0, 0, 0, 3], [3]), d)
    ends = [r for r in rows if r["event"] == "bit_end"]
    assert [r["reward"] for r in ends] == [1.0, 1.0] and {r["reward_from"] for r in ends} == {"bit_label"}
    assert ends[0]["reward_version"] == 2 and ends[0]["n_labels"] == 5
    assert reward_v1([0, 0, 0, 0, 3]) < 1.0
    labels = [r for r in rows if r["event"] == "bit_label"]
    assert [(r["bit"], r["level"], r["key"], r["source"]) for r in labels] == [(0, 3, "W", "button"), (1, 3, "W", "button")]
    # live and replay take the same arithmetic: the replay of this log reaches the same matrices
    assert same(d, load_director([rows], seed=1))


def test_the_rating_is_asked_after_the_last_line_with_its_own_timeout(tmp_path):
    src = Rater([3], [2])
    rows = go(tmp_path, src)
    assert src.asked == [(0, REACTION.bit_label_timeout_s), (1, REACTION.bit_label_timeout_s)]
    kinds = [r["event"] for r in rows]
    first_end = kinds.index("bit_end")
    assert kinds[first_end - 1] == "bit_label" and kinds[first_end - 2] == "gap"
    assert kinds.count("reaction") == 10


def test_a_timeout_means_no_update_even_with_five_line_labels(tmp_path):
    class Spy(EpsilonSoft):
        updates = 0

        def update(self, obs, action, reward):
            Spy.updates += 1
            super().update(obs, action, reward)
    d = Spy(LinUCB(prior_means(ENV, "uniform")), EPSILON, len(ENV.modes), seed=1)
    rows = go(tmp_path, Rater([3, 3, 3, 3, 3], [None]), d)
    assert Spy.updates == 0 and same(d, fresh())
    ends = [r for r in rows if r["event"] == "bit_end"]
    assert [r["reward"] for r in ends] == [None, None] and ends[0]["n_labels"] == 5
    assert [r["level"] for r in rows if r["event"] == "bit_label"] == [None, None]
    assert same(load_director([rows], seed=1), fresh())  # replay does not fall back to the mean either


def test_last_press_wins_within_the_hold(tmp_path):
    class Changes(Rater):
        holds = 0

        async def bit_hold(self, bit, seconds, clock):
            self.holds += 1
            return (0, "D", 2.0) if self.holds == 1 else None
    rows = go(tmp_path, Changes([3], [3]), n_bits=1)
    assert [r["level"] for r in rows if r["event"] == "bit_label"] == [3, 0]
    assert [r["reward"] for r in rows if r["event"] == "bit_end"] == [0.0]
    assert [b["reward"] for b in finished_bits([rows], room="live")] == [0.0]


def test_no_line_played_means_no_rating_is_asked(tmp_path):
    class RejectAll:
        def check(self, text, age):
            return type("V", (), {"ok": False, "reason": "no"})()
    src = Rater([3], [3])
    rows = go(tmp_path, src, safety=RejectAll())
    assert src.asked == [] and "bit_label" not in {r["event"] for r in rows}


def rated_rows(tmp_path, bit_levels, label):
    """One bit whose lines scored `bit_levels`, rated `label` (a level, None for a timeout, or "none" for no row)."""
    log = SessionLog(tmp_path)
    log.write("show_start", room="live", **START)
    log.write("bit_decision", bit=0, obs={"t": 0, "n_bits": 8, "context": CTX, "last_mode": None},
              scores={m: 0.0 for m in ENV.modes}, greedy=ENV.modes[0], action=ENV.modes[0],
              probs={m: 1 / 6 for m in ENV.modes})
    for joke, level in enumerate(bit_levels):
        react(log, 0, joke, level)
    if label != "none":
        log.write("bit_label", bit=0, source="button", level=label, key=KEYS.get(label), latency_s=1.0)
    log.write("bit_end", bit=0, n_labels=len(bit_levels), reward_version=1, reward=None)
    log.write("show_end", status="finished")
    return read_session(log.path)


def test_replay_uses_the_bit_label_when_the_log_has_one_and_the_line_mean_otherwise(tmp_path):
    lines = [0, 0, 0, 0, 3]
    assert bit_reward(rated_rows(tmp_path, lines, 3), 0) == 1.0
    assert bit_reward(rated_rows(tmp_path, lines, 1), 0) == pytest.approx(1 / 3)
    assert bit_reward(rated_rows(tmp_path, lines, None), 0) is None  # a timeout is not "no row"
    assert bit_reward(rated_rows(tmp_path, lines, "none"), 0) == reward_v1(lines)  # an old log keeps its meaning
    assert not same(load_director([rated_rows(tmp_path, lines, 3)], seed=0), fresh(0))


def test_the_last_button_rating_wins_over_a_later_other_source(tmp_path):
    rows = rated_rows(tmp_path, [1] * 5, 2)
    extra = [{**rows[0], "event": "bit_label", "bit": 0, "source": s, "level": lv, "key": None, "latency_s": 0.1}
             for s, lv in (("button", 0), ("detector", 3))]
    at = max(i for i, r in enumerate(rows) if r["event"] == "bit_label") + 1
    assert bit_reward(rows[:at] + extra + rows[at:], 0) == 0.0


def test_a_sim_room_rates_a_bit_as_its_rounded_mean_line_level(tmp_path):
    room = SimRoom(CTX, 0)
    room.begin_bit(0)
    mean = sum(room._levels) / len(room._levels)
    level, key, _ = asyncio.run(room.bit_label(0, 10.0))
    assert level == int(mean + 0.5) and KEYS[level] == key
    rows = go(tmp_path, SimRoom(CTX, 3), room="sim")
    assert {r["source"] for r in rows if r["event"] == "bit_label"} == {"sim"}
    for end in (r for r in rows if r["event"] == "bit_end"):
        label = next(r for r in rows if r["event"] == "bit_label" and r["bit"] == end["bit"])
        assert end["reward"] == label["level"] / 3


def _text(msg):
    return {"type": "websocket.receive", "text": json.dumps(msg)}


def test_the_audience_tag_defaults_to_self_in_the_start_message():
    base = {"type": "start", "context": CTX, "room": "live", "operator": "op"}
    assert parse(_text(base))["audience"] == "self"
    assert parse(_text({**base, "audience": "room"}))["audience"] == "room"
    with pytest.raises(ProtocolError):
        parse(_text({**base, "audience": "crowd"}))


def test_show_start_logs_the_audience(tmp_path):
    def start_row(rows):
        return next(r for r in rows if r["event"] == "show_start")
    assert start_row(go(tmp_path / "a", Rater([3], [3]), n_bits=1))["audience"] == "self"
    assert start_row(go(tmp_path / "b", Rater([3], [3]), n_bits=1, audience="room"))["audience"] == "room"


def test_the_bit_label_message_takes_the_same_keys_as_a_reaction():
    assert parse(_text({"type": "bit_label", "bit": 2, "key": "K"})) == {"type": "bit_label", "bit": 2, "key": "K"}
    with pytest.raises(ProtocolError):
        parse(_text({"type": "bit_label", "bit": 2, "key": "Q"}))
