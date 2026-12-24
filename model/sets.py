# Copyright (C) 2026 Fran Globlek
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Set types and sessions. Works with any lifter that offers rm_load, count, can_do, do, rest and fresh_set.

A set type is a block that can be repeated. It has a first set and, optionally, mini-sets after short pauses. The
fields of SetType are all that a user has to fill in, and the fourteen types of the paper are PRESETS.
"""
from dataclasses import asdict, dataclass, field
from math import ceil
from typing import List, NamedTuple, Optional, Union

TOLERANCE = 0.025       # repetitions are whole, so a goal counts as reached when less than 2.5% of it is missing
LONGEST_WAIT = 60       # seconds; a mini-set that needs a longer pause is not done
MOST_MINIS = 60


@dataclass(frozen=True)
class SetType:
    name: str = "my set"
    load: str = "10RM"                       # "10RM", or a share of the 1RM such as "75%"
    first: Union[str, int] = "failure"       # first set: "failure", repetitions such as 5, or reserve such as "RIR 1"
    minis: Union[int, str] = 0               # number of mini-sets, or "goal": go on until the goal is reached
    reps: Union[str, int] = "failure"        # repetitions of a mini-set, or "failure"
    reserve: int = 0                         # with a flexible pause: repetitions that must be left after a mini-set
    pause: float = 20                        # seconds before each mini-set
    pause_max: Optional[float] = None        # given: rest from `pause` up to this, as short as the next mini-set allows
    load_change: float = 0.0                 # before each mini-set, -0.10 is a drop of 10%
    too_long_drop: float = 0.0               # if pause_max is not enough: lower the load by this. 0: end the block
    too_long_times: int = 20
    min_reps: int = 0                        # end the block when fewer repetitions are possible
    last_to_failure: bool = False            # the last mini-set goes to failure, unless one has failed before
    fail_drop: float = 0.0                   # after a failed mini-set: lower the load by this
    fail_times: int = 1
    finish: bool = False                     # do the missing repetitions with the lower load, after `drop_pause`
    drop_pause: float = 5
    rest: float = 120                        # seconds between blocks


PRESETS = {
    "singles6": SetType("6RM set + singles, 10% drops", "6RM", "RIR 1", "goal", 1, 0, 3, 10, too_long_drop=0.10),
    "singles8": SetType("singles at 8RM, no drops", "8RM", 1, "goal", 1, 0, 3, 60),
    "doubles10": SetType("10RM set + doubles, 10% drops", "10RM", "RIR 1", "goal", 2, 1, 6, 12, too_long_drop=0.10,
                         too_long_times=2),
    "doubles8": SetType("8RM set + doubles, 10% drops", "8RM", 5, "goal", 2, 1, 6, 12, too_long_drop=0.10,
                        too_long_times=2),
    "pitt": SetType("PITT Force, singles at 10RM", "10RM", 1, 19, 1, 0, 3, 20),
    "drops10": SetType("drop sets, three 10% drops", "10RM", "failure", 3, "failure", pause=5, load_change=-0.10),
    "rounds": SetType("heavier rounds, 6 x 3 at 8RM", "8RM", 3, 5, 3, pause=10, fail_drop=0.15, fail_times=99,
                      finish=True),
    "myoreps": SetType("myo-reps at 15RM, 20 s rests", "15RM", "failure", MOST_MINIS, 5, pause=20, min_reps=2),
    "restpause": SetType("rest-pause at 10RM, 22 s rests", "10RM", "failure", 2, "failure", pause=22),
    "musclerounds": SetType("Muscle Rounds, 6 x 4 at 15RM", "15RM", 4, 5, 4, pause=10, last_to_failure=True,
                            fail_drop=0.20),
    "drops25": SetType("drop sets, two 25% drops", "10RM", "failure", 2, "failure", pause=8, load_change=-0.25),
    "straight3": SetType("straight 10RM, 3 min rests", "10RM", "failure", rest=180),
    "straight2": SetType("straight 10RM, 2 min rests", "10RM", "failure", rest=120),
    "5x5": SetType("5 x 5 at 8RM, 3 min rests", "8RM", 5, rest=180),
}


class Event(NamedTuple):
    kind: str           # "rep", "failed", "pause" (within a block) or "rest" (between blocks)
    block: int
    mini: int           # 0 is the first set
    load: float         # share of the 1RM
    lift: float         # seconds up, or the length of a pause
    lower: float        # seconds down and held
    dose: float

    @property
    def seconds(self):
        return self.lift + (self.lower if self.kind == "rep" else 0.0)


@dataclass
class Session:
    """What happened, up to the goal if there was one. Doses are in fresh sets (one 10RM set to failure)."""
    events: List[Event] = field(default_factory=list)
    reached: bool = True

    def total(self, kind, part="seconds"):
        return sum(getattr(e, part) for e in self.events if e.kind == kind)

    @property
    def dose(self):
        return sum(e.dose for e in self.events)

    @property
    def minutes(self):
        return sum(e.seconds for e in self.events) / 60

    @property
    def reps(self):
        return sum(e.kind == "rep" for e in self.events)

    def table(self):
        """One row per set or mini-set: block, mini, load, pause before it, repetitions, failed, dose."""
        rows, wait = [], 0.0
        for e in self.events:
            if e.kind in ("pause", "rest"):
                wait += e.lift
                continue
            key = (e.block, e.mini, round(e.load, 6))
            if not rows or rows[-1]["key"] != key or wait:
                rows.append(dict(key=key, block=e.block, mini=e.mini, load=e.load, pause=wait, reps=0, failed=False,
                                 dose=0.0))
                wait = 0.0
            rows[-1]["reps"] += e.kind == "rep"
            rows[-1]["failed"] |= e.kind == "failed"
            rows[-1]["dose"] += e.dose
        return [{k: v for k, v in r.items() if k != "key"} for r in rows]


def parse_load(text, lifter):
    text = str(text).strip().upper().replace(" ", "")
    if text.endswith("RM"):
        return lifter.rm_load(float(text[:-2]) if "." in text else int(text[:-2]))
    if text.endswith("%"):
        return float(text[:-1]) / 100
    raise ValueError(f"load {text!r}: write it as '10RM' or '75%'")


def block(lifter, s, state, emit, done):
    """One pass through the set type s. emit(event) books what happens, done() says whether the goal is reached."""
    load = parse_load(s.load, lifter)
    drops_late = drops_fail = 0

    def work(mini, reps):
        nonlocal state
        table, n, state = lifter.do(load, state, reps)
        for up, down, hold, dose, failed in table:
            emit("failed" if failed else "rep", mini, load, up, down + hold, dose)
        return n

    def wait(mini, seconds, kind="pause"):
        nonlocal state
        state = lifter.rest(state, seconds)
        emit(kind, mini, load, seconds, 0.0, 0.0)

    def mini_set(mini, reps):
        """`reps` repetitions, or to failure with -1, and what the set type says about a failure."""
        nonlocal load, drops_fail
        if not s.fail_drop or reps < 0:
            return work(mini, reps)
        left = reps
        while left > 0:
            n = work(mini, left)
            left -= n
            if left > 0:
                if drops_fail >= s.fail_times:
                    return
                load *= 1 - s.fail_drop
                drops_fail += 1
                if not s.finish:
                    return
                wait(mini, s.drop_pause)

    first = str(s.first).strip().upper()
    if first == "FAILURE":
        first = -1
    elif first.startswith("RIR"):
        first = max(1, int(lifter.count(load, state)) - int(first[3:]))
    else:
        first = int(first)
    mini_set(0, first)
    n_minis = MOST_MINIS if s.minis == "goal" else int(s.minis)
    for mini in range(1, n_minis + 1):
        if done():
            return state
        reps = -1 if s.reps == "failure" else int(s.reps)
        pause = s.pause
        if s.pause_max is not None:
            limit = max(s.pause_max, LONGEST_WAIT) if s.too_long_drop else s.pause_max
            while not lifter.can_do(load, lifter.rest(state, pause), max(reps, 1) + s.reserve):
                pause += 1
                if s.too_long_drop and drops_late < s.too_long_times and pause > s.pause_max:
                    load *= 1 - s.too_long_drop
                    drops_late += 1
                    pause = s.pause
                if pause > limit:
                    return state
        if s.load_change:
            load *= 1 + s.load_change
        if s.min_reps and not lifter.can_do(load, lifter.rest(state, pause), s.min_reps):
            return state
        wait(mini, pause)
        if s.last_to_failure and mini == n_minis and not drops_fail:
            reps = -1
        mini_set(mini, reps)
    return state


def run(lifter, s, goal=None, blocks=None, unit=None, most_blocks=15):
    """Repeat the set type s until the goal (in fresh sets) is reached, or for a given number of blocks.
    `unit` is the dose of one fresh set. Give that of another lifter to compare the two on one scale."""
    unit = unit or lifter.fresh_set()
    target = float("inf") if goal is None else goal * (1 - TOLERANCE)
    n_blocks = blocks or (most_blocks if goal is not None else 1)
    events, state, total, now = [], lifter.fresh, 0.0, 0

    def emit(kind, mini, load, lift, lower, impulse):
        nonlocal total
        if total < target:                      # what comes after the goal is not part of the session
            events.append(Event(kind, now, mini, load, lift, lower, impulse / unit))
            total += impulse / unit

    for now in range(1, n_blocks + 1):
        if now > 1:
            state = lifter.rest(state, s.rest)
            emit("rest", 0, 0.0, s.rest, 0.0, 0.0)
        state = block(lifter, s, state, emit, lambda: total >= target)
        if total >= target:
            break
    return Session(events, goal is None or total >= target)


def straight_goal(lifter, sets=3, rm=10, rest=180):
    """The dose of straight sets to failure, in fresh sets: the usual goal."""
    return run(lifter, SetType(load=f"{rm}RM", rest=rest), blocks=sets).dose


def blocks_needed(lifter, s, goal, unit=None, most=8):
    """Blocks that reach the goal, the last one by the share of its dose that is still missing, and all doses."""
    if s.minis == "goal":
        return 1.0, [goal]
    for n in range(1, most + 1):
        events = run(lifter, s, blocks=n, unit=unit).events
        whole = [sum(e.dose for e in events if e.block == k) for k in range(1, n + 1)]
        if sum(whole) >= goal * (1 - TOLERANCE):
            break
    return len(whole) - 1 + min(1.0, (goal - sum(whole[:-1])) / whole[-1]), whole


def from_dict(d):
    """A set type from a dictionary, for example one read from a JSON file."""
    unknown = set(d) - set(SetType.__dataclass_fields__)
    if unknown:
        raise ValueError(f"unknown fields {sorted(unknown)}; allowed are {list(SetType.__dataclass_fields__)}")
    return SetType(**d)


def to_dict(s):
    """The fields that differ from an empty set type."""
    blank = asdict(SetType())
    return {k: v for k, v in asdict(s).items() if v != blank[k]}
