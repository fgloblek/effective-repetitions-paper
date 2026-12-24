# Copyright (C) 2026 Fran Globlek
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Effective repetitions by hand: the closed formulas of the paper and one short rule for sets with pauses.

Everything here can be checked with a pocket calculator. Only the standard library is needed.

ONE SET (Eqs. 2 and 3). The bar loses the same speed in every second of lifting, so its squared speed falls linearly
with the repetitions. With N repetitions to failure and r = (speed at failure) / (speed of the first repetition),

    share of the dose in the last m repetitions   S(m) = (sqrt(r^2 + (1 - r^2) m/N) - r) / (1 - r).

MANY SETS WITH PAUSES (Appendix E of the paper). Let D be the part of a fresh set to
failure that is used up. For a load w (a share of the 1RM) with N possible repetitions

    repetitions left        N ((r + (1 - r)(1 - D))^2 - r^2) / (1 - r^2)            Eq. 3 read backwards
    dose of a repetition    how much D grows
    seconds per lift        2 T_F r / (R before + R after),   R = r + (1 - r)(1 - D)
    strength lost           x = X D (1 + q - q D),   with X such that x = 1 - w when one repetition is left
    a failed attempt        costs as much strength as T_F seconds of lifting at failure, X (1 - q)(1 + r) / (2 N r)
    pause of p seconds      x = x_fast + x_slow + x_lasting; the first two shrink by exp(-p / tau_F), exp(-p / tau_M)

After a pause or a change of load D follows from x with the quadratic formula.
"""
from dataclasses import dataclass, replace
from math import exp, floor, log, sqrt


# ------------------------------------------------------------------------------------------------ one set
def share(m, N, r):
    """Eq. 3: share of the dose of a set to failure that sits in its last m repetitions."""
    m = min(max(m, 0.0), N)
    return (sqrt(r * r + (1 - r * r) * m / N) - r) / (1 - r)


def repetitions_done(velocity_loss, r):
    """Eq. 2: share of the possible repetitions that are done when the bar has lost this share of its speed."""
    q = velocity_loss
    return (2 * q - q * q) / (1 - r * r)


def effective_repetitions(N, r, part=0.75):
    """How many of the last repetitions carry this part of the dose. The inverse of Eq. 3."""
    return N * ((part + r * (1 - part)) ** 2 - r * r) / (1 - r * r)


def set_value(reps, reserve, r):
    """Worth of a set that stops with `reserve` repetitions left, as a fraction of a set to failure."""
    return 1 - share(reserve, reps + reserve, r)


# ------------------------------------------------------------------------------------------------ one pause
def best_pause(handling, tau_F=19.395525925550487):
    """Eq. 4: the pause that restores the most per second when each pause also costs `handling` seconds,
    e^x - 1 - x = handling / tau_F with x = pause / tau_F. Newton's method."""
    if handling <= 0:
        return 0.0
    a = handling / tau_F
    x = sqrt(2 * a)                                       # exact for short pauses
    for _ in range(30):
        x -= (exp(x) - 1 - x - a) / (exp(x) - 1)
    return x * tau_F


# ------------------------------------------------------------------------------------------------ growth
def growth(effective_sets_per_week):
    """Eq. 6: growth of muscle size in % per week, the average of 61 training studies."""
    return 0.335 * log(1 + effective_sets_per_week)


def growth_from_dose(fresh_sets_per_week):
    """The same with the dose of the full model, in fresh 10RM sets per week."""
    return 0.402 * log(1 + fresh_sets_per_week)


# ------------------------------------------------------------------------------------------------ sets with pauses
@dataclass(frozen=True)
class Hand:
    """The numbers of the hand model. The last five are read off the full model during and after one 10RM set."""
    epley: float = 30.0         # load = 1 / (1 + N / 30), the usual repetition table
    speed_slope: float = 13.0   # 1 / r = 1 + 13 (1 - load), from published bar speeds
    T_F: float = 3.6            # seconds, the slowest lift
    lowering: float = 3.0       # seconds
    q: float = 0.40             # early repetitions cost more strength per dose than late ones
    fast: float = 0.44          # shares of the lost strength that recover fast and slowly; the rest lasts
    slow: float = 0.46
    tau_F: float = 14.2         # seconds
    tau_M: float = 182.0


class Lifter:
    """Drop-in replacement for the lifter of the full model: same calls, closed formulas inside.
    A state is (fast, slow, lasting): the three parts of the lost strength, as shares of the fresh strength."""

    fresh = (0.0, 0.0, 0.0)

    def __init__(self, p: Hand = Hand(), **changes):
        self.p = replace(p, **changes)

    # one set
    def rm_load(self, n):
        """The load of an nRM is half way between n and n + 1 possible repetitions, as in the full model."""
        return 1 / (1 + (n + 0.5) / self.p.epley)

    def max_reps(self, load):
        return self.p.epley * (1 / load - 1)

    def r(self, load):
        """Speed at failure over the speed of the first repetition."""
        return 1 / (1 + self.p.speed_slope * (1 - load))

    # strength lost <-> part of a set that is used up
    def cost(self, D):
        return D * (1 + self.p.q * (1 - D))

    def at_failure(self, load):
        """X, the strength lost at the point of failure. Strength is the load for ONE repetition, so 1 - load is lost
        when one repetition is left, and a little more at failure."""
        return (1 - load) / self.cost(1 - share(1, self.max_reps(load), self.r(load)))

    def lost(self, load, D):
        return self.at_failure(load) * self.cost(D)

    def failed_attempt(self, load):
        """Strength that a failed attempt costs: T_F seconds of lifting at failure."""
        r = self.r(load)
        return self.at_failure(load) * (1 - self.p.q) * (1 + r) / (2 * self.max_reps(load) * r)

    def used(self, load, state):
        x, q = sum(state) / self.at_failure(load), self.p.q
        if x >= 1:
            return 1.0
        return x if q == 0 else ((1 + q) - sqrt((1 + q) ** 2 - 4 * q * x)) / (2 * q)

    def count(self, load, state=None, up_to=-1):
        """Repetitions that are left, as a continuous number."""
        r = self.r(load)
        R = r + (1 - r) * (1 - self.used(load, state or self.fresh))
        return self.max_reps(load) * (R * R - r * r) / (1 - r * r)

    def can_do(self, load, state, reps):
        return self.count(load, state) >= reps - 1e-9

    def rest(self, state, seconds):
        fast, slow, lasting = state
        return fast * exp(-seconds / self.p.tau_F), slow * exp(-seconds / self.p.tau_M), lasting

    def do(self, load, state, reps=-1):
        """One set. Returns its repetitions as (seconds up, seconds down, 0, dose, failed), their number, the state."""
        p, state = self.p, state or self.fresh
        left, r = self.count(load, state), self.r(load)
        possible = floor(left + 1e-9)
        n = possible if reps < 0 else min(reps, possible)
        speed = lambda k: sqrt(r * r + (1 - r * r) * max(k, 0.0) / self.max_reps(load))    # with k repetitions left
        D, before, rows = self.used(load, state), speed(left), []
        for k in range(1, n + 1):
            after = speed(left - k)
            rows.append((2 * p.T_F * r / (before + after), p.lowering, 0.0, (before - after) / (1 - r), False))
            before = after
        x = max(0.0, self.lost(load, D + sum(q[3] for q in rows)) - self.lost(load, D))
        if reps < 0 or reps > possible:
            rows.append((p.T_F, 0.0, 0.0, 0.0, True))
            x += self.failed_attempt(load)
        fast, slow, lasting = state
        return rows, n, (fast + p.fast * x, slow + p.slow * x, lasting + (1 - p.fast - p.slow) * x)

    def fresh_set(self, rm=10):
        """Dose of one fresh 10RM set, the unit. It is a little below 1, because whole repetitions leave a rest."""
        return sum(q[3] for q in self.do(self.rm_load(rm), self.fresh)[0])
