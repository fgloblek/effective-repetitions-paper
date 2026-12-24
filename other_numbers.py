# Copyright (C) 2026 Fran Globlek
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The remaining numbers of the text: 1/r^2 = 1 + cN, slow lifts, the dose with lowering, what the data say about the
fast recovery time, two blocks of rest-pause, the size of a load drop, the pause that one more repetition needs, two trials
of drop sets by hand, a week of training (Table 2), growth with slow lifts, and the size of a study with two limbs. Writes
results/other_numbers.json."""
import json
import pathlib
from dataclasses import replace
from math import exp, log, sqrt

import numpy as np
import pandas as pd

from fit import evaluate
from link import one_set
from model import hand
from model.bar_speed import MEN, WOMEN_2025
from model.muscle import DOSE_LIFT, FAILED, T_LIFT, Lifter, Params
from model.sets import PRESETS, run, straight_goal

here = pathlib.Path(__file__).resolve().parent
P = replace(Params(), **json.load(open(here / "results" / "parameters.json"))["parameters"])


def rows(b, n):
    q = b.muscle.lift(b.rm_load(n) * b.rm)["rows"]
    return q[q[:, FAILED] == 0]


def three_quarters(d):
    "last part of the repetitions that carries three quarters of the dose"
    return float(np.interp(.75, np.concatenate([[0], np.cumsum(d[::-1]) / d.sum()]), np.arange(len(d) + 1)) / len(d))


def by_hand(h, loads, rests):
    "seconds and dose of sets to failure at the given loads"
    state, seconds, dose = h.fresh, 0., 0.
    for k, w in enumerate(loads):
        if k:
            state, seconds = h.rest(state, rests[k - 1]), seconds + rests[k - 1]
        table, _, state = h.do(w, state)
        dose += sum(q[3] for q in table)
        seconds += sum(q[0] + (0 if q[4] else q[1]) for q in table)
    return dict(seconds=seconds, dose=dose / h.fresh_set())


def shortest_pause(b, w, state):
    "seconds until one more repetition is possible"
    lo, hi = 0., 120.
    for _ in range(12):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if b.count(w, b.rest(state, mid), 1) >= 1 else (mid, hi)
    return hi


def session(b, sets):
    "dose in fresh sets of a session: (repetitions, seconds of rest before the set), each to failure at the load that allows them"
    state, dose = b.fresh, 0.
    for reps, rest in sets:
        state, lo, hi = b.rest(state, rest), .2, 1.
        for _ in range(14):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if b.count(mid, state) >= reps + .5 else (lo, mid)
        table, _, state = b.do(lo, state)
        dose += sum(q[3] for q in table)
    return dose / b.fresh_set()


def programs(b):
    """The programs compared with Table 2, in fresh sets a week for the chest, with the repetitions and rests of the sources.
    Trudel: one rest-pause set 75 to 92 times a year. Stevenson, three volume tiers: loading sets of 6 to 12 with 90 s of
    rest, pump sets of 15 to 25 in turn with the back, Muscle Rounds with 5 to 10 min. McDonald, twice a week: four sets of 6
    to 8 with 3 min and two or three of 12 to 15 with 1 min. Mentzer, Heavy Duty every four days: one or two supersets of flyes
    and incline press and two sets of dips, 6 to 8 repetitions, resting only to catch breath. Jones, The Ideal Workout: dips
    and a machine on Monday and Wednesday, bench press and a machine on Friday. Mentzer's later routine is given in sets."""
    one = run(b, PRESETS["restpause"], blocks=1).dose
    rounds = lambda k: run(b, replace(PRESETS["musclerounds"], rest=450), blocks=k).dose
    tier = lambda load, pump, k: session(b, [(9, 90)] * load) + session(b, [(20, 120)] * pump) + rounds(k)
    heavy_duty = lambda k, rest: 7 / 4 * session(b, [(7, rest), (7, 4)] * k + [(7, rest)] * 2)
    return dict(trudel=[n / 52 * one for n in (75, 92)], stevenson=[tier(1, 1, 1), tier(2, 2, 2), tier(4, 2, 3)],
                mcdonald=[2 * session(b, [(7, 180)] * 4 + [(13, 60)] * k) for k in (2, 3)], heavy_duty=[heavy_duty(1, 60), heavy_duty(2, 120)],
                jones=2 * session(b, [(15, 0), (12, 180)]) + session(b, [(10, 0), (8, 180), (6, 180), (10, 180), (8, 180)]), mentzer_later_sets=2 * 7 / 16)


def week(b, goal, muscles=8):
    """Table 2: a week of training for eight muscles with 1, 2 and 4 times the goal of Fig. 3. Growth is 0.402 ln(1 + dose),
    minutes are sets and rests only. Straight sets are done three at a time, the others one at a time: 1.5, 3 and 6 sets of
    rest-pause and 1, 2 and 4 of the other two."""
    plan = lambda sessions, s: dict(dose=sessions * s.dose, growth=.402 * log(1 + sessions * s.dose), minutes=muscles * sessions * s.minutes)
    fig3 = {k: run(b, PRESETS[k], goal=goal) for k in ("straight3", "restpause", "pitt", "singles6")}
    one = run(b, PRESETS["restpause"], blocks=1)
    table = {name: dict(goal=n * goal, growth=.402 * log(1 + n * goal), of_twenty_sets=.402 * log(1 + n * goal) / (.335 * log(21)), straight=plan(n, fig3["straight3"]),
                        pitt=plan(n, fig3["pitt"]), singles6=plan(n, fig3["singles6"])) for name, n in (("low", 1), ("good", 2), ("high", 4))}
    table["low"]["restpause"], table["good"]["restpause"], table["high"]["restpause"] = (plan(n, one) for n in (1.5, 3, 6))
    return dict(table=table, one_rest_pause_set=dict(dose=one.dose, minutes=one.minutes), two_rest_pause_sets_every_five_days=plan(7 / 5, fig3["restpause"]), programs=programs(b))


def people(goal, part=.2, weeks=10):
    """people who train one limb in each of two ways, two sessions a week at the goal of Fig. 3, so that a difference of this part
    of the growth is seen with a power of 80%; the spread between legs is that of data/legs.csv"""
    one, four = (100 * np.log1p(pd.read_csv(here / "data" / "legs.csv")[c].to_numpy() / 100) / weeks for c in ("one_set", "four_sets"))
    sd, growth = (four - one).std(ddof=1), .402 * log(1 + 2 * goal)
    return dict(sd=sd, growth=growth, people=((1.96 + .84) * sd / (part * growth)) ** 2)


if __name__ == "__main__":
    out, b = {}, Lifter(P)
    law = lambda table: [(1 / (1 - loss / 100) ** 2 - 1) / N for N, loss, _ in table.values()]
    men, women = np.concatenate([law(t) for t in MEN.values()]), np.array(law(WOMEN_2025))
    c = men.mean()
    out["speed at failure"] = dict(men=c, men_sd=men.std(ddof=1), women=women.mean(), women_sd=women.std(ddof=1), last_five_in_slowest_lifts=2 * (sqrt(1 + 5 * c) - 1) / c)

    out["force in slow lifts"] = {}
    for n in (10, 20):
        q, s = rows(b, n), rows(Lifter(replace(P, lift_time=2.)), n)
        f = lambda x: x[:, DOSE_LIFT] / x[:, T_LIFT]
        out["force in slow lifts"][f"{n}RM"] = dict(first=f(s)[0] / f(q)[0], last=f(s)[-1] / f(q)[0], last_with_maximal_intent=f(q)[-1] / f(q)[0])

    out["three quarters of the dose"] = {f"{n}RM": dict(lifting=three_quarters(rows(b, n)[:, DOSE_LIFT]), with_lowering=three_quarters(np.array([b.dose(x) for x in rows(b, n)]))) for n in (6, 8, 10, 12, 15, 20, 25, 30)}

    out["cost per second, first lift over last"] = {}
    for w in (.8, .7, .6, .5):
        T, _, C = one_set(b, w)
        k = (C[:, 0] - C[:, 1]) / T
        out["cost per second, first lift over last"][str(w)] = k[0] / k[-1]

    out["fast recovery time"] = {}
    for t in (8., 11., 15., P.tau_F, 25., 30.):
        loss, fit = evaluate(replace(P, tau_F=t))
        out["fast recovery time"][f"{t:.1f} s"] = dict(loss=loss, triples_10_s=fit["triples"][1][1], best_pause={str(s): hand.best_pause(s, t) for s in (2, 4)})
    cost = lambda p, s: (p + s) / (1 - exp(-p / P.tau_F))
    best = hand.best_pause(2, P.tau_F)
    flat = [p for p in np.arange(1, 30, .05) if cost(p, 2) < 1.05 * cost(best, 2)]
    out["flat optimum for s = 2 s"] = [flat[0], flat[-1]]

    goal = straight_goal(b)
    out["two blocks"] = {k: dict(minutes=(r := run(b, PRESETS[k], blocks=2)).minutes, share_of_the_goal=r.dose / goal) for k in ("restpause", "myoreps")}

    out["size of a load drop, minutes to the goal"] = {k: {f"{100 * d:g}%": run(b, replace(PRESETS[k], too_long_drop=d), goal=goal).minutes for d in (.05, .075, .10, .125, .15, .20, .25)}
                                                       for k in ("singles6", "doubles10", "doubles8")}

    out["pause for one more repetition"] = {}
    for n in (6, 8, 10, 12, 15, 20):
        w = b.rm_load(n)
        state = b.do(w, None)[2]
        first = shortest_pause(b, w, state)
        for _ in range(4):
            state = b.do(w, b.rest(state, 20))[2]
        out["pause for one more repetition"][f"{n}RM"] = dict(after_a_set_to_failure=first, after_four_more_mini_sets=shortest_pause(b, w, state))

    h = hand.Lifter(lowering=2.)
    w = h.rm_load(12)
    out["drop sets by hand"] = {
        "Fink et al. 2018, 145 s": by_hand(h, [w, .8 * w, .64 * w, .512 * w], [3] * 3), "Fink et al. 2018, straight sets, 316 s": by_hand(h, [w] * 3, [90] * 2),
        "Ozaki et al. 2018, 2.1 min": by_hand(h, [.8, .65, .5, .4, .3], [3] * 4), "Ozaki et al. 2018, straight sets, 6.8 min": by_hand(h, [.8] * 3, [180] * 2)}
    out["week"] = week(b, goal)
    slow = json.load(open(here / "results" / "numbers.json"))["slow_lifts"]
    out["growth from ten weekly sets, slow over fast lifts"] = {k: log(1 + 10 * slow[k]["dose"]) / log(11) for k in ("10RM, 2 s", "20RM, 2 s")}
    out["people for a difference of a fifth"] = people(goal)
    json.dump(out, open(here / "results" / "other_numbers.json", "w"), indent=1, default=float)
    print(json.dumps(out.pop("week"), indent=1, default=float))
    for k, v in out.items():
        print(k, json.dumps(v, default=lambda x: float(x)) if not isinstance(v, dict) else "")
        if isinstance(v, dict):
            for a, q in v.items():
                print("  ", a, {i: round(float(j), 3) if not isinstance(j, dict) else {m: round(n, 1) for m, n in j.items()} for i, j in q.items()} if isinstance(q, dict) else round(float(q), 3))
