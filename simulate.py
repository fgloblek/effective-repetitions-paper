# Copyright (C) 2026 Fran Globlek
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every simulated number of the paper. Writes results/numbers.json, about three minutes.

The goal is the dose of three straight 10RM sets to failure with three minutes of rest. The unit of dose is one fresh
10RM set to failure.
"""
import json
import pathlib
from dataclasses import replace
from math import exp, log

import numpy as np

from data.calibration import LOSS_AT_FAILURE, PERCENT_DONE
from model.bar_speed import done, share
from model.muscle import DOSE_LIFT, DOSE_LOWER, FAILED, T_LIFT, T_LOWER, Lifter, Muscle, Params
from model.sets import PRESETS, TOLERANCE, SetType, blocks_needed, run, straight_goal

here = pathlib.Path(__file__).resolve().parent
load = lambda name: replace(Params(), **json.load(open(here / "results" / name))["parameters"])
P, P_WITHOUT = load("parameters.json"), load("parameters_without_trial.json")
OUT = {}
r2 = lambda x, y: 1 - ((y - np.polyval(np.polyfit(x, y, 1), x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()


class LiftingOnly(Lifter):
    "counts the dose of the lifting phase only"
    def dose(self, row):
        return 0.0 if row[FAILED] else float(row[DOSE_LIFT])


class Capped(Lifter):
    "a lift counts for at most 2.5 seconds"
    def dose(self, row):
        return 0.0 if row[FAILED] else float(row[DOSE_LIFT] * min(1.0, 2.5 / row[T_LIFT]) + row[DOSE_LOWER])


def lifts(muscle, L):
    "completed repetitions of a set to failure: seconds per lift, dose of the lift, dose of lift and lowering"
    q = muscle.lift(L)["rows"]
    q = q[q[:, FAILED] == 0]
    return q[:, T_LIFT], q[:, DOSE_LIFT], q[:, DOSE_LIFT] + q[:, DOSE_LOWER]


def single_sets(b):
    "force and duration during a set, and Eqs. 2 and 3 against the full model"
    T, I, _ = lifts(b.muscle, b.rm_load(10) * b.rm)
    F = I / T
    print(f"10RM set: load {b.rm_load(10):.3f} of 1RM, last lift {T[-1] / T[0]:.2f} times longer than the first, "
          f"force per fiber {100 * (F[-1] / F[0] - 1):+.0f}%")
    OUT["set_of_ten"] = dict(seconds=T.tolist(), force=F.tolist())
    OUT["loads"] = {}
    for w in (.85, .8, .75, .7, .65, .6, .55, .5):
        T, I, _ = lifts(b.muscle, w * b.rm)
        n, r, F, v = len(T), T[0] / b.p.T_F, I / T, 1 / T
        middle = np.cumsum(T) - T / 2
        diff = max(abs(I[-m:].sum() / I.sum() - share(m, n, r)) for m in (1, 3, 5) if m <= n)
        OUT["loads"][str(w)] = dict(n=n, r=r, force_drop=100 * (1 - F[-1] / F[0]), longer=T[-1] / T[0], eq3=diff,
                                    r2_speed_time=r2(middle, v), r2_speed2_reps=r2(np.arange(1, n + 1), v ** 2),
                                    dose_against_time=max(abs(I[-j:].sum() / I.sum() - T[-j:].sum() / T.sum()) for j in range(1, n)))
    print("Eq. 3 against the full model, largest difference", round(max(q["eq3"] for q in OUT["loads"].values()), 3))
    e = []
    for w in LOSS_AT_FAILURE:
        T, _, _ = lifts(b.muscle, w * b.rm)
        v = 1 / T
        loss, n = 1 - v / v.max(), b_count(b, w)
        for q in PERCENT_DONE:
            if q / 100 < loss[-1]:
                j = int(np.argmax(loss >= q / 100))
                k = 1.0 if j == 0 else j + (q / 100 - loss[j - 1]) / (loss[j] - loss[j - 1])
                e.append(100 * (k / n - done(q / 100, 1 - loss[-1])))
    OUT["eq2_rms"] = float(np.sqrt(np.mean(np.square(e))))
    print(f"Eq. 2 against the full model, root mean square {OUT['eq2_rms']:.1f} points over {len(e)} values")


def b_count(b, w):
    from fit import count
    return max(count(b.muscle.lift(w * b.rm), b.p.T_F) - 0.5, 1.0)


def pauses(tau):
    "Eq. 4: the best pause and the extra time of others"
    cost = lambda p, s: (p + s) / (1 - exp(-p / tau))
    OUT["pause"] = {}
    for s in (2, 4):
        lo, hi = 0.0, 5.0
        for _ in range(80):
            x = (lo + hi) / 2
            lo, hi = (x, hi) if exp(x) - 1 - x < s / tau else (lo, x)
        best = lo * tau
        OUT["pause"][str(s)] = dict(best=best, extra={str(p): 100 * (cost(p, s) / cost(best, s) - 1) for p in (3, 4, 5, 6, 8, 10, 12, 15, 20, 30)})
        print(f"handling {s} s: best pause {best:.1f} s, 15 s take {OUT['pause'][str(s)]['extra']['15']:.0f}% longer")


def set_types(b):
    "Fig. 3"
    goal = straight_goal(b)
    straight = run(b, PRESETS["straight3"], goal=goal).minutes
    OUT["goal"], OUT["types"] = goal, {}
    print(f"goal {goal:.3f} fresh sets, {straight:.2f} min")
    for key, s in PRESETS.items():
        o, (n, doses) = run(b, s, goal=goal), blocks_needed(b, s, goal)
        OUT["types"][key] = dict(minutes=o.minutes, lift=o.total("rep", "lift"), lower=o.total("rep", "lower"), failed=o.total("failed", "lift"),
                                 pause=o.total("pause"), rest=o.total("rest"), reps=o.reps, blocks=n, doses=doses, gap=s.rest)
        print(f"  {s.name:32s} {o.minutes:5.2f} min  {straight / o.minutes:4.2f} times faster  blocks {n:.2f}  one block {doses[0]:.2f}")
    exact = {k: run(b, s, goal=goal / (1 - TOLERANCE) * (1 - 1e-9)).minutes - OUT["types"][k]["minutes"] for k, s in PRESETS.items()}
    OUT["minutes_saved_by_tolerance"] = exact
    print("  minutes saved by the 2.5% margin:", {k: round(float(v), 2) for k, v in exact.items() if v > .005})


def matched(b):
    "the same repetitions with and without pauses"
    unit = b.fresh_set()

    def session(w, sets, group, reps, pause, rest):
        state, dose = None, 0.0
        for k in range(sets):
            if k:
                state = b.rest(state, rest)
            left = reps
            while left > 0:
                rows, n, state = b.do(w, state, min(group, left))
                dose += sum(q[3] for q in rows)
                if n < min(group, left):
                    break
                left -= group
                if left > 0:
                    state = b.rest(state, pause)
        return dose / unit
    OUT["matched"] = {}
    for w in (.74, .76, .78, .80, .82):
        OUT["matched"][f"4x5 {w}"] = session(w, 4, 1, 5, 30, 180) / session(w, 4, 5, 5, 0, 300)
    for w, n in ((.55, 10), (.60, 8), (.65, 6)):
        OUT["matched"][f"3x{n} {w}"] = session(w, 3, 2, n, 30, 120) / session(w, 3, n, n, 0, 120)
    print("dose with pauses at the same repetitions:", {k: round(v, 2) for k, v in OUT["matched"].items()})


def trial(b, bar_path=.40, load=.70):
    "Bradshaw et al. 2026: three sets to failure against myo-reps. Session times, doses and slow repetitions."
    unit = b.fresh_set()
    out = {}
    for name in ("straight", "myo-reps"):
        state, seconds, dose, reps, speeds = None, 0.0, 0.0, [], []

        def lift(n):
            nonlocal state, seconds, dose
            r = b.muscle.lift(load * b.rm, state, n)
            state, ok = r["state"], r["rows"][:, FAILED] == 0
            seconds += r["t"]
            reps.append(int(ok.sum()))
            dose += sum(b.dose(q) for q in r["rows"]) / unit
            speeds.extend(bar_path / r["rows"][ok, T_LIFT])
            return ok.all()

        def rest(s):
            nonlocal state, seconds
            state, seconds = b.rest(state, s), seconds + s
        if name == "straight":
            for k in range(3):
                if k:
                    rest(120.0)
                lift(-1)
        else:
            lift(-1)
            n = 2 if reps[0] <= 8 else 3 if reps[0] <= 12 else 4 if reps[0] <= 16 else 5
            for k in range(5):
                rest(40.0 if k == 0 else 20.0)
                if not lift(-1 if k == 4 else n):
                    break
        out[name] = dict(reps=reps, seconds=float(seconds), dose=dose, slow=int(sum(v < .3 for v in speeds)))
    out["less_growth"] = 1 - log(1 + 6 * out["myo-reps"]["dose"]) / log(1 + 6 * out["straight"]["dose"])
    return out


def trials():
    OUT["trial"] = {}
    for name, p in (("without the trial", P_WITHOUT), ("with the trial", P)):
        for speed, path in ((.3, .40), (.2, .40), (.3, .45)):
            o = OUT["trial"][f"{name}, lowering {0.6 / speed:.0f} s, path {path} m"] = trial(Lifter(replace(p, lower_speed=speed)), path)
            print(f"  fit {name}, lowering {0.6 / speed:.0f} s, path {path} m: straight {o['straight']['reps']} {o['straight']['seconds']:.0f} s, "
                  f"myo-reps {o['myo-reps']['reps']} {o['myo-reps']['seconds']:.0f} s, {100 * o['less_growth']:.0f}% less growth")


def sensitivity(b):
    "thirteen variants of the model, the ratio of the fatigue rates and the fit without the trial"
    changes = {"fast recovery 11 s": dict(tau_F=11.), "fast recovery 30 s": dict(tau_F=30.), "slow recovery 120 s": dict(tau_M=120.),
               "slow recovery 360 s": dict(tau_M=360.), "theta 0.35": dict(theta=.35), "theta 0.6": dict(theta=.6), "beta 0": dict(beta=0.),
               "beta 0.5": dict(beta=.5), "longest lift 2.5 s": dict(T_F=2.5), "longest lift 4.5 s": dict(T_F=4.5), "lowering 2 s": dict(lower_speed=.3)}
    variants = {k: Lifter(P, **c) for k, c in changes.items()}
    variants.update({"lifting only": LiftingOnly(P), "a lift counts for 2.5 s at most": Capped(P)})
    others = {"as in the paper": b, "fit without the trial": Lifter(P_WITHOUT), "fatigue ratio 3": Lifter(P, slow_ratio=1 / 3),
              "fatigue ratio 5": Lifter(P, slow_ratio=1 / 5)}
    faster, whole = {}, {}
    for name, v in {**others, **variants}.items():
        goal = straight_goal(v)
        minutes = {k: run(v, s, goal=goal).minutes for k, s in PRESETS.items()}
        faster[name] = {k: minutes["straight3"] / m for k, m in minutes.items()}
        if name in variants:
            whole[name] = {k: next(n for n in range(1, 9) if run(v, PRESETS[k], blocks=n).dose >= goal * (1 - TOLERANCE))
                           for k in ("pitt", "musclerounds", "myoreps", "restpause")}
    OUT["faster"], OUT["whole_blocks"] = faster, whole
    OUT["faster_range"] = {k: [min(faster[v][k] for v in variants), max(faster[v][k] for v in variants)] for k in PRESETS}
    print("times faster than straight sets in 13 variants:", {k: [round(float(x), 1) for x in v] for k, v in OUT["faster_range"].items()})
    print("blocks needed in the 13 variants:", {k: [whole[v][k] for v in variants] for k in ("pitt", "myoreps", "restpause")})
    OUT["last_five"] = {}
    for ratio in (3, 3.5, 5):
        v = Lifter(P, slow_ratio=1 / ratio)
        _, I, _ = lifts(v.muscle, v.rm_load(10) * v.rm)
        OUT["last_five"][str(ratio)] = float(I[-5:].sum() / I.sum())
    print("share of the last five repetitions with fatigue ratios 3, 3.5, 5:", [round(v, 3) for v in OUT["last_five"].values()])


def other_exercise():
    "resistance curve 1 + x, hardest at the top, and a hold of one second there"
    keys = ("singles6", "doubles10", "pitt", "musclerounds", "myoreps", "restpause", "straight2", "straight3")
    OUT["curves"] = {}
    for name, curve in (("2 - x", dict(b0=2., b1=-1.)), ("1 + x", dict(b0=1., b1=1.))):
        a, h = Lifter(P, **curve), Lifter(P, hold_top=1., **curve)
        w = a.rm_load(10)
        T, I, _ = lifts(a.muscle, w * a.rm)
        eq3 = max(abs(I[-m:].sum() / I.sum() - share(m, len(T), T[0] / P.T_F)) for m in (1, 3, 5))
        plain, held = a.do(w, None), h.do(w * a.rm / h.rm, None)
        goal, unit = straight_goal(a), a.fresh_set()
        top = P.length_top
        minutes = {k: [run(v, PRESETS[k], goal=goal, unit=unit).minutes for v in (a, h)] for k in keys}
        OUT["curves"][name] = dict(minutes=minutes, eq3=eq3, dose_with_hold=sum(q[3] for q in held[0]) / sum(q[3] for q in plain[0]), reps=[plain[1], held[1]],
                                   demand_at_top=w * a.rm / a.muscle.W * (curve["b0"] + curve["b1"]) / exp(-(top - 1) ** 2 / .45))
        o = OUT["curves"][name]
        print(f"B = {name}: a hold of 1 s changes the dose of a 10RM set by {100 * (o['dose_with_hold'] - 1):+.0f}%, demand at the top {o['demand_at_top']:.2f}; minutes with "
              f"and without:", {k: f"{v[1]:.1f}/{v[0]:.1f}" for k, v in minutes.items()})


def slow_lifts(b):
    "lifts of one and two seconds against maximal intent, same load"
    OUT["slow_lifts"] = {}
    for n in (10, 20, 30):
        L, fast = b.rm_load(n) * b.rm, None
        for seconds in (0., 1., 2.):
            _, _, I = lifts(Muscle(replace(P, lift_time=seconds)), L)
            fast = fast or I.sum()
            OUT["slow_lifts"][f"{n}RM, {seconds:g} s"] = dict(reps=len(I), dose=float(I.sum() / fast), last_five=float(I[-5:].sum() / I.sum()))
    print("dose of slow lifts against fast ones:", {k: round(v["dose"], 2) for k, v in OUT["slow_lifts"].items()})


if __name__ == "__main__":
    b = Lifter(P)
    single_sets(b)
    pauses(P.tau_F)
    set_types(b)
    matched(b)
    trials()
    other_exercise()
    slow_lifts(b)
    sensitivity(b)
    json.dump(OUT, open(here / "results" / "numbers.json", "w"), indent=1)
