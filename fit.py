# Copyright (C) 2026 Fran Globlek
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fit the nine parameters of the full model to the published data in data/calibration.py.

    python fit.py                    checks the loss of results/parameters.json, a few seconds
    python fit.py --fit 1500         continues the fit from there for at most 1500 seconds
    python fit.py --without-trial    leaves out the trial of myo-reps, with or without --fit

The longest lift T_F is held at 3.6 s and slow units fatigue 3.5 times more slowly than fast ones (Methods).
Repetitions are counted as continuous numbers: whole ones plus the part of the last that squared speed allows.
"""
import argparse
import json
import pathlib
import time
from dataclasses import replace

import numpy as np

from data import calibration as D
from model.muscle import FAILED, T_LIFT, X_FAIL, Muscle, Params

here = pathlib.Path(__file__).resolve().parent
FREE = {            # range of each parameter and whether it is searched on a logarithmic scale
    "k_fat": (0.004, 0.04, True), "theta": (0.2, 0.9, False), "kappa_S": (0.0, 3.0, False), "tau_F": (3.0, 40.0, True),
    "tau_M": (40.0, 900.0, True), "c_H": (0.0, 40.0, False), "beta": (0.0, 1.0, False), "eta": (0.0, 0.08, False),
    "tau_Phi": (2.0, 30.0, True),
}


def count(result, T_F):
    """Continuous number of repetitions of a set to failure."""
    rows, n = result["rows"], result["reps"]
    if len(rows) == 0 or not rows[-1][FAILED]:
        return float(n)
    v_F = 1.0 / T_F
    v_attempt = min(rows[-1][X_FAIL] / T_F, 0.999 * v_F)
    if n == 0:
        return (v_attempt / v_F) ** 2
    v = max(1.0 / rows[-2][T_LIFT], v_F)
    return n + float(np.clip((v * v - v_F * v_F) / (v * v - v_attempt * v_attempt), 0.0, 0.999))


def percent_done(loss, n, threshold):
    """% of n repetitions done when the velocity loss first reaches the threshold."""
    over = np.where(loss >= threshold)[0]
    if len(over) == 0:
        return 100.0
    j = over[0]
    return 100.0 * (1.0 if j == 0 else j + (threshold - loss[j - 1]) / (loss[j] - loss[j - 1])) / n


def evaluate(p, with_trial=True):
    """Sum of squared, weighted differences from the data, and what the model gives for them."""
    m = Muscle(p)
    rm = m.one_rm()
    reps_left = lambda L, state: count(m.lift(L, state), p.T_F)
    loads = sorted({0.955, 0.892, 0.837, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4})
    sweep = {w: m.lift(w * rm) for w in loads}
    reps = {w: count(sweep[w], p.T_F) - 0.5 for w in loads}
    known = np.array([max(reps[w], 0.3) for w in loads])
    load_of = lambda n: float(np.interp(np.log(n), np.log(known)[::-1], np.array(loads)[::-1]))
    errors = []

    def book(group, e):
        errors.append((group, float(e)))

    for w, n in D.REPS.items():
        book("repetitions", (np.log(max(reps[w], 0.3)) - np.log(n)) / 0.08)
    for w, n in D.REPS_HEAVY.items():
        book("repetitions", (np.log(max(reps[w], 0.3)) - np.log(n)) / 0.15)
    losses = {}
    for k, w in enumerate(D.LOSS_LOADS):
        v = np.array([1.0 / q[T_LIFT] for q in sweep[w]["rows"] if not q[FAILED]])
        loss = 100.0 * (1.0 - v / v.max())
        losses[w] = {}
        for threshold, row in D.PERCENT_DONE.items():
            losses[w][threshold] = percent_done(loss, max(reps[w], 1.0), threshold)
            book("velocity loss", (losses[w][threshold] - row[k]) / 8.0)
        losses[w]["at failure"] = float(loss[-1])
        book("velocity loss at failure", (loss[-1] - D.LOSS_AT_FAILURE[w]) / 8.0)

    def sets_to_failure(L, rest, n):
        state, out = m.fresh, []
        for k in range(n):
            if k:
                state = m.rest(state, rest)
            r = m.lift(L, state)
            state = r["state"]
            out.append(count(r, p.T_F) - 0.5)
        return out

    between = []
    for group, table in (("between sets", D.BETWEEN_SETS), ("between light sets", D.BETWEEN_SETS_LIGHT)):
        for n, rest, data in table:
            model = sets_to_failure(load_of(n) * rm, rest, len(data))
            scale = model[0] / data[0]
            for a, b in zip(model[1:], data[1:]):
                book(group, (a / scale - b) / (0.12 * b + 0.6))
            between.append((n, rest, model))

    w = load_of(D.TRIPLES_LOAD)
    first = reps_left(w * rm, m.fresh) - 0.5
    triples = []
    for pause, target, sigma in D.TRIPLES:
        state, total = m.fresh, 0.0
        for j in range(40):
            if j:
                state = m.rest(state, pause)
            left = reps_left(w * rm, state)
            r = m.lift(w * rm, state, reps=3)
            state = r["state"]
            if r["reps"] < 3:
                total += left - 0.5
                break
            total += 3
        triples.append((pause, total))
        book("triples", (total * D.TRIPLES_LOAD / first - target) / sigma)

    w, first_pause, pause, k, target, sigma = D.MYO_REPS
    state, total = m.lift(w * rm)["state"], 0.0
    for j in range(12):
        state = m.rest(state, first_pause if j == 0 else pause)
        left = reps_left(w * rm, state)
        r = m.lift(w * rm, state, reps=k)
        state = r["state"]
        if r["reps"] < k:
            total += max(left - 0.5, 0.0)
            break
        total += k
    if with_trial:
        book("trial of myo-reps", (total - target) / sigma)

    groups = {}
    for g, e in errors:
        groups[g] = groups.get(g, 0.0) + e * e
    return sum(e * e for _, e in errors), dict(groups=groups, repetitions={str(a): b for a, b in reps.items()},
                                               percent_done={str(a): {str(c): d for c, d in b.items()} for a, b in losses.items()},
                                               between_sets=between, triples=triples, trial=total,
                                               one_rm=rm / m.W)


def to_unit(p):
    out = []
    for k, (lo, hi, logarithmic) in FREE.items():
        v = min(max(getattr(p, k), lo), hi)
        out.append(np.log(v / lo) / np.log(hi / lo) if logarithmic else (v - lo) / (hi - lo))
    return np.array(out)


def from_unit(u, base):
    new = {k: float(lo * (hi / lo) ** x if logarithmic else lo + x * (hi - lo))
           for x, (k, (lo, hi, logarithmic)) in zip(np.clip(u, 0, 1), FREE.items())}
    return replace(base, **new)


def fit(p, seconds, with_trial, step=0.05):
    from scipy.optimize import minimize
    u0, start, best = to_unit(p), time.time(), [np.inf, p]

    class Stop(Exception):
        pass

    def loss(u):
        q = from_unit(u, p)
        try:
            value = evaluate(q, with_trial)[0]
        except Exception:                                   # a corner where the muscle cannot lift at all
            value = 1e6
        value += 100 * float(np.sum((u - np.clip(u, 0, 1)) ** 2))
        if value < best[0]:
            best[:] = [value, q]
            print(f"{time.time() - start:6.0f} s  loss {value:.2f}", flush=True)
        if time.time() - start > seconds:
            raise Stop
        return value

    simplex = [u0] + [u0 + step * e * (1 if u0[i] < 0.5 else -1) for i, e in enumerate(np.eye(len(u0)))]
    try:
        minimize(loss, u0, method="Nelder-Mead", options=dict(initial_simplex=np.array(simplex), maxfev=2000, xatol=1e-3,
                                                               fatol=0.02, adaptive=True))
    except Stop:
        print("time is up")
    return best[1]


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--fit", type=float, metavar="SECONDS")
    a.add_argument("--without-trial", action="store_true")
    a = a.parse_args()
    path = here / "results" / ("parameters_without_trial.json" if a.without_trial else "parameters.json")
    p = replace(Params(), **json.load(open(path))["parameters"])
    if a.fit:
        p = fit(p, a.fit, not a.without_trial)
    loss, out = evaluate(p, not a.without_trial)
    print("loss", round(loss, 3), {k: round(v, 1) for k, v in out["groups"].items()})
    if a.fit:
        keep = list(FREE) + ["T_F", "slow_ratio"]
        json.dump(dict(parameters={k: getattr(p, k) for k in keep}, loss=loss, **out), open(path, "w"), indent=1)
        print("written to", path)
