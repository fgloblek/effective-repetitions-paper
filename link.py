# Copyright (C) 2026 Fran Globlek
# SPDX-License-Identifier: AGPL-3.0-or-later
"""How the full model leads to the simple one, step by step (Appendices A and D), and an exercise that is hard at the top.
Writes results/link.json."""
import json
import pathlib
from dataclasses import replace

import numpy as np

from model.bar_speed import share
from model.muscle import DOSE_LIFT, FAILED, MEAN_LIFT, T_LIFT, T_LOWER, Lifter, Params, _activate

here = pathlib.Path(__file__).resolve().parent
P = replace(Params(), **json.load(open(here / "results" / "parameters.json"))["parameters"])
fit = lambda x, y: np.polyval(np.polyfit(x, y, 1), x)
r2 = lambda x, y: 1 - ((y - fit(x, y)) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def capacity(m, state):
    "strength that is left at full drive, as a share of the fresh strength"
    p, (fF, fM, fS, phi) = m.p, state
    fatigue = (m.fibers * (fF + fM)).sum() / m.fibers.sum()
    A = np.zeros(p.n_units)
    _activate(max(0., 1 - p.beta * fatigue - p.eta * phi[0]), m.threshold, m.f_peak, m.h_peak, m.gain, fS, p.f_min, p.f_half, p.K_ca, A)
    return (m.w * (1 - fF - fM) * A).sum() / m.W


def one_set(b, w):
    "seconds and dose of each lift, and the capacity before the lift, after it and after the lowering"
    state, T, I, C = b.fresh, [], [], []
    for _ in range(80):
        up = b.muscle.lift(w * b.rm, state, 1, lower_last=False)
        q = up["rows"][-1]
        if q[FAILED]:
            break
        down = b.muscle.lift(w * b.rm, state, 1)["state"]
        T.append(q[T_LIFT])
        I.append(q[DOSE_LIFT])
        C.append([capacity(b.muscle, s) for s in (state, up["state"], down)])
        state = down
    return np.array(T), np.array(I), np.array(C)


def tests(T, I, C):
    n, v, half = len(T), 1 / T, len(T) // 2
    middle = np.cumsum(T) - T / 2
    brake = [-np.polyfit(middle[a], v[a], 1)[0] for a in (slice(None, half + 1), slice(half, None))]
    r_end, loss, eq2 = v[-1] / v[0], 1 - v / v.max(), []
    for q in (.1, .2, .3, .4, .5, .6):
        if q > loss[-1]:
            break
        j = int(np.argmax(loss >= q))
        k = 1. if j == 0 else j + (q - loss[j - 1]) / (loss[j] - loss[j - 1])
        eq2.append(100 * (k / n - (2 * q - q * q) / (1 - r_end ** 2)))
    return dict(reps=n, force_drop=1 - (I / T)[-1] / (I / T)[0], r2_speed_time=r2(middle, v), brake_second_half=brake[1] / brake[0],
                r2_speed2_reps=r2(np.arange(1, n + 1), v * v), eq2=eq2,
                eq3=max(abs(I[-m:].sum() / I.sum() - share(m, n, T[0] / P.T_F)) for m in (1, 3, 5) if m <= n),
                dose_against_time=max(abs(I[-m:].sum() / I.sum() - T[-m:].sum() / T.sum()) for m in range(1, n)),
                lost_in_lowering=float((C[:, 1] - C[:, 2]).sum() / (C[0, 0] - C[-1, 2])))


def completed(b, w):
    q = b.muscle.lift(w * b.rm)["rows"]
    return q[q[:, FAILED] == 0]


def constant_force(b, w):
    """Appendix A, first and last lift of a set: force on the largest fibers relative to the mean of the muscle, force per fiber
    of the slow units relative to the fast ones, and how much the mean over a lift and the force on the largest fibers change"""
    q, fast = completed(b, w), b.muscle.w[b.muscle.slow == 0].sum() / b.muscle.W
    mean, largest = q[:, MEAN_LIFT] / q[:, T_LIFT], q[:, DOSE_LIFT] / q[:, T_LIFT]
    ratio = (largest / mean)[[0, -1]]
    return dict(reps=len(q), largest_over_mean=ratio.tolist(), slow_over_fast=((1 / ratio - fast) / (1 - fast)).tolist(),
                mean=mean[-1] / mean[0] - 1, largest=largest[-1] / largest[0] - 1)


def last_five(change, N=10, r=.25):
    "share of the last five of N repetitions by Eq. 3 if the force also changed steadily by this fraction over the set"
    I = np.diff([0] + [share(m, N, r) for m in range(1, N + 1)])[::-1] * (1 + change * np.arange(N) / (N - 1))
    return I[-5:].sum() / I.sum()


def parts(b, n):
    "an nRM set: change of the force on the largest fibers, distance from Eq. 3, share of the last five, and parts of the set"
    q = completed(b, b.rm_load(n))
    T, I, N = q[:, T_LIFT], q[:, DOSE_LIFT], len(q)
    last = lambda d: float(np.interp(.75, np.concatenate([[0], np.cumsum(d[::-1]) / d.sum()]), np.arange(N + 1)) / N)
    half = lambda d: float(np.interp(N / 2, np.arange(N + 1), np.concatenate([[0], np.cumsum(d) / d.sum()])))
    return dict(force=(I / T)[-1] / (I / T)[0] - 1, eq3=max(abs(I[-m:].sum() / I.sum() - share(m, N, T[0] / P.T_F)) for m in (1, 3, 5)), last_five=I[-5:].sum() / I.sum(),
                three_quarters_of_the_time=last(T), three_quarters_of_the_dose=last(I), first_half=dict(time=half(T + q[:, T_LOWER]), dose=half(I)))


VARIANTS = {"full model": {}, "no fatigue in lowering": dict(cost_lowering=0.), "no session-long part, no loss of drive": dict(kappa_S=0., beta=0., eta=0.),
            "almost no inertia": dict(inertia=.005, dt=.002), "constant cost per second": dict(c_H=0., k_fat=P.k_fat * 2.5)}


def bought(b, w, state):
    "seconds of lifting until failure, with a fraction for the lift that crosses the slowest speed"
    v_F, total, before = 1 / P.T_F, 0., None
    for q in b._patient.lift(w * b.rm, state)["rows"]:
        v = 0. if q[FAILED] else 1 / q[T_LIFT]
        if v <= v_F:
            return total + (0. if before is None else (before ** 2 - v_F ** 2) / (before ** 2 - v ** 2) * 2 / (before + v_F))
        total, before = total + 1 / v, v
    return total


if __name__ == "__main__":
    out = {"steps": {}, "best_pause": {}}
    for name, change in VARIANTS.items():
        b = Lifter(P, **change)
        o = {str(w): tests(*one_set(b, w)) for w in (.8, .7, .6, .5)}
        e = np.concatenate([q["eq2"] for q in o.values()])
        out["steps"][name] = dict(eq2_rms=float(np.sqrt((e ** 2).mean())), loads=o)
        print(f"{name}: Eq. 2 off by {np.sqrt((e ** 2).mean()):.1f} points")
        for w, q in o.items():
            print(f"   {w}: {q['reps']} reps, force falls {100 * q['force_drop']:.0f}%, speed against time R2 {q['r2_speed_time']:.3f}, braking in the "
                  f"second half {q['brake_second_half']:.2f}, Eq. 3 off by {q['eq3']:.3f}")
    b, ps = Lifter(P), np.arange(2., 41.)
    for rm in (8, 10, 15, 20):
        w = b.rm_load(rm)
        state = b.do(w, None)[2]
        y = np.array([bought(b, w, b.rest(state, p)) for p in ps])
        for s in (2., 4.):
            c = np.where(y > 0, (ps + s) / np.maximum(y, 1e-9), np.inf)
            j = int(np.argmin(c))
            near = ps[c <= 1.05 * c[j]]
            out["best_pause"][f"{rm}RM, handling {s:g} s"] = dict(best=float(ps[j]), within_5_percent=[float(near[0]), float(near[-1])])
    print("best pause in the full model:", {k: v["best"] for k, v in out["best_pause"].items()})
    out["constant_force"] = {name: constant_force(b, w) for name, w in (("85%", .85), ("10RM", b.rm_load(10)), ("60%", .6), ("50%", .5))}
    out["last_five_if_the_force_changed"] = {f"{100 * c:+.0f}%": last_five(c) for c in (-.2, 0., .2)}
    out["curves"] = {}
    for name, curve in (("2 - x", dict(b0=2., b1=-1.)), ("1 + x", dict(b0=1., b1=1.))):
        a = Lifter(P, **curve)
        out["curves"][name] = {f"{n}RM": parts(a, n) for n in (6, 10, 15, 20, 25)}
    digits = lambda x: {k: digits(v) for k, v in x.items()} if isinstance(x, dict) else [digits(v) for v in x] if isinstance(x, list) else round(float(x), 3)
    for k in ("constant_force", "last_five_if_the_force_changed", "curves"):
        print(k, json.dumps(digits(out[k]), indent=1))
    json.dump(out, open(here / "results" / "link.json", "w"), indent=1, default=float)
