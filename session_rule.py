# Copyright (C) 2026 Fran Globlek
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The hand rule for whole sessions (Appendix E): its constants, and how far it is from the full model and from published
recovery data. Writes results/session_rule.json, a few seconds. Needs results/numbers.json from simulate.py.
"""
import json
import pathlib
from dataclasses import replace

import numpy as np
from scipy.optimize import curve_fit

from data.calibration import BETWEEN_SETS, BETWEEN_SETS_LIGHT
from model import hand
from model.muscle import Lifter, Params
from model.sets import PRESETS, blocks_needed, run, straight_goal

here = pathlib.Path(__file__).resolve().parent
read = lambda name: json.load(open(here / "results" / name))
full, rule = Lifter(replace(Params(), **read("parameters.json")["parameters"])), hand.Lifter()
rms = lambda x: float(np.sqrt(np.mean(np.square(list(x)))))


def strength(state):
    "the heaviest load that the full model can lift once"
    m, lo, hi = full.muscle, 200., 1.5 * full.muscle.W
    while hi - lo > .2:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if m.lift(mid, state, 1, False)["reps"] >= 1 else (lo, mid)
    return lo


def constants(n=10):
    "q from the strength during a set to failure, the recovery from the ten minutes after it"
    w, fresh, state, D, x = full.rm_load(n), strength(None), None, [0.], [0.]
    for _ in range(n):
        table, _, state = full.do(w, state, 1)
        D.append(D[-1] + sum(q[3] for q in table))
        x.append(1 - strength(state) / fresh)
    D, x = np.array(D) / D[-1], np.array(x) / x[-1]
    q = curve_fit(lambda D, q: D * (1 + q - q * D), D, x, [.4])[0][0]
    p = np.array([0, 2, 4, 6, 8, 10, 13, 16, 20, 25, 30, 40, 50, 60, 80, 100, 130, 160, 200, 250, 300, 400, 500, 600.])
    end = full.do(w, None)[2]
    y = np.array([1 - strength(full.rest(end, s)) / fresh for s in p])
    back = lambda p, a, t, b, s: a * np.exp(-p / t) + b * np.exp(-p / s) + 1 - a - b
    a, t, b, s = curve_fit(back, p, y / y[0], [.45, 10, .4, 200])[0]
    return dict(q=q, fast=a, slow=b, lasting=1 - a - b, tau_F=t, tau_M=s, lost_at_failure=y[0])


def recovery(lifter):
    "published sets to failure: load matched to the first set, repetitions of the later ones"
    miss = []
    for _, rest, reps in BETWEEN_SETS + BETWEEN_SETS_LIGHT:
        lo, hi = .3, .99
        for _ in range(30):
            w = (lo + hi) / 2
            lo, hi = (w, hi) if lifter.count(w) > reps[0] else (lo, w)
        state = lifter.do(w, None)[2]
        for measured in reps[1:]:
            state = lifter.rest(state, rest)
            miss.append(lifter.count(w, state) - measured)
            state = lifter.do(w, state)[2]
    return miss


if __name__ == "__main__":
    out = dict(constants={str(n): constants(n) for n in (8, 10, 15, 20)})
    for n, c in out["constants"].items():
        print(f"{n}RM set: " + ", ".join(f"{k} {v:.3g}" for k, v in c.items()))
    known, goal = read("numbers.json"), straight_goal(rule)
    out["goal"], out["types"] = goal, {}
    print(f"goal {goal:.2f} fresh sets by the rule, {known['goal']:.2f} in the full model")
    for k, s in sorted(PRESETS.items(), key=lambda q: known["types"][q[0]]["minutes"]):
        n, doses = blocks_needed(rule, s, goal)
        o = out["types"][k] = dict(minutes=run(rule, s, goal=goal).minutes, blocks=n, dose=doses[0], full={q: known["types"][k][q] for q in ("minutes", "blocks")} | dict(dose=known["types"][k]["doses"][0]))
        print(f"  {s.name:32s} one block {o['dose']:.2f} ({o['full']['dose']:.2f})   blocks {n:.1f} ({o['full']['blocks']:.1f})   {o['minutes']:4.1f} min ({o['full']['minutes']:.1f})")
    closed = [q for k, q in out["types"].items() if PRESETS[k].minis != "goal"]
    ratio = {k: q["minutes"] / q["full"]["minutes"] - 1 for k, q in out["types"].items()}
    blocks = {k: q["dose"] / q["full"]["dose"] - 1 for k, q in out["types"].items() if PRESETS[k].minis != "goal" and not k.startswith("straight")}
    out["dose_rms"], out["dose_worst"] = rms(blocks.values()), max(map(abs, blocks.values()))
    out["blocks_rms"], out["blocks_worst"] = rms(q["blocks"] - q["full"]["blocks"] for q in closed), max(abs(q["blocks"] - q["full"]["blocks"]) for q in closed)
    out["minutes_rms"], out["minutes_ratio"] = rms(ratio.values()), ratio
    print(f"dose of a block {100 * out['dose_rms']:.0f}% off (at most {100 * out['dose_worst']:.0f}%, {len(blocks)} types), blocks {out['blocks_rms']:.2f} (at most {out['blocks_worst']:.2f}), minutes {100 * out['minutes_rms']:.0f}% (root mean square)")
    rng, moved = np.random.default_rng(1), []
    for _ in range(200):                                                     # how much do rounded constants matter?
        h = hand.Lifter(**{k: getattr(rule.p, k) * (1 + rng.normal(0, .03)) for k in ("q", "fast", "slow", "tau_F", "tau_M")})
        g = straight_goal(h)
        t = {k: (blocks_needed(h, s, g), run(h, s, goal=g).minutes) for k, s in PRESETS.items()}
        moved.append((rms(t[k][0][1][0] / out["types"][k]["full"]["dose"] - 1 for k in blocks), rms(t[k][1] / q["full"]["minutes"] - 1 for k, q in out["types"].items())))
    out["constants_moved_by_3_percent"] = dict(dose_rms=float(np.median([m[0] for m in moved])), minutes_rms=float(np.median([m[1] for m in moved])))
    print("the same with constants moved by 3%:", {k: round(v, 2) for k, v in out["constants_moved_by_3_percent"].items()})
    a, b = recovery(rule), recovery(full)
    out["recovery"] = dict(values=len(a), rule=rms(a), full=rms(b), rule_mean=float(np.mean(a)), full_mean=float(np.mean(b)))
    print("repetitions of later sets, published data:", {k: round(v, 2) for k, v in out["recovery"].items()})
    json.dump(out, open(here / "results" / "session_rule.json", "w"), indent=1, default=float)
