# Copyright (C) 2026 Fran Globlek
# SPDX-License-Identifier: AGPL-3.0-or-later
"""data/growth.csv from the files that the two meta-analyses share. The table is not included, because
neither project states a license.

    python growth_doses.py FOLDER

FOLDER must hold V2.PTF.Data.xlsx (Robinson et al. 2024, osf.io/7knsj) and Extracted_Data.xlsx (Pelland et al. 2026,
osf.io/6z3xu). They are not copied here. The script turns every hypertrophy result into growth in % per week, counts the
effective sets of every group with Eq. 3 and simulates its weekly dose with the full model.
"""
import json
import pathlib
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

from model.bar_speed import r_of_load, share
from model.muscle import FAILED, T_LIFT, Lifter, Params

here = pathlib.Path(__file__).resolve().parent
P = replace(Params(), **json.load(open(here / "results" / "parameters.json"))["parameters"])
number = lambda s: pd.to_numeric(s, errors="coerce")


# ---------------------------------------------------------------- growth and its sampling variance
def growth(d, study, group):
    d = d.copy()
    for c in ["n", "pre.mean", "post.mean", "delta.mean", "pre.sd", "post.sd", "pre.se", "post.se", "delta.sd", "delta.se", "weeks", "pre.post.correlation"]:
        d[c] = number(d[c])
    for k in ("pre", "post", "delta"):
        d[k + ".sd"] = d[k + ".sd"].fillna(d[k + ".se"] * np.sqrt(d.n))
    d["post.mean"] = d["post.mean"].fillna(d["pre.mean"] + d["delta.mean"])
    r = (d["pre.sd"] ** 2 + d["post.sd"] ** 2 - d["delta.sd"] ** 2) / (2 * d["pre.sd"] * d["post.sd"])
    given = d["pre.post.correlation"]
    r = r.where((r > -1) & (r < 1)).fillna(given.where((given > -1) & (given < 1)))
    r = r.fillna(np.nanmedian(r)).clip(lower=.5, upper=.99)
    a, b = d["pre.sd"] / d["pre.mean"], d["post.sd"] / d["post.mean"]
    usual = np.nanmedian(np.r_[a.dropna(), b.dropna()])
    a = a.fillna(b).fillna(usual)
    b = b.fillna(a)
    d["growth"] = 100 * np.log(d["post.mean"] / d["pre.mean"]) / d["weeks"]
    d["variance"] = 1e4 / d["weeks"] ** 2 * (a ** 2 + b ** 2 - 2 * r * a * b) / d.n
    d["study_"], d["group_"] = d[study].astype(str), d[study].astype(str) + "|" + d[group].astype(str)
    d["measure_"] = d["study_"] + "|" + d["measure"].astype(str)
    d["trained"] = d["train.status"].astype(str).str.lower().eq("trained")
    return d


compared = lambda d: d[d.groupby("measure_").group_.transform("nunique") > 1].copy()     # at least two groups per measure


def ways_to_count(sets, reps, rir, load):
    "weekly sets counted in different ways"
    N = reps + rir
    r = np.where(np.isfinite(load), r_of_load(np.where(np.isfinite(load), load, 75) / 100), .243)
    return dict(raw_sets=sets * 1., effective_sets=sets * (1 - share(np.minimum(rir, N), N, r)),
                last_five=sets * np.minimum(np.clip(5 - rir, 0, None), reps) / np.minimum(5, N),
                every_repetition=sets * reps / N)


# ---------------------------------------------------------------- simulated doses
class Simulator(Lifter):
    def __init__(self):
        super().__init__(P)
        self.unit = self.dose_of(self.muscle.lift(self.load(10, None) * self.rm))

    def dose_of(self, r):
        return sum(self.dose(q) for q in r["rows"])

    def possible(self, w, state, cap):
        "repetitions that are possible, cut at cap"
        c = self.count(w, state, cap)
        return c + 1. if c == cap else c

    def load(self, n, state, steps=9):
        "the load that can be lifted n times from this state"
        guess, cap = min(.95, max(.3, 1.03 - .03 * n)), int(np.ceil(n)) + 2
        lo, hi = max(.1, guess - .25), min(1., guess + .1)
        if self.possible(lo, state, cap) < n + .5:
            lo = .1
        if self.possible(hi, state, cap) >= n + .5:
            hi = 1.
        for _ in range(steps):
            k = (lo + hi) / 2
            lo, hi = (k, hi) if self.possible(k, state, cap) >= n + .5 else (lo, k)
        return lo


def dose_by_rep_range(m, memo, reps, rest, rir, n):
    "dose after 0 to n sets when the load is chosen for every set so that reps + rir are possible"
    key = (round(reps, 0), round(rest / 15) * 15, rir)
    c = memo.setdefault(key, dict(state=None, dose=[0.]))
    while len(c["dose"]) <= n:
        if len(c["dose"]) > 1:
            c["state"] = m.rest(c["state"], key[1])
        w = m.load(key[0] + rir, c["state"])
        r = m.muscle.lift(w * m.rm, c["state"], -1 if rir == 0 else int(key[0]))
        c["state"] = r["state"]
        c["dose"].append(c["dose"][-1] + m.dose_of(r) / m.unit)
    return c["dose"]


def dose_fixed_load(m, w, sets, rest, reps, fail):
    state, dose, n = None, [0.], int(np.ceil(sets - 1e-9))
    for k in range(n):
        if k:
            state = m.rest(state, rest)
        r = m.muscle.lift(w * m.rm, state, -1 if fail else max(1, int(np.floor(reps * (k + 1) + .5) - np.floor(reps * k + .5))))
        state = r["state"]
        dose.append(dose[-1] + m.dose_of(r) / m.unit)
    return float(np.interp(sets, np.arange(n + 1), dose))


def reference_load(m, sets, rest, reps, rir):
    "load at which the group closest to failure does the reported repetitions at the reported reserve"
    lo, hi = .12, .98
    for _ in range(9):
        w, state, got = (lo + hi) / 2, None, []
        for j in range(max(1, int(round(min(sets, 4))))):
            if j:
                state = m.rest(state, rest)
            c = m.possible(w, state, int(reps + rir) + 6) - .5
            state = m.muscle.lift(w * m.rm, state, max(1, int(round(c - rir))) if rir > .01 else -1)["state"]
            got.append(c - rir)
        lo, hi = (w, hi) if np.mean(got) >= reps else (lo, w)
    return (lo + hi) / 2


# ---------------------------------------------------------------- the two files
def robinson(folder, m):
    d = pd.read_excel(folder / "V2.PTF.Data.xlsx")
    d = growth(d[d.outcome.str.contains("yper", na=False)], "study", "group")
    names = {"avg.rir": "rir", "reps.set": "reps", "load.set": "load", "sets.week": "sets", "sets.session": "session", "interset.rest.min": "rest"}
    for a, b in names.items():
        d[b] = number(d[a])
    d = compared(d[d.reps.notna() & d.sets.notna()])
    counted = ways_to_count(*(d[c].to_numpy(float) for c in ("sets", "reps", "rir", "load")))
    g = d.drop_duplicates("group_").copy()
    inside = number(g["intraset.rest.sec"])
    g["pause"] = np.where(inside.fillna(0) > 0, inside, g.rest.fillna(2.) * 60)
    g["heavy"], dose = np.where(g.load < 55, 0, 1), {}
    for _, t in g.groupby(["study_", "heavy"]):
        a = t.sort_values(["rir", "reps"], ascending=[True, False]).iloc[0]
        w = reference_load(m, a.session, a.pause, min(a.reps, 40), a.rir)
        for _, q in t.iterrows():
            dose[q.group_] = dose_fixed_load(m, w, q.session, q.pause, q.reps, q.rir <= .01) * q.sets / q.session
    d["broken"] = d["group.name"].isin(["IRR", "CT", "RRG"])                             # single repetitions with pauses
    return d.assign(file="Robinson", simulated_dose=d.group_.map(dose), **counted)


def pelland(folder, m):
    d = pd.read_excel(folder / "Extracted_Data.xlsx")
    d = growth(d[d.outcome.astype(str).str.contains("yper")], "number", "group")
    d["sets"], d["times"] = number(d["sets.week.fractional"]), number(d["frequency.fractional"]).replace(0, np.nan)
    d["reps"], d["load"], d["rest"] = number(d["rep.range.fractional"]), number(d["load.fractional"]), number(d["interset.rest.min.fractional"])
    d["failure"] = number(d["percentage.failure.fractional"]) / 100
    d.loc[d.failure.isna() & d["failure.nonfailure.mixed.fractional"].eq("failure"), "failure"] = 1
    d["failure"] = d.failure.fillna(.5)
    d = compared(d)
    reps, sets, load, f = d.reps.fillna(10).to_numpy(float), d.sets.to_numpy(float), d.load.to_numpy(float), d.failure.to_numpy(float)
    to_failure = ways_to_count(sets, reps, np.zeros(len(d)), load)
    counted = {}
    for rir in (2., 1., 3., 4.):                                                         # reserve of the other sets: 2 in the paper
        short = ways_to_count(sets, reps, np.full(len(d), rir), load)
        for k in (to_failure if rir == 2 else ("effective_sets",)):
            counted[k if rir == 2 else f"effective_sets_reserve_{rir:.0f}"] = f * to_failure[k] + (1 - f) * short[k]
    dose, memo = {}, {}
    for key, t in d.groupby("group_"):
        q = t.iloc[0]
        if q.sets <= 0 or not np.isfinite(q.times):
            dose[key] = 0.
            continue
        per, x = q.sets / q.times, 0.
        for w, rir in ((q.failure, 0), (1 - q.failure, 2)):
            if w > 0:
                n = int(np.ceil(per))
                c = dose_by_rep_range(m, memo, min(q.reps, 30.) if np.isfinite(q.reps) else 10., q.rest * 60 if np.isfinite(q.rest) else 120., rir, n)
                x += w * np.interp(per, np.arange(n + 1), c[:n + 1])
        dose[key] = q.times * x
    return d.assign(file="Pelland", simulated_dose=d.group_.map(dose), rir=(1 - d.failure) * 2., broken=False, **counted)


if __name__ == "__main__":
    folder, m = pathlib.Path(sys.argv[1]), Simulator()
    a, b = pelland(folder, m), robinson(folder, m)
    for d, s in ((a, "P"), (b, "R")):
        for c in ("study_", "group_", "measure_"):
            d[c[:-1]] = s + d[c]
        for k in "134":
            if f"effective_sets_reserve_{k}" not in d:
                d[f"effective_sets_reserve_{k}"] = d["effective_sets"]                    # reserve is reported there
    keep = ["file", "study", "group", "measure", "growth", "variance", "trained", "weeks", "rir", "broken", "raw_sets", "effective_sets", "last_five", "every_repetition",
            "simulated_dose", "effective_sets_reserve_1", "effective_sets_reserve_3", "effective_sets_reserve_4"]
    out = pd.concat([b[keep], a[keep]], ignore_index=True)
    out.to_csv(here / "data" / "growth.csv", index=False)
    print(len(out), "measurements,", out.group.nunique(), "groups,", out.study.nunique(), "studies")
