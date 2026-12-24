# Copyright (C) 2026 Fran Globlek
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Eq. 6 and everything the paper says about growth, from data/growth.csv. Writes results/growth.json, a few
seconds. The table is not included, growth_doses.py makes it (see Data in README.md)."""
import json
import pathlib

import numpy as np
import pandas as pd

from model.bar_speed import r_of_load, share
from model.growth import absolute, center, leave_one_study_out, within

here = pathlib.Path(__file__).resolve().parent
ln = np.log1p


def between_groups(D, predicted, noise_runs=400):
    "differences between groups of a study: slope of observed against predicted, explained part, sampling error"
    y, v = D.growth.to_numpy(float), D.variance.to_numpy(float)
    w = 1 / (v + .19 ** 2 + .10 ** 2)
    a, b = center(D, y, w), center(D, predicted, w)
    total, rng = (w * a * a).sum(), np.random.default_rng(1)
    noise = np.mean([(w * center(D, rng.normal(0, np.sqrt(v)), w) ** 2).sum() for _ in range(noise_runs)])
    return dict(slope=float(w * b @ a / (w * b @ b)), explained=float(1 - (w * (a - b) ** 2).sum() / total), sampling_error=float(noise / total))


def slope_interval(D, predicted, draws=20000):
    "95% interval of that slope, by drawing the studies again with replacement"
    w = 1 / (D.variance.to_numpy(float) + .19 ** 2 + .10 ** 2)
    a, b, study = center(D, D.growth, w), center(D, predicted, w), pd.factorize(D.study)[0]
    top, bottom = np.bincount(study, w * a * b), np.bincount(study, w * b * b)
    draw = np.random.default_rng(1).integers(0, len(top), (draws, len(top)))
    return [float(q) for q in np.percentile(top[draw].sum(1) / bottom[draw].sum(1), [2.5, 97.5])]


if __name__ == "__main__":
    if not (here / "data" / "growth.csv").exists():
        raise SystemExit("data/growth.csv is missing. Make it with growth_doses.py, see Data in README.md.")
    D = pd.read_csv(here / "data" / "growth.csv")
    E, dose = D.effective_sets, D.simulated_dose
    out = dict(measurements=len(D), groups=int(D.group.nunique()), studies=int(D.study.nunique()))
    show = lambda name, o: print(f"  {name:44s} {o['b']:.3f} +- {o['se']:.3f}   log-likelihood {o['loglik']:.1f}")
    slim = lambda o: {k: o[k] for k in ("b", "se", "loglik")}

    print("growth = b ln(1 + x), % per week")
    eq6 = absolute(D, ln(E))
    fits = {"effective sets (Eq. 6)": eq6, "simulated dose": absolute(D, ln(dose)), "trained lifters": absolute(D[D.trained], ln(E[D.trained])),
            "untrained lifters": absolute(D[~D.trained], ln(E[~D.trained])), "a straight line instead of the logarithm": absolute(D, E),
            "E to the power 1/3": absolute(D, E ** .33), "E to the power 0.4": absolute(D, E ** .4), "plain sets": absolute(D, ln(D.raw_sets)),
            "last five repetitions": absolute(D, ln(D.last_five)), "every repetition counts the same": absolute(D, ln(D.every_repetition)), "sampling errors not correlated": absolute(D, ln(E), 0.),
            "sampling errors correlated by 0.8": absolute(D, ln(E), .8)}
    for k in "134":
        fits[f"{k} in reserve assumed instead of 2"] = absolute(D, ln(D[f"effective_sets_reserve_{k}"]))
    for name, o in fits.items():
        show(name, o)
    out["absolute"] = {k: slim(o) for k, o in fits.items()}
    out["sd_between_studies"], out["sd_between_measures"] = (float(np.exp(eq6["sizes"][k])) for k in (2, 3))

    print("within studies")
    none = within(D)["loglik"]
    out["within"] = {}
    for name, x in (("effective sets", ln(E)), ("plain sets", ln(D.raw_sets)), ("last five repetitions", ln(D.last_five)), ("every repetition counts the same", ln(D.every_repetition))):
        o = within(D, x)
        out["within"][name] = dict(b=o["b"], se=o["se"], gain=o["loglik"] - none)
        print(f"  {name:44s} {o['b']:.3f} +- {o['se']:.3f}   gain {o['loglik'] - none:.1f}")

    out["within_by_source"] = {}
    clusters = D.study.isin(D[D.broken].study)                                             # here the plain number counts every single repetition or cluster as a set
    for file, t in [*D.groupby("file"), ("Robinson without clusters", D[(D.file == "Robinson") & ~clusters])]:    # proximity to failure, weekly sets
        none_here = within(t)["loglik"]
        for name, x in (("effective sets", ln(t.effective_sets)), ("plain sets", ln(t.raw_sets))):
            o = within(t, x)
            out["within_by_source"][f"{file}, {name}"] = dict(b=o["b"], se=o["se"], gain=o["loglik"] - none_here)
            print(f"  {file + ', ' + name:44s} {o['b']:.3f} +- {o['se']:.3f}   gain {o['loglik'] - none_here:.1f}")

    out["proximity_studies"] = dict(same_sets=0, more_sets_when_stopping_earlier=0, fewer=0)
    t = D[D.file == "Robinson"].groupby(["study", "group"])[["raw_sets", "effective_sets"]].mean()
    for _, q in t.assign(kept=t.effective_sets / t.raw_sets).groupby("study"):
        same = q.raw_sets.max() / q.raw_sets.min() < 1.001
        out["proximity_studies"]["same_sets" if same else "more_sets_when_stopping_earlier" if np.corrcoef(q.raw_sets, q.kept)[0, 1] < 0 else "fewer"] += 1
    print("studies of proximity to failure:", out["proximity_studies"])

    p, constants = leave_one_study_out(D, ln(E))
    out["left_out"] = dict(lowest=min(constants), highest=max(constants), **between_groups(D, p))
    mean = leave_one_study_out(D, np.ones(len(D)))[0]
    group = D.assign(p=p, c=mean).groupby("group")[["growth", "p", "c"]].mean()
    out["left_out"].update(rmse_group=float(np.sqrt(((group.growth - group.p) ** 2).mean())), rmse_group_constant=float(np.sqrt(((group.growth - group.c) ** 2).mean())))
    print("every study predicted from the others:", {k: round(v, 3) for k, v in out["left_out"].items()})
    out["left_out"]["slope_95"] = slope_interval(D, p)

    B = D[D.measure.isin(D[D.broken].measure)]
    o = within(B, B.broken)
    out["single_repetitions"] = dict(difference=o["b"], se=o["se"], se_model=o["se_model"], studies=int(B.study.nunique()))
    print(f"single repetitions with pauses against straight sets: {o['b']:+.2f} % per week, standard error {o['se_model']:.2f} from the model, {o['se']:.2f} clustered by study, {B.study.nunique()} studies")

    small = D[(E > 0) & (E < 1.5)].groupby("group").agg(growth=("growth", "mean"), v=("variance", "mean"), E=("effective_sets", "mean"), study=("study", "first"))
    w = 1 / (small.v + .19 ** 2 + .3 ** 2)
    out["below_1.5_sets"] = dict(growth=float(np.average(small.growth, weights=w)), curve=float(eq6["b"] * ln(np.average(small.E, weights=w))), studies=int(small.study.nunique()))
    print("below 1.5 effective sets:", {k: round(v, 2) for k, v in out["below_1.5_sets"].items()})

    r = float(r_of_load(.75))
    out["ten_sets"] = {}
    for m in (0, 1, 2, 3, 5):
        keep = 1 - share(m, 10, r)
        out["ten_sets"][str(m)] = dict(worth=keep, growth=eq6["b"] * ln(10 * keep), lost=1 - ln(10 * keep) / ln(10), sets_for_the_same=10 / keep)
    print("ten weekly sets with a 10RM load, growth by reserve:", {m: round(float(o["growth"]), 2) for m, o in out["ten_sets"].items()})
    gap = ln(E) * eq6["b"] - ln(D.every_repetition) * fits["every repetition counts the same"]["b"]
    out["equal_counting"] = dict(rms_difference=float(np.sqrt((gap ** 2).mean())), sampling_error_median=float(np.sqrt(D.variance).median()))
    print("predicted growth, Eq. 3 against equal counting:", {k: round(v, 3) for k, v in out["equal_counting"].items()})
    json.dump(out, open(here / "results" / "growth.json", "w"), indent=1, default=float)
