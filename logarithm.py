# Copyright (C) 2026 Fran Globlek
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A logarithm or a sigmoid, or both? The numbers behind Eq. 7, Appendix F and Fig. 5.

    python logarithm.py

Needs data/growth.csv, see Data in README.md. data/legs.csv holds the growth (%) of both legs of the 85 people in Fig. 2 of
Lixandrao et al. 2024: one set and four sets, twice a week, ten weeks. The values are read from the figure."""
import json
import pathlib

import numpy as np
import pandas as pd

from model.growth import absolute, average_of_eq7, eq7, within

here = pathlib.Path(__file__).resolve().parent
K, WEEKS = 5, 10                                                                         # half-point of the single curve, length of the study with two legs
TWO = {"P18": "Schoenfeld et al. 2019", "P26": "Radaelli et al. 2015"}                     # most of the rise above 20 weekly sets rests on these


def against_the_logarithm(D):
    "log-likelihood of Eq. 7 with one K for everyone minus that of the logarithm, for growth itself and within studies"
    several = lambda d: d[d.groupby("measure").effective_sets.transform("nunique") > 1]     # only measures with different doses
    out = {}
    for name, d in (("all groups", D), ("at most 20 sets", D[D.effective_sets <= 20]), ("without two studies", D[~D.study.isin(TWO)])):
        for kind, fit, t in (("growth itself", absolute, d), ("within studies", within, several(d))):
            E = t.effective_sets.to_numpy(float)
            logarithm = fit(t, np.log1p(E))["loglik"]
            out[f"{name}, {kind}"] = {str(k): fit(t, eq7(E, k))["loglik"] - logarithm for k in (3, K, 8)}
    return out


def two_legs(b, G):
    "growth with eight weekly sets minus growth with two, % per week: measured, by Eq. 6 and by Eq. 7"
    one, four = (100 * np.log1p(pd.read_csv(here / "data" / "legs.csv")[c].to_numpy() / 100) / WEEKS for c in ("one_set", "four_sets"))
    d = four - one
    return dict(people=len(d), difference=d.mean(), se=d.std(ddof=1) / np.sqrt(len(d)), eq6=b * np.log(9 / 3), eq7=G * (eq7(8, K) - eq7(2, K)))


if __name__ == "__main__":
    D = pd.read_csv(here / "data" / "growth.csv")
    E, x = D.effective_sets.to_numpy(float), np.linspace(0, 20, 2001)
    logarithm, single = absolute(D, np.log1p(E)), absolute(D, eq7(E, K))
    b, G, sets = logarithm["b"], single["b"], D.groupby("group").effective_sets.mean()
    out = dict(eq6=b, K=K, G=G, G_se=single["se"], largest_distance_up_to_20_sets=np.abs(G * eq7(x, K) - b * np.log1p(x)).max(),
               growth={str(n): dict(eq7=G * eq7(n, K), eq6=b * np.log1p(n)) for n in (5, 10, 20)}, against_the_logarithm=against_the_logarithm(D), spread_of_K={},
               two_legs=two_legs(b, G), groups=dict(all=len(sets), trained=int((sets > 0).sum()), up_to_20=int((sets <= 20).sum()),
                                                    in_the_middle=int(sets.between(K / 10 ** .5, K * 10 ** .5).sum())))
    for K1, K2 in ((1, 5), (1, 100)):                                                     # the second is Fig. 5B
        o = absolute(D, average_of_eq7(E, K1, K2))
        out["spread_of_K"][f"{K1} to {K2}"] = dict(K1=K1, K2=K2, G=o["b"], against_the_logarithm=o["loglik"] - logarithm["loglik"])
    json.dump(out, open(here / "results" / "logarithm.json", "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))
