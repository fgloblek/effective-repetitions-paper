# Copyright (C) 2026 Fran Globlek
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Eqs. 2 and 3 against published bar speeds: Table 1, Fig. 2 and the 60% rule. Writes results/bar_speed.json."""
import json
import pathlib

import numpy as np

from model.bar_speed import ALL, MEN, done, last_part, share, share_from_speeds

here = pathlib.Path(__file__).resolve().parent
rms = lambda x: float(np.sqrt(np.mean(np.square(x))))

law, per_rep, women = [], [], []
for name, conditions in ALL.items():
    for N, loss, table in conditions.values():
        r = 1 - loss / 100
        for q, p in table.items():
            (law if name in MEN else women).append(100 * done(q / 100, r) - p)
            if name in MEN:
                per_rep.append(q / (1 - r) - p)
print(f"Eq. 2 in men: {len(law)} values, root mean square difference {rms(law):.1f} points, "
      f"with an equal cost per repetition {rms(per_rep):.1f}; women on average {np.mean(women):+.0f} points")

rows, worst = [], 0
for name, conditions in ALL.items():
    for load, (N, loss, table) in conditions.items():
        r, m = 1 - loss / 100, np.array([1, 3, 5])
        data, eq3 = share_from_speeds(N, loss, table, m), share(m, N, r)
        worst = max(worst, np.abs(data - eq3).max())
        x = np.linspace(0, N, 801)
        three_quarters = float(np.interp(.75, share_from_speeds(N, loss, table, x), x))
        rows.append(dict(group=name, load=load, N=N, r=r, data=data.tolist(), eq3=eq3.tolist(),
                         last_three_quarters=three_quarters, eq3_three_quarters=float(N * last_part(.75, r))))
        print(f"{name:11s} {load}% {N:5.1f} reps r {r:.2f} | last 1, 3, 5: " +
              "  ".join(f"{a:.2f} / {b:.2f}" for a, b in zip(data, eq3)) + f" | 75% in the last {three_quarters:.1f}")
part = [q["last_three_quarters"] / q["N"] for q in rows]
law_part = [q["eq3_three_quarters"] / q["N"] for q in rows]
print(f"largest difference of a share {worst:.3f}; three quarters of the dose in the last {100 * min(part):.0f} to "
      f"{100 * max(part):.0f}% of the repetitions, Eq. 3: {100 * min(law_part):.0f} to {100 * max(law_part):.0f}%")
json.dump(dict(eq2_rms_men=rms(law), eq2_values=len(law), per_repetition_rms=rms(per_rep), women_mean=float(np.mean(women)),
               largest_share_difference=float(worst), conditions=rows), open(here / "results" / "bar_speed.json", "w"), indent=1)
