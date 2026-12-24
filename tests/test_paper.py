# Copyright (C) 2026 Fran Globlek
# SPDX-License-Identifier: AGPL-3.0-or-later
"""python -m pytest. The numbers of the paper against the files in results/, and those files against a fresh run."""
import json
import pathlib
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

here = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(here))

from model import hand
from model.growth import absolute, average_of_eq7, eq7
from model.muscle import Lifter, Params
from model.sets import PRESETS, run, straight_goal

read = lambda name: json.load(open(here / "results" / f"{name}.json"))
N, G, B = read("numbers"), read("growth"), read("bar_speed")


def test_bar_speed():
    assert B["eq2_values"] == 103 and B["eq2_rms_men"] == pytest.approx(2.2, abs=.05)
    assert B["per_repetition_rms"] == pytest.approx(13.5, abs=.05) and B["women_mean"] == pytest.approx(8.2, abs=.05)
    assert B["largest_share_difference"] < .03


def test_default_parameters_are_the_fitted_ones():
    fitted = read("parameters")["parameters"]
    assert all(getattr(Params(), k) == pytest.approx(v, rel=1e-12) for k, v in fitted.items())


def test_set_types_of_figure_3():
    minutes = dict(singles6=1.7, singles8=2.7, doubles10=3.1, doubles8=2.7, pitt=2.9, drops10=4.7, rounds=4.7, myoreps=7.0, restpause=5.2,
                   musclerounds=5.5, drops25=5.9, straight3=7.7, straight2=7.8, **{"5x5": 10.5})
    assert N["goal"] == pytest.approx(2.391, abs=5e-4)
    assert {k: round(N["types"][k]["minutes"], 1) for k in PRESETS} == minutes


def test_set_types_from_scratch():
    lifter = Lifter(replace(Params(), **read("parameters")["parameters"]))
    goal = straight_goal(lifter)
    assert goal == pytest.approx(N["goal"], rel=1e-9)
    for k, s in PRESETS.items():
        assert run(lifter, s, goal=goal).minutes == pytest.approx(N["types"][k]["minutes"], rel=1e-9)


def test_other_simulated_numbers():
    assert round(N["pause"]["2"]["best"]) == 8 and round(N["pause"]["4"]["best"]) == 11
    assert all(14 <= round(100 * (1 - v)) <= 18 for k, v in N["matched"].items() if k.startswith("4x5"))
    assert all(10 <= round(100 * (1 - v)) <= 14 for k, v in N["matched"].items() if k.startswith("3x"))
    t = N["trial"]["without the trial, lowering 2 s, path 0.4 m"]
    assert (round(t["straight"]["seconds"]), round(t["myo-reps"]["seconds"])) == (342, 138)
    t = N["trial"]["with the trial, lowering 2 s, path 0.4 m"]
    assert (round(t["straight"]["seconds"]), round(t["myo-reps"]["seconds"])) == (336, 159)
    assert [round(x, 1) for x in N["faster_range"]["singles6"]] == [3.8, 5.9]
    assert N["slow_lifts"]["10RM, 2 s"]["dose"] == pytest.approx(1.21, abs=.005) and N["slow_lifts"]["20RM, 2 s"]["dose"] == pytest.approx(1.47, abs=.005)


def test_other_numbers():
    o = read("other_numbers")
    assert o["speed at failure"]["men"] == pytest.approx(1.66, abs=.01) and o["speed at failure"]["last_five_in_slowest_lifts"] == pytest.approx(2.5, abs=.05)
    f = o["force in slow lifts"]["20RM"]
    assert (round(f["first"], 1), round(f["last"], 1)) == (.3, 1.0)
    assert [round(o["two blocks"][k]["share_of_the_goal"], 2) for k in ("restpause", "myoreps")] == [.98, .93]
    assert [round(q["seconds"]) for q in o["drop sets by hand"].values()] == [112, 263, 126, 429]
    drops = o["size of a load drop, minutes to the goal"].values()
    assert all(m[d] < 1.21 * m["10%"] for m in drops for d in ("5%", "7.5%", "12.5%", "15%")) and [round(m["25%"] / m["10%"], 1) for m in drops] == [1.4, 2.0, 1.9]
    p = o["pause for one more repetition"]
    assert [(round(p[k]["after_a_set_to_failure"]), round(p[k]["after_four_more_mini_sets"])) for k in ("6RM", "10RM", "20RM")] == [(9, 34), (6, 21), (4, 17)]


def test_constant_force():
    "Appendix A: the largest fibers lose part of their share of the force, while the mean over a lift grows"
    L = read("link")
    c, f = L["constant_force"], L["last_five_if_the_force_changed"]
    assert [round(x, 1) for x in c["10RM"]["largest_over_mean"]] == [1.2, 1.0] and round(100 * c["10RM"]["mean"]) == 11
    assert round(c["10RM"]["slow_over_fast"][0], 1) == .3 and .9 < c["10RM"]["slow_over_fast"][1] < 1
    assert [round(-100 * c[k]["largest"]) for k in ("85%", "10RM", "60%", "50%")] == [6, 7, 6, 12]
    assert max(abs(v - f["+0%"]) for v in f.values()) == pytest.approx(.03, abs=.002)


def test_parts_of_a_set():
    "Table 3, the Discussion and Methods, for the press (2 - x) and for an exercise that is hard at the top (1 + x)"
    press, top = (read("link")["curves"][k] for k in ("2 - x", "1 + x"))
    assert all(.55 < v["three_quarters_of_the_time"] < .7 for c in (press, top) for v in c.values())
    assert all(.44 < v["first_half"]["time"] < .47 and .31 < v["first_half"]["dose"] < .39 for v in press.values())
    assert round(100 * top["10RM"]["force"]) == 27 and top["10RM"]["eq3"] < .06 and top["20RM"]["eq3"] == pytest.approx(.15, abs=.006)
    assert all(v["eq3"] < .035 for v in press.values()) and all(top[k]["last_five"] > press[k]["last_five"] for k in press)


def test_next_study():
    "Discussion: people who train one limb in each of two ways, and what slow lifts should add"
    o = read("other_numbers")
    assert o["people for a difference of a fifth"]["people"] == pytest.approx(40, abs=.5)
    assert [round(100 * v) for v in o["growth from ten weekly sets, slow over fast lifts"].values()] == [107, 115]


def test_week_of_training():
    "Table 2 and the programs compared with it"
    w = read("other_numbers")["week"]
    assert [[round(g[k]["minutes"]) for k in ("straight", "restpause", "pitt", "singles6")] for g in w["table"].values()] == [[62, 23, 23, 14], [124, 46, 46, 27], [248, 93, 92, 55]]
    assert [(round(g["goal"], 1), round(g["growth"], 2), round(g["of_twenty_sets"], 2)) for g in w["table"].values()] == [(2.4, .49, .48), (4.8, .71, .69), (9.6, .95, .93)]
    assert all(abs(g[k]["dose"] / g["goal"] - 1) < .06 and abs(g[k]["growth"] - g["growth"]) < .025 for g in w["table"].values() for k in ("straight", "restpause", "pitt", "singles6"))
    assert (round(w["table"]["good"]["restpause"]["growth"], 2), round(w["two_rest_pause_sets_every_five_days"]["growth"], 2)) == (.69, .58)
    q = w["programs"]
    assert [round(x, 1) for x in q["trudel"]] == [2.2, 2.7] and [round(x) for x in q["stevenson"]] == [3, 6, 9]
    assert all(8.5 < x < 10 for x in q["mcdonald"]) and round(sum(q["heavy_duty"]) / 2) == 5 and round(q["jones"]) == 7 and q["mentzer_later_sets"] < 1


def test_session_rule():
    "Appendix E"
    r = read("session_rule")
    c, h = r["constants"]["10"], hand.Hand()
    assert [round(c[k], 2) for k in ("q", "fast", "slow", "lasting")] == [.40, .44, .46, .10] and h.q == .40 and h.fast == .44 and h.slow == .46
    assert (round(c["tau_F"], 1), round(c["tau_M"])) == (h.tau_F, h.tau_M) == (14.2, 182)
    lifter = hand.Lifter()
    assert straight_goal(lifter) == pytest.approx(r["goal"], rel=1e-9)
    for k, s in PRESETS.items():
        assert run(lifter, s, goal=r["goal"]).minutes == pytest.approx(r["types"][k]["minutes"], rel=1e-9)
    assert round(100 * r["dose_rms"]) == 9 and round(100 * r["dose_worst"]) == 16
    assert sum(abs(x) <= .1 for x in r["minutes_ratio"].values()) == 13 and round(r["types"]["5x5"]["minutes"], 1) == 10.4
    assert round(r["recovery"]["rule"], 1) == 1.1 and round(r["recovery"]["full"], 1) == .9


def test_growth():
    b = {k: v["b"] for k, v in G["absolute"].items()}
    assert b["effective sets (Eq. 6)"] == pytest.approx(.335, abs=5e-4) and b["simulated dose"] == pytest.approx(.402, abs=5e-4)
    assert b["every repetition counts the same"] == pytest.approx(.327, abs=5e-4)                                                    # as good as Eq. 6
    assert G["absolute"]["effective sets (Eq. 6)"]["loglik"] - G["absolute"]["every repetition counts the same"]["loglik"] < 1
    assert (G["measurements"], G["groups"], G["studies"]) == (348, 149, 61)
    assert G["single_repetitions"]["difference"] == pytest.approx(.23, abs=.005)
    q = G["within_by_source"]
    assert [round(q[f"{f}, {k} sets"]["b"], 2) for f in ("Robinson", "Robinson without clusters", "Pelland") for k in ("plain", "effective")] == [.05, .67, -.29, .71, .26, .26]
    assert list(G["proximity_studies"].values()) == [13, 11, 0]
    assert G["left_out"]["slope"] == pytest.approx(.72, abs=.006) and [round(x, 1) for x in G["left_out"]["slope_95"]] == [.4, 1.6]


@pytest.mark.skipif(not (here / "data" / "growth.csv").exists(), reason="data/growth.csv is not included, see README.md")
def test_growth_from_scratch():
    D = pd.read_csv(here / "data" / "growth.csv")
    assert absolute(D, np.log1p(D.effective_sets))["b"] == pytest.approx(G["absolute"]["effective sets (Eq. 6)"]["b"], abs=1e-3)


def test_logarithm():
    R = read("logarithm")
    assert (R["G"], R["G_se"]) == pytest.approx((1.23, .09), abs=.005) and R["largest_distance_up_to_20_sets"] < .04
    q = R["against_the_logarithm"]
    assert {k: round(v["5"], 1) for k, v in q.items()} == {"all groups, growth itself": -1.8, "all groups, within studies": -3.4, "at most 20 sets, growth itself": .9,
                                                           "at most 20 sets, within studies": 1.8, "without two studies, growth itself": .3, "without two studies, within studies": .4}
    assert round(max(abs(v[k] - v["5"]) for v in q.values() for k in "38"), 1) == 2.6
    wide, narrow = R["spread_of_K"]["1 to 100"], R["spread_of_K"]["1 to 5"]
    assert (round(narrow["against_the_logarithm"], 1), round(wide["against_the_logarithm"], 1), round(wide["G"], 2)) == (-1.6, -.3, 1.62)
    t, g = R["two_legs"], R["groups"]
    assert (t["people"], *(round(t[k], 2) for k in ("difference", "se", "eq6", "eq7"))) == (85, .35, .03, .37, .40)
    assert (g["all"], g["trained"], g["up_to_20"], g["in_the_middle"]) == (149, 147, 139, 121)


def test_eq7_by_hand():
    "Appendix F: against ln E an S with the slope G/4 in its middle, and its average over an even spread of ln K"
    u = np.linspace(-.5, .5, 201) * np.log(10)
    gap = np.abs(eq7(np.exp(u), 1) - (.5 + u / 4))
    assert gap.max() < .03 and gap.argmax() in (0, 200)
    K = np.exp((np.arange(20000) + .5) / 20000 * np.log(100))
    assert average_of_eq7(10., 1, 100) == pytest.approx(eq7(10., K).mean(), rel=1e-6)
    assert average_of_eq7(10., 1, 1e9) * np.log(1e9) == pytest.approx(np.log1p(10), rel=1e-6)      # Eq. 6
    assert average_of_eq7(10., 5, 5.001) == pytest.approx(eq7(10., 5), rel=1e-3)                   # Eq. 7
