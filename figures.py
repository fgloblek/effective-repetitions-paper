# Copyright (C) 2026 Fran Globlek
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Figures 1 to 5 and C1 from the files in results/ and data/. Run simulate.py, growth.py and logarithm.py first if those have changed."""
import json
import pathlib
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from matplotlib.patches import Circle, FancyBboxPatch

from model.bar_speed import MEN, WOMEN_2025, last_part, share, share_from_speeds
from model.growth import average_of_eq7, center, eq7, leave_one_study_out
from model.muscle import DOSE_LIFT, FAILED, T_LIFT, Lifter, Params
from model.sets import PRESETS, run

here = pathlib.Path(__file__).resolve().parent
read = lambda name: json.load(open(here / "results" / name))
INDIGO, CYAN, TEAL, WINE, SAND, ROSE = "#332288", "#88CCEE", "#44AA99", "#882255", "#DDCC77", "#CC6677"       # Paul Tol, muted
GRAY, DARK_TEAL, DARK_SAND, DARK_ROSE, PALE_ROSE = "#6B6B6B", "#1F6F62", "#6B5A10", "#A8414F", "#F3DCDF"      # the same hues for text and background
SHADES = ["#6E6E22", "#A3A34D", "#C6C688", "#DEDEB8", "#EEEEDC"]                   # olive from dark to light
matplotlib.rcdefaults()                   # the same look on every machine
matplotlib.use("Agg")
for f in (here / "fonts").glob("*.ttf"):   # Fira Sans, SIL Open Font License
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": "Fira Sans", "font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 9.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 9,
                     "axes.titlelocation": "left", "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight"})


def letter(ax, text, dx, dy=1.02):
    ax.text(dx, dy, text, transform=ax.transAxes, fontsize=11, fontweight="semibold", va="bottom")


def save(fig, name):
    fig.savefig(here / "figures" / name)
    plt.close(fig)
    print("figures/" + name)


def clock(ax, x, y, size=17):
    "a small clock that stands for waiting"
    d, m = DrawingArea(size, size), size / 2
    d.add_artist(Circle((m, m), m - 1, fc="white", ec=WINE, lw=1.5))
    for k in range(12):
        s, c = np.sin(k * np.pi / 6), np.cos(k * np.pi / 6)
        d.add_artist(Line2D([m + (m - 3.6 + .8 * (k % 3 > 0)) * s, m + (m - 2.2) * s], [m + (m - 3.6 + .8 * (k % 3 > 0)) * c, m + (m - 2.2) * c], color=WINE, lw=.7))
    d.add_artist(Line2D([m, m, m + .36 * size * .72], [m + .33 * size * .85, m, m], color=WINE, lw=1.3, solid_capstyle="round", solid_joinstyle="round"))
    ax.add_artist(AnnotationBbox(d, (x, y), frameon=False, pad=0, box_alignment=(.5, .5)))


def figure1():
    "one set as ten tiles, and the same dose in two ways"
    b = Lifter(replace(Params(), **read("parameters.json")["parameters"]))
    q = b.muscle.lift(b.rm_load(10) * b.rm)["rows"]
    q = q[q[:, FAILED] == 0]
    T, D = q[:, T_LIFT], q[:, DOSE_LIFT]
    F, S, n = D / T, 100 * D / D.sum(), len(T)
    last = int(np.argmin([abs(S[-m:].sum() - 75) for m in range(1, n + 1)])) + 1           # repetitions that give about three quarters
    fig, (a, c) = plt.subplots(2, 1, figsize=(7.2, 4.0), gridspec_kw=dict(height_ratios=[1.25, 1], hspace=.32, left=.02, right=.985, top=.93, bottom=.1))
    x, gap, h = 0., .035, F / F[0]
    for i in range(n):
        dark = i >= n - last
        a.bar(x, h[i], T[i], align="edge", color=INDIGO if dark else SAND, lw=0)
        a.text(x + T[i] / 2, h[i] / 2, str(i + 1), ha="center", va="center", fontsize=10, color="white" if dark else "#222222")
        a.text(x + T[i] / 2, h[i] + .025, f"{S[i]:.0f}%", ha="center", va="bottom", color="#222222" if dark else GRAY)
        if i == n - last:
            start = x
        x += T[i] + gap
    x -= gap
    a.annotate("", xy=(-.22, 0), xytext=(-.22, 1), arrowprops=dict(arrowstyle="<->", lw=1, shrinkA=0, shrinkB=0))
    a.text(-.32, .5, "tension", rotation=90, ha="right", va="center")
    a.plot([start, start, x, x], [-.05, -.1, -.1, -.05], color="#222222", lw=1)
    names = "zero one two three four five six seven eight nine ten".split()
    a.text((start + x) / 2, -.14, f"the last {names[last]} repetitions give about three quarters of the dose", ha="center", va="top")
    a.text(0, -.14, "width: time of the lift, area: dose", va="top", color=GRAY)
    a.set(xlim=(-.62, x + .02), ylim=(-.3, 1.12))
    a.axis("off")
    a.set_title("One set of ten to failure. The tension stays nearly the same, the lifts get longer", x=.035)
    goal, floor = run(b, PRESETS["straight3"], blocks=3).dose, S[n - last] / 100
    for y, key, name in ((1, "straight3", "three straight 10RM sets"), (0, "singles6", "a 6RM set, then singles")):
        s, t = run(b, PRESETS[key], goal=goal), 0.
        c.plot([0, s.minutes], [y, y], color="#C8C8C8", lw=1.2, zorder=0)
        for e in s.events:
            if e.kind in ("pause", "rest"):
                c.bar(t / 60, .5, e.seconds / 60, bottom=y - .25, align="edge", color=PALE_ROSE, lw=0, zorder=1)
            if e.kind == "rest":
                clock(c, t / 60 + e.seconds / 120 - .33, y)
                c.text(t / 60 + e.seconds / 120 - .13, y, f"{e.seconds / 60:.0f} min rest", color=WINE, va="center")
            if e.kind == "rep":
                c.bar(t / 60, .5, e.lift / 60, bottom=y - .25, align="edge", color=INDIGO if e.dose > floor - .004 else SAND, lw=0, zorder=2)
            t += e.seconds
        c.text(0, y + .32, name, va="bottom")
        c.text(s.minutes + .06, y, f"{s.minutes:.1f} min", va="center", fontsize=10, fontweight="semibold")
        if key == "singles6":
            clock(c, s.minutes + .92, y)
            c.text(s.minutes + 1.12, y, f"only {s.total('pause'):.0f} s of rest, a few seconds at a time", color=WINE, va="center")
    c.set(xlim=(-.27, 8.45), ylim=(-.45, 1.75), yticks=[], xticks=range(9), xlabel="Minutes")
    c.spines["left"].set_visible(False)
    c.spines["bottom"].set_bounds(0, 8)
    c.set_title("The same dose in two ways", x=.035)
    letter(a, "A", .003, 1.015)
    letter(c, "B", .003, 1.02)
    save(fig, "figure1_opening.png")


def figure2():
    "bar speed during sets to failure, the share of the last repetitions, and effective repetitions"
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=.42, width_ratios=[1, 1.25, 1], left=.075, right=.99, top=.9, bottom=.165))
    q, r = np.linspace(0, 1, 200), .175
    a.plot(100 * q, np.sqrt(r ** 2 + (1 - r ** 2) * (1 - q)), color="k", lw=1.4)
    a.plot(100 * q, 1 - (1 - r) * q, color=GRAY, lw=1.2, ls="--")
    for table, size, color in zip(MEN.values(), (8.5, 5.4, 2.6), (CYAN, SAND, INDIGO)):      # they lie on top of each other
        _, loss, t = table[60]
        a.plot(list(t.values()) + [100], [1 - k / 100 for k in t] + [1 - loss / 100], "o", color=color, ms=size, mew=0, zorder=3)
    a.text(100, 1.0, "loses the same\nper second (Eq. 2)", ha="right", va="center", linespacing=1.1)
    a.text(0, .22, "loses the same\nper repetition", color=GRAY, va="center", linespacing=1.1)
    a.set(xlim=(-4, 105), ylim=(0, 1.12), xticks=[0, 25, 50, 75, 100], yticks=[0, .2, .4, .6, .8, 1], xlabel="Repetitions completed (%)", ylabel="Bar speed / first repetition", title="Men, 60% of 1RM")
    m = np.linspace(0, 1, 401)
    b.fill_between(100 * m, 100 * share(m, 1, .36), 100 * share(m, 1, .15), color=SAND, alpha=.8, lw=0)
    b.plot([0, 100], [0, 100], color=GRAY, lw=1.2, ls="--")
    for table, color, style in [(t, INDIGO, "-") for t in MEN.values()] + [(WOMEN_2025, ROSE, "-")]:
        for _, loss, t in table.values():
            b.plot(100 * m, 100 * share_from_speeds(1, loss, t, m), color=color, lw=1. if color == ROSE else .8, ls=style)
    b.plot([0, 60, 60], [75, 75, 0], color="k", lw=.8, ls=":")
    b.plot(60, 75, "o", color="k", mfc="white", ms=5.5, mew=1.2, zorder=4)
    b.text(0, 106, "men", color=INDIGO, va="top")
    b.text(20, 106, "women", color=DARK_ROSE, va="top")
    b.text(0, 94, "band: Eq. 3", color=DARK_SAND, va="top")
    b.text(103, 12, "equal\ncounting", color=GRAY, ha="right", va="center", linespacing=1.1)
    b.set(xlim=(-3, 105), ylim=(-3, 105), xticks=[0, 20, 40, 60, 80, 100], yticks=[0, 25, 50, 75, 100], xlabel="Last repetitions (% of the set)", ylabel="Share of the dose (%)", title="50 to 80% of 1RM")
    for table, mark, color, face in [(t, "o", INDIGO, INDIGO) for t in MEN.values()] + [(WOMEN_2025, "s", ROSE, ROSE)]:
        for N, loss, t in table.values():
            k = np.linspace(0, N, 801)
            c.plot(N, np.interp(.75, share_from_speeds(N, loss, t, k), k), mark, color=color, mfc=face, ms=4.2, mew=1, zorder=3)
    N = np.linspace(4, 46, 50)
    c.fill_between(N, N * last_part(.75, .15), N * last_part(.75, .36), color=SAND, alpha=.75, lw=0)
    c.axhline(5, color=GRAY, lw=1.1, ls=":")
    c.text(45, 4, "last five", color=GRAY, ha="right", va="top")
    c.text(30, 24, "Eq. 3", color=DARK_SAND, ha="right")
    c.text(28.5, 12.7, "men", color=INDIGO)
    c.text(39, 18.6, "women", color=DARK_ROSE, ha="center")
    c.set(xlim=(3, 46), ylim=(0, 31), xticks=[10, 20, 30, 40], xlabel="Repetitions to failure", ylabel="Last repetitions that\ngive three quarters", title="Effective repetitions")
    for ax, s, dx in zip((a, b, c), "ABC", (-.25, -.2, -.25)):
        letter(ax, s, dx, 1.04)
    save(fig, "figure2_repetitions.png")


def figure3():
    "fourteen set types up to the dose of three straight sets"
    N = read("numbers.json")
    Y, goal = N["types"], N["goal"]
    order = sorted(PRESETS, key=lambda k: Y[k]["minutes"])
    n, y, H, size = len(order), np.arange(len(order))[::-1], .7, 10.5
    fig, (a, b, r, c) = plt.subplots(1, 4, figsize=(9.3, 4.5), gridspec_kw=dict(width_ratios=[2.05, .58, .68, 4.0], wspace=.06))
    for ax in (a, b, r, c):
        ax.set_ylim(-.6, n + .6)
        ax.tick_params(labelsize=size)
    top = n - .28
    until_goal = lambda k: PRESETS[k].minis == "goal"
    for yy, k in zip(y, order):
        left = 0.
        for j, d in enumerate(Y[k]["doses"]):
            a.barh(yy, d, left=left, height=H, color="none", edgecolor="#8A8A8A", linewidth=.6)
            a.barh(yy, min(d, goal - left), left=left, height=H, color=SHADES[j], edgecolor="white", linewidth=.8)
            left += d
        first = Y[k]["doses"][0]
        a.text(.08 if first > .7 else .05, yy, "as needed" if until_goal(k) else f"{first:.1f}", va="center", fontsize=size, color="white")
    a.axvline(goal, ymax=(n + .2) / (n + 1.2), color="black", lw=1, ls=(0, (3, 2)))
    a.text(goal, top, "three straight sets,\n3 min rests", ha="center", va="bottom", fontsize=size, linespacing=1)
    a.set(xlim=(0, 4.05), xticks=range(5), yticks=y)
    a.set_yticklabels([PRESETS[k].name.replace(" x ", " × ") for k in order])
    a.get_yticklabels()[order.index("straight3")].set_fontweight("bold")
    a.spines["bottom"].set_bounds(0, 4)
    a.tick_params(axis="y", length=0)
    a.set_xlabel("Dose of successive blocks\n(1 = one fresh 10RM set to failure)", fontsize=11)
    blocks = {k: Y[k]["blocks"] for k in order}
    tint, norm = LinearSegmentedColormap.from_list("olive", ["#F8F8F0", SHADES[3], SHADES[2]]), Normalize(min(blocks.values()), max(blocks.values()))
    for yy, k in zip(y, order):
        b.add_patch(FancyBboxPatch((.13, yy - H / 2), .74, H, boxstyle="round,pad=0,rounding_size=.09", mutation_aspect=2.2, facecolor=tint(norm(blocks[k])), edgecolor="none"))
        b.text(.5, yy, "1" if until_goal(k) else f"{blocks[k]:.1f}", va="center", ha="center", fontsize=size)
        r.text(.5, yy, f"{Y[k]['gap'] / 60:.0f} min" if Y[k]["rest"] else "–", va="center", ha="center", fontsize=size)
    for ax, s, lim in ((b, "blocks\nneeded", (0, 1)), (r, "rest\nbetween", (-.12, 1))):
        ax.text(.5, top, s, ha="center", va="bottom", fontsize=size, linespacing=1)
        ax.set_xlim(*lim)
        ax.set_axis_off()
    r.plot([-.07, -.07], [-.35, n + .5], color="#C4C4C4", lw=.7)
    left = np.zeros(n)
    for part, label, color in (("lift", "lifting", INDIGO), ("lower", "lowering", TEAL), ("failed", "failed attempts", WINE), ("pause", "rest within a block", "#DCDCDC"), ("rest", "rest between blocks", "#9E9E9E")):
        v = np.array([Y[k][part] for k in order]) / 60
        c.barh(y, v, left=left, height=H, color=color, label=label, edgecolor="white", linewidth=.4)
        left += v
    for yy, x in zip(y, left):
        c.text(x + .08, yy, f"{x:.1f}", va="center", fontsize=size)
    c.set(xlim=(0, 11.3), xticks=range(0, 12, 2), yticks=[])
    c.set_xlabel("Minutes to the dose of\nthree straight sets", fontsize=11)
    c.legend(loc="upper right", fontsize=size, bbox_to_anchor=(1.01, .97), handlelength=1.1)
    for ax, s, dx in ((a, "A", -1.02), (b, "B", .02), (r, "C", .1), (c, "D", -.02)):
        letter(ax, s, dx, 1.05)
    save(fig, "figure3_cluster_sets.png")


def figure4():
    "growth against effective sets"
    D, N = pd.read_csv(here / "data" / "growth.csv"), read("growth.json")
    b, band, slope = N["absolute"]["effective sets (Eq. 6)"]["b"], N["sd_between_studies"], N["left_out"]["slope"]
    g = D.groupby("group").agg(file=("file", "first"), E=("effective_sets", "mean"), y=("growth", "mean"), v=("variance", "mean")).reset_index()
    g["w"] = 1 / (g.v + .19 ** 2 + .3 ** 2)
    mean = lambda t, x: (np.average(t[x], weights=t.w), np.average(t.y, weights=t.w), np.sqrt(1 / t.w.sum()))
    bins = np.array([mean(t, "E") for _, t in g.groupby(pd.cut(g.E, [-1, .1, 1.5, 3, 4.5, 6.5, 9.5, 13, 20, 40]), observed=True)])
    diamonds = dict(fmt="D", ms=5.5, mfc="white", mec="k", mew=1.1, ecolor="k", elinewidth=1, zorder=4)
    kinds = (("Robinson", INDIGO, INDIGO, "o", "24 studies of proximity to failure"), ("Pelland", TEAL, DARK_TEAL, "^", "37 studies of weekly sets"))
    fig = plt.figure(figsize=(7.2, 3.45))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.5, 1], height_ratios=[1.5, 1], wspace=.27, hspace=.8, left=.075, right=.955, top=.93, bottom=.125)
    a, c, d = fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])

    x = np.linspace(0, 31, 300)
    a.fill_between(x, b * np.log1p(x) - band, b * np.log1p(x) + band, color="0.89", lw=0, zorder=0)
    a.plot(x, b * np.log1p(x), color="k", lw=1.8, zorder=3)
    for file, color, _, mark, _ in kinds:
        t = g[g.file == file]
        a.scatter(t.E, t.y, s=6 + 26 * t.w / g.w.max(), color=color, marker=mark, alpha=.55, lw=0, zorder=2)
    a.errorbar(bins[:, 0], bins[:, 1], yerr=bins[:, 2], **diamonds)
    for _, q in g[g.y < -1.5].iterrows():                                                  # below the axis
        a.annotate(f"{q.y:.1f}".replace("-", "−"), xy=(q.E, -1.5), xytext=(q.E, -1.1), ha="center", color=GRAY, fontsize=8, arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=.8, shrinkA=0, shrinkB=0))
    keys = [Line2D([], [], marker=mark, color=color, alpha=.6, lw=0, mew=0, ms=5.2) for _, color, _, mark, _ in kinds] + [Line2D([], [], marker="D", mfc="white", mec="k", mew=1.1, lw=0, ms=5.5)]
    legend = a.legend(keys, [k[4] for k in kinds] + ["groups at similar dose, mean ± s.e."], loc="upper right", bbox_to_anchor=(1.01, 1.02), fontsize=8.5, handletextpad=.3, labelspacing=.35)
    for text, color in zip(legend.get_texts(), (INDIGO, DARK_TEAL, "k")):
        text.set_color(color)
    a.set(xlim=(-1, 31), ylim=(-1.5, 3.35), xlabel="Effective sets per week", ylabel="Growth (% per week)", yticks=[-1, 0, 1, 2, 3], yticklabels=["−1", "0", "1", "2", "3"], title="Growth against dose")

    w = 1 / (D.variance.to_numpy(float) + .19 ** 2 + .10 ** 2)
    p, o = center(D, leave_one_study_out(D, np.log1p(D.effective_sets))[0], w), center(D, D.growth, w)
    t = pd.DataFrame(dict(p=p, y=o, w=w))[np.abs(p) > 1e-9]
    bins = np.array([mean(q, "p") for _, q in t.groupby(pd.qcut(t.p, 7), observed=True)])
    c.plot([-.45, .45], [-.45, .45], color=GRAY, lw=1, ls=(0, (4, 3)), zorder=1)
    c.axhline(0, color="0.85", lw=.8, zorder=0)
    c.plot([-.33, .33], [-.33 * slope, .33 * slope], color=WINE, lw=1.4, zorder=1)
    c.errorbar(bins[:, 0], bins[:, 1], yerr=bins[:, 2], **diamonds)
    c.text(.16, .365, "perfect prediction", color=GRAY, ha="right", fontsize=8.5)
    c.text(.44, -.12, f"slope {slope:.2f}", color=WINE, ha="right", fontsize=8.5)
    c.set(xlim=(-.45, .45), ylim=(-.45, .45), xticks=[-.4, -.2, 0, .2, .4], yticks=[-.4, 0, .4], xticklabels=["−0.4", "−0.2", "0", "0.2", "0.4"], yticklabels=["−0.4", "0", "0.4"],
          xlabel="Predicted (% per week)", ylabel="Observed", title="Between groups of a study")

    d.plot([0, 0], [-.45, 1.45], color="0.75", lw=.9, zorder=0)
    for y, (file, color, dark, mark, _), text in zip((0, 1), kinds, ("proximity\nto failure", "weekly sets")):
        for up, name, fill in ((.19, "effective sets", color), (-.19, "plain sets", "white")):
            q = N["within_by_source"][f"{file}, {name}"]
            d.errorbar(q["b"], y + up, xerr=q["se"], fmt=mark, color=color, mfc=fill, mew=1.2, ms=5.5, elinewidth=1.3)
        d.text(-.7, y, text, color=dark, va="center", fontsize=8.5, linespacing=1.05)
    d.text(.37, 1.19, "effective sets", va="center", fontsize=8)
    d.text(.37, .81, "plain sets", va="center", color=GRAY, fontsize=8)
    d.set(xlim=(-.7, .9), ylim=(-.5, 1.55), yticks=[], xticks=[0, .25, .5, .75], xticklabels=["0", "0.25", "0.5", "0.75"])
    d.set_xlabel("Constant of Eq. 6 within studies", x=.66)
    d.set_title("Effective sets against plain sets", y=1.02)
    d.spines["left"].set_visible(False)
    d.spines["bottom"].set_bounds(-.17, .9)
    letter(a, "A", -.115, 1.03)
    letter(c, "B", -.2, 1.03)
    letter(d, "C", -.2, 1.05)
    save(fig, "figure4_growth.png")


def figure5():
    "one curve that levels off, and the average of many, against the logarithm of Eq. 6"
    R, PALE_INDIGO, dash = read("logarithm.json"), "#9A93C6", (0, (4, 2))
    K, G, wide = R["K"], R["G"], R["spread_of_K"]["1 to 100"]
    sets = pd.read_csv(here / "data" / "growth.csv").groupby("group").effective_sets.mean()
    x, eq6 = np.geomspace(.2, 125, 500), lambda x: R["eq6"] * np.log1p(x)
    fig, (a, c) = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True, gridspec_kw=dict(wspace=.17, left=.07, right=.985, top=.905, bottom=.155))

    a.axvspan(K / 10 ** .5, K * 10 ** .5, color="0.94", lw=0, zorder=0)
    a.text(K, 1.71, "nearly straight", ha="center", va="top", color=GRAY, fontsize=8.5)
    a.plot(x[[0, -1]], [G, G], color=GRAY, lw=.8, ls=(0, (1, 2)), zorder=1)
    a.text(.215, G + .025, "fastest growth G", va="bottom", color=INDIGO, fontsize=8.5)
    a.plot(x, G * eq7(x, K), color=INDIGO, lw=2.6, zorder=2)
    a.plot(x, eq6(x), color="k", lw=1.4, ls=dash, zorder=3)
    a.plot(K, G / 2, "o", color=INDIGO, ms=6.5, mec="white", mew=.9, zorder=5)
    a.annotate(f"half of G\nat K = {K} sets", xy=(1.05 * K, G / 2 - .015), xytext=(17.5, .37), color=INDIGO, fontsize=8.5, va="center",
               arrowprops=dict(arrowstyle="-", color=INDIGO, lw=.8, shrinkA=1, shrinkB=3))
    a.text(33, 1.33, "Eq. 6", ha="right", va="bottom", fontsize=9)
    a.text(120, 1.03, "Eq. 7", ha="right", va="top", color=INDIGO, fontsize=9)
    a.vlines(sets[sets > 0], 0, .055, color=GRAY, lw=.55, alpha=.55, zorder=1)
    a.text(122, .075, "groups in the studies", ha="right", va="bottom", color=GRAY, fontsize=8)

    for k in np.geomspace(wide["K1"], wide["K2"], 6):
        c.plot(x, wide["G"] * eq7(x, k), color=PALE_INDIGO, lw=.9, zorder=1)
        c.plot(k, wide["G"] / 2, "o", color=INDIGO, ms=4, mec="white", mew=.6, zorder=4)
    c.plot(x, wide["G"] * average_of_eq7(x, wide["K1"], wide["K2"]), color=INDIGO, lw=2.6, zorder=2)
    c.plot(x, eq6(x), color="k", lw=1.4, ls=dash, zorder=3)
    c.text(.8, wide["G"] / 2, "half of G", ha="right", va="center", color=INDIGO, fontsize=8.5)
    c.legend([Line2D([], [], color=PALE_INDIGO, lw=.9), Line2D([], [], color=INDIGO, lw=2.6), Line2D([], [], color="k", lw=1.4, ls=dash)],
             ["single people", "their average", "Eq. 6"], loc="upper left", bbox_to_anchor=(-.01, 1.03), labelspacing=.3, handlelength=1.9, fontsize=8.5)

    ticks = [.2, .5, 1, 2, 5, 10, 20, 50, 100]
    for ax, title in ((a, "One curve that levels off"), (c, "Many curves that level off at different doses")):
        ax.set(xscale="log", xlim=(.2, 125), ylim=(0, 1.75), xticks=ticks, xticklabels=[f"{t:g}" for t in ticks], yticks=[0, .5, 1, 1.5],
               xlabel="Effective sets per week", title=title)
        ax.minorticks_off()
    a.set_ylabel("Growth (% per week)")
    c.tick_params(labelleft=True)
    letter(a, "A", -.125, 1.03)
    letter(c, "B", -.09, 1.03)
    save(fig, "figure5_logarithm.png")


def figureC1():
    "the model, the force on the largest fibers with fast and slow lifts, and the three parts of fatigue over three sets"
    P = replace(Params(), **read("parameters.json")["parameters"])
    b = Lifter(P)
    w = b.rm_load(10)
    force = {}
    for name, seconds in (("fast", 0.), ("slow", 2.)):                                      # each at its own 20RM
        s = Lifter(replace(P, lift_time=seconds))
        q = s.muscle.lift(s.rm_load(20) * s.rm)["rows"]
        q = q[q[:, FAILED] == 0]
        force[name] = q[:, DOSE_LIFT] / q[:, T_LIFT]
    top, state, t = b.muscle.top, None, 0.
    parts = lambda s: [float(a[top].mean()) for a in s[:3]]
    clock, lost, sets = [0.], [[0., 0., 0.]], []
    for k in range(3):
        begin, failed = t, False
        while not failed:
            r = b.muscle.lift(w * b.rm, state, 1)
            failed, state, t = r["rows"][-1, FAILED] > 0, r["state"], t + r["t"]
            clock.append(t)
            lost.append(parts(state))
        sets.append((begin, t))
        if k < 2:
            for x in np.linspace(0, 180, 61)[1:]:
                clock.append(t + x)
                lost.append(parts(b.rest(state, x)))
            state, t = b.rest(state, 180.), t + 180
    clock, lost = np.array(clock) / 60, 100 * np.array(lost)

    fig = plt.figure(figsize=(7.2, 4.45))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.3], hspace=.34, wspace=.28, left=.075, right=.985, top=.97, bottom=.105)
    a = fig.add_subplot(gs[0, :])
    a.set(xlim=(0, 100), ylim=(0, 34))
    a.axis("off")

    def box(x, y, width, name, note, color):
        a.add_patch(FancyBboxPatch((x, y), width, 10, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec=color, lw=1.4))
        a.text(x + width / 2, y + 6.8, name, ha="center", va="center", fontsize=9.5)
        a.text(x + width / 2, y + 3, note, ha="center", va="center", fontsize=8, color=GRAY)

    def arrow(start, end, color="#222222"):
        a.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", lw=1.1, color=color, shrinkA=0, shrinkB=0, mutation_scale=9))
    box(1, 20, 16, "Drive", "maximal intent", INDIGO)
    box(28, 20, 19, "Motor units", "130, recruited by size", INDIGO)
    box(58, 20, 18, "Muscle fibers", "Hill force, 2 types", INDIGO)
    box(86, 20, 13, "Bar", "load, inertia", INDIGO)
    box(35, 1.5, 34, "Fatigue on three time scales", f"fast {P.tau_F:.0f} s, slow {P.tau_M / 60:.1f} min, session-long 1 h", WINE)
    for s, e in (((17.6, 25), (27.4, 25)), ((47.6, 25), (57.4, 25)), ((76.6, 27.3), (85.4, 27.3)), ((85.4, 22.7), (76.6, 22.7))):
        arrow(s, e)
    for x, y, s, v in ((22.5, 26.4, "firing", "bottom"), (52.5, 26.4, "calcium", "bottom"), (81, 28.6, "force", "bottom"), (81, 21.3, "speed,\nlength", "top")):
        a.text(x, y, s, ha="center", va=v, fontsize=8)
    arrow((65, 19.5), (65, 12), WINE)
    arrow((61, 12), (61, 19.5), WINE)
    a.plot([34.5, 9], [6.5, 6.5], color=WINE, lw=1.1)
    arrow((9, 6.4), (9, 19.5), WINE)
    for x, y, s, h in ((66.2, 15.8, "work", "left"), (59.8, 15.8, "less force", "right"), (21.5, 8.6, "less drive", "center")):
        a.text(x, y, s, ha=h, va="center", fontsize=8, color=WINE)
    c = fig.add_subplot(gs[1, 0])
    for name, color, mark, text, where in (("fast", INDIGO, "o", "as fast as possible", (.8, 1.07)), ("slow", TEAL, "s", "two seconds per lift", (20.4, .3))):
        y = force[name] / force["fast"][0]
        c.plot(np.arange(1, len(y) + 1), y, "-" + mark, color=color, ms=3.4, mfc=color if name == "fast" else "white")
        c.text(*where, text, color=DARK_TEAL if color == TEAL else color, ha="left" if name == "fast" else "right")
    c.set(xlim=(.2, 20.8), ylim=(0, 1.2), xticks=[1, 5, 10, 15, 20], yticks=[0, .5, 1], xlabel="Repetition of a 20RM set", ylabel="Force on the largest fibers", title="Slow lifts reach the same force in the end")
    d = fig.add_subplot(gs[1, 1])
    for s in sets:
        d.axvspan(s[0] / 60, s[1] / 60, color="0.92", lw=0)
    for k, (color, style, name, where) in enumerate(((INDIGO, "-", "fast", (1.6, 3.8)), (TEAL, (0, (5, 1.5)), "slow", (2.3, 14.6)), (WINE, (0, (1.5, 1.2)), "session-long", (5.2, 7.4)))):
        d.plot(clock, lost[:, k], color=color, lw=1.6, ls=style)
        d.text(*where, name, color=DARK_TEAL if color == TEAL else color, va="center")
    d.set(xlim=(0, clock[-1] * 1.01), ylim=(0, 22), yticks=[0, 5, 10, 15, 20], xlabel="Minutes", ylabel="Loss of capacity (%)", title="Three sets, three minutes of rest")
    letter(a, "A", -.055, .93)
    letter(c, "B", -.15)
    letter(d, "C", -.13)
    save(fig, "figureC1_model.png")


if __name__ == "__main__":
    figure1()
    figure2()
    figure3()
    figureC1()
    if (here / "data" / "growth.csv").exists():
        figure4()
        figure5()
    else:
        print("figures 4 and 5 need data/growth.csv, see Data in README.md")
