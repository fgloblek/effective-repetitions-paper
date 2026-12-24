# Copyright (C) 2026 Fran Globlek
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Published bar speeds in the bench press and the two laws of the paper that need no model (Eqs. 2 and 3)."""
import numpy as np

# load in % of 1RM: (repetitions to failure, velocity loss at failure in %, {velocity loss: % of repetitions done})
MEN_2020 = {        # Rodriguez-Rosell et al., J. Strength Cond. Res. 34, 2537 (2020), 20 men
    50: (25.2, 84.8, {10: 23.0, 20: 39.4, 30: 53.7, 40: 66.1, 50: 76.5, 60: 84.8}),
    60: (19.3, 83.7, {10: 21.3, 20: 37.4, 30: 51.1, 40: 63.5, 50: 74.6, 60: 83.2}),
    70: (12.3, 79.3, {10: 23.4, 20: 38.4, 30: 52.2, 40: 64.7, 50: 75.9, 60: 85.9}),
    80: (7.7, 73.9, {10: 29.7, 20: 44.2, 30: 57.4, 40: 69.3, 50: 79.8, 60: 88.9}),
}
_v = [15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75]
MEN_2017 = {        # Gonzalez-Badillo et al., Int. J. Sports Med. 38, 217 (2017), 22 men
    50: (25.7, 84.7, dict(zip(_v, [31.2, 39.1, 46.4, 53.3, 59.7, 65.6, 71.0, 75.9, 80.3, 84.2, 87.6, 90.6, 93.0]))),
    55: (22.7, 83.2, dict(zip(_v, [31.4, 39.3, 46.7, 53.6, 60.1, 66.1, 71.6, 76.7, 81.3, 85.5, 89.2, 92.4, 95.1]))),
    60: (19.6, 82.5, dict(zip(_v, [29.8, 37.3, 44.3, 51.1, 57.4, 63.4, 69.0, 74.2, 79.1, 83.6, 87.7, 91.4, 94.8]))),
    65: (16.2, 80.4, dict(zip(_v, [32.1, 39.8, 47.1, 53.9, 60.4, 66.4, 72.0, 77.2, 82.0, 86.3, 90.3, 93.8, 96.9]))),
    70: (12.6, 79.2, dict(zip(_v, [31.5, 38.7, 45.7, 52.3, 58.6, 64.5, 70.1, 75.4, 80.4, 85.0, 89.3, 93.3, 96.9]))),
}
MEN_2026 = {        # Rodiles-Guerrero et al., J. Hum. Kinet. 101, 35 (2026), 14 men
    60: (19.5, 81.29, {10: 22.7, 15: 30.3, 20: 37.7, 25: 44.7, 30: 51.4, 35: 57.7, 40: 63.7, 45: 69.3, 50: 74.7,
                       55: 79.6, 60: 84.3, 65: 88.5, 70: 92.5, 75: 96.1}),
}
_v = [10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70]
_w = {              # Bachero-Mena et al., J. Hum. Kinet. 95, 111 (2025), women
    50: (43.3, 79.2, [10.1, 17.2, 24.2, 31.2, 38.0, 44.8, 51.4, 58.0, 64.5, 70.9, 77.1, 83.3, 89.4]),
    60: (25.1, 76.5, [14.6, 22.1, 29.4, 36.6, 43.6, 50.5, 57.2, 63.7, 70.2, 76.4, 82.5, 88.5, 94.3]),
    70: (18.5, 73.3, [15.5, 22.9, 30.5, 37.6, 44.7, 51.8, 58.8, 65.6, 72.3, 78.9, 85.5, 91.8, 98.2]),
    80: (10.9, 63.7, [22.3, 30.1, 37.7, 45.2, 52.5, 59.7, 66.7, 73.6, 80.3, 86.9, 93.3, 99.5]),
}
WOMEN_2025 = {k: (n, v, {a: b for a, b in zip(_v, t) if a < v}) for k, (n, v, t) in _w.items()}
MEN = {"men 2020": MEN_2020, "men 2017": MEN_2017, "men 2026": MEN_2026}
ALL = {**MEN, "women 2025": WOMEN_2025}


def share(m, N, r):
    """Eq. 3: share of the dose in the last m of N repetitions; r = speed at failure / speed of the first repetition."""
    return (np.sqrt(r * r + (1 - r * r) * m / N) - r) / (1 - r)


def done(velocity_loss, r):
    """Eq. 2: share of the repetitions done at this velocity loss."""
    q = velocity_loss
    return (2 * q - q * q) / (1 - r * r)


def last_part(part, r):
    """Share m/N of the repetitions that carries this part of the dose: the inverse of Eq. 3."""
    return ((r + part * (1 - r)) ** 2 - r * r) / (1 - r * r)


def share_from_speeds(N, loss_at_failure, table, m):
    """The same share from a measured speed curve: time per repetition is 1 / speed, force is constant."""
    speed = np.array([1.0] + [1 - k / 100 for k in table] + [1 - loss_at_failure / 100])
    p = np.array([0.0] + [q / 100 for q in table.values()] + [1.0])
    keep = np.concatenate([[True], np.diff(np.maximum.accumulate(p)) > 1e-9])
    p, speed = p[keep], speed[keep]
    speed[-1] = 1 - loss_at_failure / 100
    x = np.linspace(0, 1, 20001)
    t = 1 / np.interp(x, p, speed)
    total = np.concatenate([[0], np.cumsum((t[1:] + t[:-1]) / 2 * np.diff(x))])
    return 1 - np.interp(1 - np.asarray(m) / N, x, total) / total[-1]


# speed at failure over speed of the first repetition by load, men in the bench press, for the training studies
_LOADS = np.array([.30, .40, .50, .55, .60, .65, .70, .75, .80, .85])
_R = np.array([.11, .13, .152, .168, .175, .196, .208, .243, .261, .359])


def r_of_load(load):
    return np.interp(load, _LOADS, _R)
