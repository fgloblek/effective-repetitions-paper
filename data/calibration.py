# Copyright (C) 2026 Fran Globlek
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Published data that the nine parameters are fitted to. Bench press unless noted."""

# repetitions to failure and velocity loss: Rodriguez-Rosell et al. 2020
REPS = {0.80: 7.7, 0.70: 12.3, 0.60: 19.3, 0.50: 25.2}
LOSS_AT_FAILURE = {0.50: 84.8, 0.60: 83.7, 0.70: 79.3, 0.80: 73.9}
LOSS_LOADS = (0.50, 0.60, 0.70, 0.80)
PERCENT_DONE = {        # velocity loss: % of the possible repetitions done at 50, 60, 70, 80% of 1RM
    10: (23.0, 21.3, 23.4, 29.7),
    20: (39.4, 37.4, 38.4, 44.2),
    30: (53.7, 51.1, 52.2, 57.4),
    40: (66.1, 63.5, 64.7, 69.3),
    50: (76.5, 74.6, 75.9, 79.8),
    60: (84.8, 83.2, 85.9, 88.9),
}
# heavy loads from the usual repetition table
REPS_HEAVY = {0.955: 2, 0.892: 4, 0.837: 6}

# sets to failure with a constant load: (repetition maximum, rest in s, repetitions of each set)
BETWEEN_SETS = [
    (8, 60.0, (7.4, 4.4, 2.8, 2.4)),                # Willardson and Burkett 2005
    (8, 120.0, (7.7, 5.7, 4.2, 3.9)),
    (8, 300.0, (7.6, 6.5, 6.0, 5.6)),
    (15, 30.0, (14.9, 4.9, 2.4, 1.8, 1.5)),         # Willardson and Burkett 2006a
    (15, 60.0, (14.6, 5.9, 3.6, 3.3, 2.8)),
    (15, 120.0, (14.6, 8.6, 5.6, 5.3, 4.9)),
    (12, 60.0, (11.9, 6.0)),                        # Richmond and Godard 2004
    (12, 180.0, (11.5, 8.0)),
    (12, 300.0, (11.5, 10.0)),
    (9, 60.0, (9.3, 3.3, 2.0, 1.6, 1.6)),           # Willardson and Burkett 2006b, 80% of 1RM
    (9, 120.0, (9.1, 5.1, 3.3, 2.8, 2.5)),
    (9, 180.0, (9.1, 5.9, 4.6, 3.8, 3.5)),
]
BETWEEN_SETS_LIGHT = [                              # the same study, 50% of 1RM
    (30, 60.0, (29.8, 10.0, 7.0, 6.1, 6.0)),
    (30, 180.0, (30.4, 18.2, 14.0, 12.6, 12.2)),
]

# triples until one fails, load of 6.8 repetitions: (pause, repetitions in all, weight). Tsoukos et al. 2026
TRIPLES_LOAD = 6.8
TRIPLES = [(20.0, 11.4, 0.12 * 11.4 + 0.6), (10.0, 7.8, 0.12 * 7.8 + 1.0)]

# myo-reps at 70% of 1RM: load, first pause, later pauses, repetitions of a mini-set, repetitions after the first set
# (from session time and volume load) and its weight. Bradshaw et al. 2026
MYO_REPS = (0.70, 40.0, 20.0, 3, 6.5, 0.12 * 6.5 + 0.6)
