# Code for *An explicit model of effective repetitions and cluster sets*

F. Globlek, University of Zagreb, 2026. This repository reproduces every number, table and figure of the paper.

## Run it

```
pip install -r requirements.txt
python bar_speed.py       # Eqs. 2 and 3 against published bar speeds              seconds
python fit.py             # checks the fit of the nine parameters                  seconds
python simulate.py        # every simulated number, among them Fig. 3              2 minutes
python link.py            # how the full model leads to the simple one             seconds
python session_rule.py    # the hand rule for whole sessions                       seconds
python other_numbers.py   # Table 2, slow lifts and other single numbers          1 minute 
python growth.py          # growth against dose, 61 studies (needs the data below) seconds
python logarithm.py       # a logarithm or a sigmoid (needs the data below)        seconds
python figures.py         # Figs. 1 to 5 and C1                                    seconds
python -m pytest          # compares all of this with the numbers in the paper
```

The scripts are independent of each other, because the results are included. The order matters only if you change the model.

## Where to find what

| in the paper | script | result |
|---|---|---|
| Eqs. 2 and 3, Table 1, Fig. 2, the 60% rule | `bar_speed.py` | `results/bar_speed.json` |
| Eq. 4, best pauses | `simulate.py` | `results/numbers.json`, `pause` |
| Eq. 6, growth, Fig. 4 | `growth.py` | `results/growth.json` |
| Eq. 7, Appendix F, Fig. 5 | `logarithm.py` | `results/logarithm.json` |
| parameters of the full model, with and without the trial of myo-reps | `fit.py` | `results/parameters*.json` |
| one set and one session in tiles, Fig. 1 | `figures.py` | |
| set types, Fig. 3 | `simulate.py` | `results/numbers.json`, `types` |
| 13 variants, the trial of myo-reps, holds and slow lifts | `simulate.py` | `results/numbers.json` |
| Appendices A and D, why the force hardly changes and how the full model leads to the simple one | `link.py` | `results/link.json` |
| parts of a set in time and dose, Eq. 3 for an exercise that is hard at the top | `link.py` | `results/link.json`, `curves` |
| Table 2, a week of training, and the known programs | `other_numbers.py` | `results/other_numbers.json`, `week` |
| slow lifts, dose with lowering, the size of a load drop, the trials of drop sets, the size of the next study and other single numbers | `other_numbers.py` | `results/other_numbers.json` |
| Appendix E, whole sessions by hand | `session_rule.py` | `results/session_rule.json` |

```
model/muscle.py      the full model: motor units, fatigue, the bar
model/sets.py        set types and sessions
model/bar_speed.py   Eqs. 2 and 3 and the published bar speeds
model/growth.py      Eq. 7 and mixed models for growth
model/hand.py        the formulas that can be used by hand and the rule of Appendix E
data/calibration.py  published data for the fit, with sources
data/legs.csv        growth of both legs of 85 people, see Data
data/growth.csv      not included, see Data
fonts/               Fira Sans for the figures, SIL Open Font License
```

To try a set type of your own, describe it like those in `PRESETS` in `model/sets.py`:

```python
from model.muscle import Lifter
from model.sets import SetType, run, straight_goal

lifter = Lifter()
mine = SetType("8RM set + triples", load="8RM", first="failure", minis=3, reps=3, pause=20, load_change=-0.10)
result = run(lifter, mine, goal=straight_goal(lifter))    # the goal of Fig. 3
print(result.minutes, result.dose)                        # minutes, and dose in fresh 10RM sets
```

## Data

All data are published. Bar speeds and repetitions are typed from the tables of the papers named in `model/bar_speed.py` and `data/calibration.py`.

The growth data belong to Robinson et al. (Sports Med. 54, 2209, 2024, [osf.io/7knsj](https://osf.io/7knsj)) and Pelland et al. (Sports Med. 56, 481, 2026, [osf.io/6z3xu](https://osf.io/6z3xu)). Both projects are public but state no license, so neither their files nor the table made from them is included here. To make it:

1. Download `V2.PTF.Data.xlsx` from the first project and `Extracted_Data.xlsx` from the second into one folder.
2. Run `python growth_doses.py FOLDER`, about two minutes. This writes `data/growth.csv`: growth in % per week, its sampling variance and the doses of 348 measurements from 149 groups in 61 studies.
3. Run `python growth.py`, `python logarithm.py` and `python figures.py`.

`data/legs.csv` holds 85 pairs of values read from Fig. 2 of Lixandrão et al. (J. Appl. Physiol. 136, 421, 2024, [doi](https://doi.org/10.1152/japplphysiol.00670.2023)): the growth of a leg trained with one set and of the other leg trained with four.

If you use these data, please cite the papers. Our own results from them are in `results/growth.json` and `results/logarithm.json`.

## License

Copyright (C) 2026 Fran Globlek. The code is free software under the [GNU Affero General Public License](https://www.gnu.org/licenses/agpl-3.0.html), version 3 or later. You may use, change and share it, also commercially. What you build on it has to be shared under the same license, also when it runs as a service on the web. If you need other terms, for example for a closed app, write to fran.globlek@gmail.com.
