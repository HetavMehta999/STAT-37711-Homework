# Homework 4

Problem 1 and parts (a)–(b) of Problem 2 are written only. Problem 3 was not done.

```
homework_4/
├── requirements.txt
├── data/          psid_controls.txt, nswre74_treated.txt   (LaLonde: NSW treated + PSID controls)
└── problem2/      att_lalonde.py
```

The data files are the ones the course tutorial notebook loads
(<https://github.com/vveitch/causality-tutorials/blob/main/ATE_Estimation_with_Machine_Learning.ipynb>),
copied from <https://github.com/anishazaveri/austen_plots/tree/master/data/imbens-raw>.

## Setup
```bash
cd homework_4
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run (from `homework_4/`)
| Problem | Command | Time (laptop CPU) |
|---|---|---|
| 2(c)–(d). Plug-in ATT with the notebook's random forest, bootstrap CI | `python problem2/att_lalonde.py` | ~7 min |

`--quick` runs 20 bootstrap replicates instead of 1000; `--B N` sets the number. The script prints the
estimates and writes `results.json`, `run_log.txt` and the bootstrap draws to `problem2/results/`.
