"""
Homework 4, Problem 2(c)-(d): plug-in estimate of the ATT on the LaLonde (NSW treated + PSID controls)
data, compared with the double-ML (AIPTW) estimate from the course tutorial notebook
(vveitch/causality-tutorials, ATE_Estimation_with_Machine_Learning.ipynb).

Plug-in estimator (part b):
    Fit Q(a, x) ~ E[Y | A=a, X=x] with the notebook's random forest
    (RandomForestRegressor(n_estimators=500, max_depth=None)), treatment included as a feature.
    tau_ATT_hat = (1/n_1) * sum_{i: A_i = 1} [ Q(1, x_i) - Q(0, x_i) ]
We also report the variant that uses the observed Y_i in place of Q(1, x_i) for treated units,
and cross-fitted (10-fold) versions of both.

Part (d): nonparametric bootstrap (resample rows with replacement, refit the forest, recompute
the plug-in estimate), 95% percentile interval. Compared with the notebook's Wald interval
tau_hat +/- 1.96 * se from the AIPTW influence function.

Usage (from homework_4/):
    python problem2/att_lalonde.py            # B = 1000 bootstrap replicates
    python problem2/att_lalonde.py --quick    # B = 20, for a smoke test

Outputs go to problem2/results/.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import KFold, StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "data")
OUT_DIR = os.path.join(HERE, "results")
RANDOM_SEED = 42
N_SPLITS = 10
COLS = ["treatment", "age", "education", "black", "hispanic", "married", "nodegree",
        "RE74", "RE75", "RE78"]


# ----------------------------------------------------------------------------- data (as in notebook)
def load_lalonde():
    read = lambda f: pd.read_csv(os.path.join(DATA_DIR, f), header=None, sep=r"\s\s",
                                 names=COLS, engine="python")
    df = pd.concat([read("psid_controls.txt"), read("nswre74_treated.txt")]).reset_index(drop=True)
    df = df.drop(columns=["nodegree"])
    df["pos74"] = (df["RE74"] > 0).astype(int)
    df["pos75"] = (df["RE75"] > 0).astype(int)
    df["treatment"] = df["treatment"].astype(int)
    X = df.drop(columns=["RE78", "treatment"])
    return X, df["treatment"], df["RE78"]


# ----------------------------------------------------------------------------- models (as in notebook)
def make_Q_model(seed=RANDOM_SEED, n_jobs=-1):
    return RandomForestRegressor(random_state=seed, n_estimators=500, max_depth=None, n_jobs=n_jobs)


def make_g_model(seed=RANDOM_SEED):
    return RandomForestClassifier(n_estimators=100, max_depth=5, random_state=seed, n_jobs=-1)


def with_a(X, a):
    Xa = X.copy()
    Xa["A"] = a
    return Xa


# ----------------------------------------------------------------------------- plug-in ATT
def plugin_att(X, A, Y, seed=RANDOM_SEED, n_jobs=-1):
    """Fit Q on all the data, average Q(1,x)-Q(0,x) (and Y-Q(0,x)) over treated units."""
    X, A, Y = X.reset_index(drop=True), np.asarray(A), np.asarray(Y)
    q = make_Q_model(seed, n_jobs).fit(with_a(X, A), Y)
    t = A == 1
    Xt = X[t]
    Q1, Q0 = q.predict(with_a(Xt, 1)), q.predict(with_a(Xt, 0))
    return {"plugin": float(np.mean(Q1 - Q0)), "plugin_obsY": float(np.mean(Y[t] - Q0))}


def crossfit_Q(X, A, Y):
    """10-fold cross-fitted Q0, Q1 for every unit (same folds as the notebook)."""
    Q0, Q1 = np.full(len(Y), np.nan), np.full(len(Y), np.nan)
    XA = with_a(X, A)
    for tr, te in KFold(N_SPLITS, shuffle=True, random_state=RANDOM_SEED).split(XA, Y):
        q = make_Q_model().fit(XA.loc[tr], Y.loc[tr])
        Q0[te] = q.predict(with_a(X.loc[te], 0))
        Q1[te] = q.predict(with_a(X.loc[te], 1))
    return Q0, Q1


def crossfit_g(X, A):
    g = np.full(len(A), np.nan)
    for tr, te in StratifiedKFold(N_SPLITS, shuffle=True, random_state=RANDOM_SEED).split(X, A):
        g[te] = make_g_model().fit(X.loc[tr], A.loc[tr]).predict_proba(X.loc[te])[:, 1]
    return g


def att_aiptw(Q0, Q1, g, A, Y):
    """Notebook's double-ML ATT estimator (Chernozhukov et al. eq. 3.9) with influence-function SE."""
    p = A.mean()
    tau = (A * (Y - Q0) - (1 - A) * (g / (1 - g)) * (Y - Q0)).mean() / p
    scores = (A * (Y - Q0) - (1 - A) * (g / (1 - g)) * (Y - Q0) - tau * A) / p
    return float(tau), float(np.std(scores) / np.sqrt(len(Y)))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=1000, help="bootstrap replicates")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    B = 20 if args.quick else args.B
    os.makedirs(OUT_DIR, exist_ok=True)
    np.random.seed(RANDOM_SEED)

    X, A, Y = load_lalonde()
    n, n1 = len(Y), int(A.sum())
    log = [f"n = {n}, treated = {n1}, controls = {n - n1}"]

    # naive difference in means (no adjustment), for reference
    naive = float(Y[A == 1].mean() - Y[A == 0].mean())
    log.append(f"Unadjusted difference in means: {naive:.1f}")

    # (c) plug-in, Q fit on all data
    pi = plugin_att(X, A, Y)
    log.append(f"Plug-in ATT  mean_treated[Q(1,x)-Q(0,x)]   (full-data fit): {pi['plugin']:.1f}")
    log.append(f"Plug-in ATT  mean_treated[Y-Q(0,x)]        (full-data fit): {pi['plugin_obsY']:.1f}")

    # cross-fitted versions + reproduce the notebook's AIPTW
    Q0, Q1 = crossfit_Q(X, A, Y)
    g = crossfit_g(X, A)
    a, y = A.to_numpy(), Y.to_numpy()
    t = a == 1
    cf_plugin = float(np.mean(Q1[t] - Q0[t]))
    cf_obsY = float(np.mean(y[t] - Q0[t]))
    log.append(f"Plug-in ATT  mean_treated[Q1-Q0]  (10-fold cross-fit): {cf_plugin:.1f}")
    log.append(f"Plug-in ATT  mean_treated[Y-Q0]   (10-fold cross-fit): {cf_obsY:.1f}")
    tau_dml, se_dml = att_aiptw(Q0, Q1, g, a, y)
    log.append(f"AIPTW (notebook) ATT: {tau_dml:.1f} +/- {1.96 * se_dml:.1f}  "
               f"CI [{tau_dml - 1.96 * se_dml:.1f}, {tau_dml + 1.96 * se_dml:.1f}]")
    ov = g < 0.90
    tau_ov, se_ov = att_aiptw(Q0[ov], Q1[ov], g[ov], a[ov], y[ov])
    log.append(f"AIPTW, g < 0.9 ({ov.sum()} units, {int(a[ov].sum())} treated): {tau_ov:.1f} +/- {1.96 * se_ov:.1f}")
    log.append(f"Propensity among treated: median {np.median(g[t]):.3f}, "
               f"share > 0.9: {np.mean(g[t] > 0.9):.3f}; among controls share < 0.01: {np.mean(g[~t] < 0.01):.3f}")

    # (d) bootstrap the plug-in estimator (stratified by treatment so n1 is fixed)
    rng = np.random.default_rng(RANDOM_SEED)
    idx_t, idx_c = np.flatnonzero(t), np.flatnonzero(~t)
    boot = {"plugin": [], "plugin_obsY": []}
    t0 = time.time()
    for b in range(B):
        idx = np.concatenate([rng.choice(idx_t, len(idx_t)), rng.choice(idx_c, len(idx_c))])
        r = plugin_att(X.iloc[idx], a[idx], y[idx], seed=b)
        for k in boot:
            boot[k].append(r[k])
        if (b + 1) % 50 == 0:
            print(f"  bootstrap {b + 1}/{B}  ({time.time() - t0:.0f}s)", flush=True)
    res = {"n": n, "n_treated": n1, "naive_diff": naive, "B": B,
           "aiptw": {"tau": tau_dml, "se": se_dml,
                     "ci": [tau_dml - 1.96 * se_dml, tau_dml + 1.96 * se_dml]},
           "aiptw_overlap": {"tau": tau_ov, "se": se_ov, "n": int(ov.sum())},
           "crossfit": {"plugin": cf_plugin, "plugin_obsY": cf_obsY}}
    for k in boot:
        bs = np.array(boot[k])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        res[k] = {"tau": pi[k], "boot_se": float(bs.std(ddof=1)), "boot_mean": float(bs.mean()),
                  "ci_percentile": [float(lo), float(hi)],
                  "ci_normal": [pi[k] - 1.96 * bs.std(ddof=1), pi[k] + 1.96 * bs.std(ddof=1)]}
        log.append(f"Bootstrap ({B}) {k}: se {bs.std(ddof=1):.1f}, mean {bs.mean():.1f}, "
                   f"95% percentile CI [{lo:.1f}, {hi:.1f}], normal CI "
                   f"[{res[k]['ci_normal'][0]:.1f}, {res[k]['ci_normal'][1]:.1f}]")
    np.savetxt(os.path.join(OUT_DIR, "bootstrap_draws.csv"),
               np.column_stack([boot["plugin"], boot["plugin_obsY"]]),
               delimiter=",", header="plugin,plugin_obsY", comments="", fmt="%.4f")

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    with open(os.path.join(OUT_DIR, "run_log.txt"), "w") as f:
        f.write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
