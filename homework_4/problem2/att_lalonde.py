import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import KFold, StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "data")
OUT_DIR = os.path.join(HERE, "results")
SEED = 42
COLS = ["treatment", "age", "education", "black", "hispanic", "married", "nodegree",
        "RE74", "RE75", "RE78"]


def load_lalonde():
    read = lambda f: pd.read_csv(os.path.join(DATA_DIR, f), header=None, sep=r"\s\s",
                                 names=COLS, engine="python")
    df = pd.concat([read("psid_controls.txt"), read("nswre74_treated.txt")]).reset_index(drop=True)
    df = df.drop(columns=["nodegree"])
    df["pos74"] = (df["RE74"] > 0).astype(int)
    df["pos75"] = (df["RE75"] > 0).astype(int)
    df["treatment"] = df["treatment"].astype(int)
    return df.drop(columns=["RE78", "treatment"]), df["treatment"], df["RE78"]


def make_Q_model(seed=SEED):
    return RandomForestRegressor(n_estimators=500, max_depth=None, random_state=seed, n_jobs=-1)


def make_g_model(seed):
    return RandomForestClassifier(n_estimators=100, max_depth=5, random_state=seed, n_jobs=-1)


def with_a(X, a):
    Xa = X.copy()
    Xa["A"] = a
    return Xa


def plugin_att(X, A, Y, seed=SEED):
    X, A, Y = X.reset_index(drop=True), np.asarray(A), np.asarray(Y)
    q = make_Q_model(seed).fit(with_a(X, A), Y)
    t = A == 1
    Q1, Q0 = q.predict(with_a(X[t], 1)), q.predict(with_a(X[t], 0))
    return {"plugin": float(np.mean(Q1 - Q0)), "plugin_obsY": float(np.mean(Y[t] - Q0))}


def crossfit_Q(X, A, Y):
    Q0, Q1 = np.empty(len(Y)), np.empty(len(Y))
    XA = with_a(X, A)
    for tr, te in KFold(10, shuffle=True, random_state=SEED).split(XA):
        q = make_Q_model().fit(XA.loc[tr], Y.loc[tr])
        Q0[te] = q.predict(with_a(X.loc[te], 0))
        Q1[te] = q.predict(with_a(X.loc[te], 1))
    return Q0, Q1


def crossfit_g(X, A, seed):
    g = np.empty(len(A))
    for tr, te in StratifiedKFold(10, shuffle=True, random_state=SEED).split(X, A):
        g[te] = make_g_model(seed).fit(X.loc[tr], A.loc[tr]).predict_proba(X.loc[te])[:, 1]
    return g


def att_aiptw(Q0, g, A, Y):
    p = A.mean()
    tau = (A * (Y - Q0) - (1 - A) * (g / (1 - g)) * (Y - Q0)).mean() / p
    scores = (A * (Y - Q0) - (1 - A) * (g / (1 - g)) * (Y - Q0) - tau * A) / p
    return float(tau), float(np.std(scores) / np.sqrt(len(Y)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    B = 20 if args.quick else args.B
    os.makedirs(OUT_DIR, exist_ok=True)

    X, A, Y = load_lalonde()
    a, y = A.to_numpy(), Y.to_numpy()
    t = a == 1
    res = {"n": len(y), "n_treated": int(t.sum()), "naive_diff": float(y[t].mean() - y[~t].mean())}
    res.update(plugin_att(X, A, Y))

    Q0, _ = crossfit_Q(X, A, Y)
    res["aiptw"] = {}
    for s in range(5):
        g = crossfit_g(X, A, s)
        res["aiptw"][s] = att_aiptw(Q0, g, a, y)
    res["median_g_treated"] = float(np.median(g[t]))

    rng = np.random.default_rng(SEED)
    idx_t, idx_c = np.flatnonzero(t), np.flatnonzero(~t)
    boot = {"plugin": [], "plugin_obsY": []}
    for b in range(B):
        idx = np.concatenate([rng.choice(idx_t, len(idx_t)), rng.choice(idx_c, len(idx_c))])
        r = plugin_att(X.iloc[idx], a[idx], y[idx], seed=b)
        for k in boot:
            boot[k].append(r[k])
    for k, draws in boot.items():
        lo, hi = np.percentile(draws, [2.5, 97.5])
        res[f"{k}_boot"] = {"se": float(np.std(draws, ddof=1)), "ci": [float(lo), float(hi)]}

    pd.DataFrame(boot).to_csv(os.path.join(OUT_DIR, "bootstrap_draws.csv"), index=False)
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
