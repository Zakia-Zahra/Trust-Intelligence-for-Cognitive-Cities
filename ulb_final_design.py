"""
ULB secondary benchmark -- FINAL design (learned non-negative fusion, Eq. 2 of the chapter)
==========================================================================================

Purpose
-------
The chapter evaluates the final design (learned, calibrated, non-negative fusion)
on IEEE-CIS only; on ULB it reports only the initial design (confidence-weighted
average, Eq. 1). This script evaluates the FINAL design on ULB with the same
protocol as IEEE-CIS, so that Sect. 5.8, Table 8 and Fig. 9 can report it.

Protocol (mirrors fold_run.py / fuse_eval.py / moe_des.py on IEEE-CIS)
---------------------------------------------------------------------
Chronological split of creditcard.csv sorted by Time:
    train      : first 55 %  -> all models and agents are fitted here
    validation : 55 % - 70 % -> Platt calibration, fusion weights, stacking
                                meta-model and ALL decision thresholds
    test       : last 30 %   -> same test set as in the chapter (85,443 txns)
No quantity is tuned on the test set. (The previous ULB script chose F1
thresholds on the test set; here every threshold comes from validation.)

Models compared (all trained on the same train window):
    - Final design: non-negative logistic fusion of the logits of the five
      ULB sources (XGBoost/explainability, behavioral, device, context, graph),
      standardized on validation -- identical to fit_lr(..., nonneg=True)
      in fuse_eval.py.
    - Initial design: confidence-weighted average (Eq. 1), unchanged.
    - XGBoost (Platt-calibrated on validation), Random Forest, Logistic
      Regression, and stacking (logistic meta-model fitted on validation).

Outputs (folder outputs_ulb_final/)
-----------------------------------
    ulb_final_table.csv          ROC-AUC, PR-AUC, Brier, ECE, F1/P/R at the
                                 validation threshold, bootstrap 95 % CIs
    ulb_final_paired_boot.csv    paired bootstrap: final design minus each baseline
    ulb_final_weights.csv        learned non-negative weights (+ bias)
    ulb_final_ablation.csv       leave-one-source-out PR-AUC of the final design
    ulb_final_mimicry.csv        detection rate vs mimicry strength (3 models)
    ulb_final_explconf.csv       miss rate of frauds by explainability-confidence tercile
    fig8_9_ulb_mimicry.pdf/.png  new Fig. 9 (markers + line styles, serif, 600 dpi)
    RESULTS_FOR_CHAPTER.txt      everything to send back, in one file

Run:  python ulb_final_design.py --data creditcard.csv
Packages: pandas numpy scipy scikit-learn xgboost networkx matplotlib
(shap is NOT needed: SHAP values come from xgboost's pred_contribs=True,
 which is the same TreeSHAP algorithm.)
Runtime: a few minutes on a laptop CPU.
"""
import argparse, json, zlib, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             precision_recall_curve, f1_score, precision_score, recall_score)
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

# ---------------------------------------------------------------------------
# Helpers copied from fuse_eval.py (identical code, so both datasets use the
# same fusion, calibration and ECE)
# ---------------------------------------------------------------------------
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit_lr(X, y, nonneg, C=0.5):
    """Regularized logistic regression on standardized inputs; optional w >= 0."""
    sc = StandardScaler().fit(X); Xs = sc.transform(X); d = Xs.shape[1]

    def f(w):
        z = Xs @ w[:d] + w[d]
        l = np.sum(np.logaddexp(0, z) - y * z) * C + 0.5 * np.sum(w[:d] ** 2)
        g = np.r_[Xs.T @ (sig(z) - y) * C + w[:d], np.sum(sig(z) - y) * C]
        return l, g
    bounds = [(0, None) if nonneg else (None, None)] * d + [(None, None)]
    r = minimize(f, np.zeros(d + 1), jac=True, method="L-BFGS-B", bounds=bounds); w = r.x
    return (lambda Xn: sig(sc.transform(Xn) @ w[:d] + w[d])), w[:d], w[d]


def ece(y, s, b=15):
    q = pd.qcut(s, b, duplicates="drop")
    d = pd.DataFrame({"s": s, "y": y, "q": q}).groupby("q", observed=True).agg(
        s=("s", "mean"), y=("y", "mean"), n=("y", "size"))
    return (d.n * (d.s - d.y).abs()).sum() / d.n.sum()


def f1_threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p * r / (p + r + 1e-12)
    return t[np.nanargmax(f[:-1])]


# ---------------------------------------------------------------------------
# 1. Data and chronological split
# ---------------------------------------------------------------------------
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="creditcard.csv")
ap.add_argument("--out", default="outputs_ulb_final")
ap.add_argument("--n_boot", type=int, default=300)
args = ap.parse_args()
OUT = Path(args.out); OUT.mkdir(exist_ok=True)

df = pd.read_csv(args.data).sort_values("Time", kind="mergesort").reset_index(drop=True)
FEATURES = [c for c in df.columns if c != "Class"]
V_COLS = [c for c in FEATURES if c.startswith("V")]
n = len(df); a, b = int(n * 0.55), int(n * 0.70)
tr_df, va_df, te_df = df.iloc[:a].reset_index(drop=True), df.iloc[a:b].reset_index(drop=True), df.iloc[b:].reset_index(drop=True)
y_tr, y_va, y_te = tr_df.Class.values, va_df.Class.values, te_df.Class.values
print(f"train {len(tr_df):,} ({y_tr.sum()} fraud) | validation {len(va_df):,} ({y_va.sum()} fraud) | "
      f"test {len(te_df):,} ({y_te.sum()} fraud)")

scaler = StandardScaler().fit(tr_df[["Time", "Amount"]])
def scaled(frame):
    X = frame[FEATURES].copy(); X[["Time", "Amount"]] = scaler.transform(frame[["Time", "Amount"]]); return X
X_tr, X_va, X_te = scaled(tr_df), scaled(va_df), scaled(te_df)

# ---------------------------------------------------------------------------
# 2. Single models and stacking (trained on train, calibrated on validation)
# ---------------------------------------------------------------------------
spw = (len(y_tr) - y_tr.sum()) / y_tr.sum()
base = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=10, class_weight="balanced_subsample",
                                            random_state=SEED, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.08, scale_pos_weight=spw,
                             eval_metric="logloss", random_state=SEED, n_jobs=-1),
}
raw = {}
for name, m in base.items():
    m.fit(X_tr, y_tr)
    raw[name] = {"va": m.predict_proba(X_va)[:, 1], "te": m.predict_proba(X_te)[:, 1]}
    print(f"  fitted {name}")
xgb_model = base["XGBoost"]

S = {}  # name -> (validation score, test score), both calibrated probabilities
for name in base:
    f, _, _ = fit_lr(lg(raw[name]["va"]).reshape(-1, 1), y_va, False)
    S[name] = (f(lg(raw[name]["va"]).reshape(-1, 1)), f(lg(raw[name]["te"]).reshape(-1, 1)))
Zs_va = np.c_[tuple(lg(raw[k]["va"]) for k in base)]; Zs_te = np.c_[tuple(lg(raw[k]["te"]) for k in base)]
f_st, _, _ = fit_lr(Zs_va, y_va, False)
S["Stacking (LR+RF+XGB)"] = (f_st(Zs_va), f_st(Zs_te))

# ---------------------------------------------------------------------------
# 3. The five ULB sources (same definitions as ulb_experiment_v2.py),
#    fitted on train only, evaluated on validation and test
# ---------------------------------------------------------------------------
def pseudo(frame, nc=4000, nd=3000, nm=500):
    k = (frame["V13"].round(2).astype(str) + "-" + frame["V17"].round(2).astype(str) + "-" +
         frame["Amount"].round(1).astype(str))
    return (k.apply(lambda s: zlib.crc32(("cust-" + s).encode()) % nc).values,
            k.apply(lambda s: zlib.crc32(("dev-" + s).encode()) % nd).values,
            k.apply(lambda s: zlib.crc32(("merch-" + s).encode()) % nm).values)

cust_tr, dev_tr, mer_tr = pseudo(tr_df)
iso = IsolationForest(contamination=0.02, random_state=SEED, n_jobs=-1).fit(X_tr.values)
cust_hist = pd.Series(cust_tr).value_counts().to_dict(); known_dev = set(dev_tr)
amt_mu, amt_sd = tr_df.Amount.mean(), tr_df.Amount.std() + 1e-9
G = nx.Graph()
smp = np.random.RandomState(SEED).choice(len(tr_df), min(60000, len(tr_df)), replace=False)
for i in smp:
    G.add_edge(f"c{cust_tr[i]}", f"d{dev_tr[i]}"); G.add_edge(f"d{dev_tr[i]}", f"m{mer_tr[i]}")
fan = {nd: sum(1 for x in G.neighbors(nd) if x.startswith("c")) for nd in G.nodes if nd.startswith("d")}
booster = xgb_model.get_booster()


def shap_conf(X):
    """Explainability confidence: share of |SHAP| carried by the top-3 features (TreeSHAP)."""
    c = np.abs(booster.predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1])
    return np.sort(c, 1)[:, ::-1][:, :3].sum(1) / (c.sum(1) + 1e-9)


def agents(frame, X, xgb_proba=None, conf=None):
    """Returns risks (n x 5) and confidences (n x 5) in the order of NAMES."""
    cu, dv, _ = pseudo(frame)
    r_beh = np.clip(0.5 - iso.decision_function(X.values), 0, 1)
    c_beh = np.clip(pd.Series(cu).map(lambda c: cust_hist.get(c, 0)).values / 30.0, 0.1, 1.0)
    r_dev = (~pd.Series(dv).isin(known_dev)).astype(float).values * 0.4
    hour = (frame["Time"] // 3600 % 24).astype(int)
    az = np.abs((frame["Amount"] - amt_mu) / amt_sd)
    r_ctx = np.clip(0.15 * hour.isin([1, 2, 3, 4]).astype(int) + 0.10 * (az > 4).astype(int), 0, 1).values
    fo = pd.Series(dv).map(lambda d: fan.get(f"d{d}"))
    r_gr = np.where(fo.isna(), 0.3, np.minimum(0.5, 0.05 * np.maximum(0, fo.fillna(0) - 3)))
    c_gr = np.where(fo.isna(), 0.2, 0.6 if G.number_of_nodes() > 1000 else 0.3)
    p = xgb_model.predict_proba(X)[:, 1] if xgb_proba is None else xgb_proba
    k = shap_conf(X) if conf is None else conf
    R = np.c_[p, r_beh, r_dev, r_ctx, r_gr]
    Cf = np.c_[k, c_beh, np.full(len(X), 0.6), np.full(len(X), 0.5), c_gr]
    return R, Cf

NAMES = ["xgboost_explainability", "behavioral", "device", "context", "graph"]
R_va, C_va = agents(va_df, X_va); R_te, C_te = agents(te_df, X_te)


def fuse_initial(R, Cf, eps=0.05):
    """Initial design, Eq. (1), unchanged from ulb_experiment_v2.py."""
    w = np.maximum(Cf, eps); w = w / w.sum(1, keepdims=True); agg = (w * R).sum(1)
    dom = np.argmax(Cf, 1); i = np.arange(len(Cf))
    ov = (Cf[i, dom] > 0.85) & (R[i, dom] > 0.8); agg[ov] = np.maximum(agg[ov], 0.75)
    return agg

S["Initial design (weighted average, Eq. 1)"] = (fuse_initial(R_va, C_va), fuse_initial(R_te, C_te))

# Final design: non-negative fusion of the source logits, fitted on validation
f_fin, w_fin, b_fin = fit_lr(lg(R_va), y_va, True)
FINAL = "Final design (learned non-negative fusion, Eq. 2)"
S[FINAL] = (f_fin(lg(R_va)), f_fin(lg(R_te)))
pd.DataFrame({"source": NAMES + ["bias"], "weight": list(np.round(w_fin, 4)) + [round(b_fin, 4)]}).to_csv(
    OUT / "ulb_final_weights.csv", index=False)

# ---------------------------------------------------------------------------
# 4. Metrics on test, thresholds from validation, bootstrap CIs
# ---------------------------------------------------------------------------
thr = {k: f1_threshold(y_va, v) for k, (v, _) in S.items()}
rng = np.random.RandomState(123); idx = [rng.randint(0, len(y_te), len(y_te)) for _ in range(args.n_boot)]
idx = [i for i in idx if y_te[i].sum() > 0]
rows, bootvals = [], {}
for k, (_, s) in S.items():
    pred = (s >= thr[k]).astype(int)
    bf = np.array([f1_score(y_te[i], pred[i], zero_division=0) for i in idx])
    bp = np.array([average_precision_score(y_te[i], s[i]) for i in idx]); bootvals[k] = (bp, bf)
    rows.append(dict(model=k, roc_auc=roc_auc_score(y_te, s), pr_auc=average_precision_score(y_te, s),
                     pr_auc_lo=np.percentile(bp, 2.5), pr_auc_hi=np.percentile(bp, 97.5),
                     f1=f1_score(y_te, pred), f1_lo=np.percentile(bf, 2.5), f1_hi=np.percentile(bf, 97.5),
                     precision=precision_score(y_te, pred, zero_division=0), recall=recall_score(y_te, pred),
                     brier=brier_score_loss(y_te, s), ece=ece(y_te, s), threshold_from_validation=thr[k]))
T = pd.DataFrame(rows); T.to_csv(OUT / "ulb_final_table.csv", index=False)

pb = []
for ref in ["XGBoost", "Stacking (LR+RF+XGB)", "Random Forest", "Initial design (weighted average, Eq. 1)"]:
    dp = bootvals[FINAL][0] - bootvals[ref][0]; df1 = bootvals[FINAL][1] - bootvals[ref][1]
    pb.append(dict(final_minus=ref, d_pr_auc=dp.mean(), d_pr_lo=np.percentile(dp, 2.5), d_pr_hi=np.percentile(dp, 97.5),
                   d_f1=df1.mean(), d_f1_lo=np.percentile(df1, 2.5), d_f1_hi=np.percentile(df1, 97.5)))
PB = pd.DataFrame(pb); PB.to_csv(OUT / "ulb_final_paired_boot.csv", index=False)

# Leave-one-source-out ablation of the final design (refit on validation each time)
abl = [dict(configuration="All five sources", pr_auc=average_precision_score(y_te, S[FINAL][1]))]
for j, nm in enumerate(NAMES):
    keep = [c for c in range(5) if c != j]
    f, _, _ = fit_lr(lg(R_va[:, keep]), y_va, True)
    abl.append(dict(configuration=f"Without {nm}", pr_auc=average_precision_score(y_te, f(lg(R_te[:, keep])))))
f, _, _ = fit_lr(lg(R_va[:, 1:]), y_va, True)
abl.append(dict(configuration="Proxy agents only (no XGBoost)", pr_auc=average_precision_score(y_te, f(lg(R_te[:, 1:])))))
A = pd.DataFrame(abl); A["delta_vs_all"] = A.pr_auc - A.pr_auc.iloc[0]; A.to_csv(OUT / "ulb_final_ablation.csv", index=False)

# ---------------------------------------------------------------------------
# 5. Mimicry attack (Fig. 9): frauds' V-features blended towards the legitimate mean.
#    The attacker changes V1-V28 only; Time, Amount and pseudo-entities are unchanged.
#    XGBoost and the behavioral agent are re-scored on the evaded features.
#    Each model is judged at ITS OWN validation threshold.
# ---------------------------------------------------------------------------
fr = np.where(y_te == 1)[0]; legit_mean = X_tr[y_tr == 0][V_COLS].mean().values
Xf, ff = X_te.iloc[fr].copy(), te_df.iloc[fr].reset_index(drop=True)
f_xgb_cal = fit_lr(lg(raw["XGBoost"]["va"]).reshape(-1, 1), y_va, False)[0]
mim = []
for alpha in [0.0, 0.25, 0.50, 0.75, 0.90]:
    Xe = Xf.copy(); Xe[V_COLS] = (1 - alpha) * Xf[V_COLS].values + alpha * legit_mean
    p = xgb_model.predict_proba(Xe)[:, 1]
    Re, Ce = agents(ff, Xe, xgb_proba=p)
    mim.append(dict(alpha=alpha,
                    xgboost=(f_xgb_cal(lg(p).reshape(-1, 1)) >= thr["XGBoost"]).mean(),
                    initial_design=(fuse_initial(Re, Ce) >= thr["Initial design (weighted average, Eq. 1)"]).mean(),
                    final_design=(f_fin(lg(Re)) >= thr[FINAL]).mean()))
M = pd.DataFrame(mim); M.to_csv(OUT / "ulb_final_mimicry.csv", index=False)

plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(4.6, 3.2))
# curves may overlap (the fusion can follow XGBoost closely): large filled circles
# for XGBoost, small hollow diamonds for the final design keep both visible
for col, lab, mk, ls, c, ms, face in [("xgboost", "XGBoost alone", "o", "-", "#C55A11", 8, None),
                                      ("initial_design", "CWA (confidence-weighted averaging)", "s", "--", "#7F7F7F", 5, None),
                                      ("final_design", "Learned fusion (TrustScore)", "D", ":", "#1F4E79", 5, "white")]:
    kw = dict(markerfacecolor=face) if face else {}
    ax.plot(M.alpha, M[col], marker=mk, linestyle=ls, color=c, label=lab, linewidth=1.6, markersize=ms,
            markeredgewidth=1.3, **kw)
ax.set_xlabel(r"Mimicry attack strength ($\alpha$)"); ax.set_ylabel("Fraud detection rate"); ax.set_ylim(-0.02, 1.0)
ax.legend(frameon=False, fontsize=8); fig.tight_layout()
fig.savefig(OUT / "fig8_9_ulb_mimicry.pdf"); fig.savefig(OUT / "fig8_9_ulb_mimicry.png", dpi=600); plt.close(fig)

# ---------------------------------------------------------------------------
# 6. Explainability confidence on ULB test frauds (terciles), XGBoost at its validation threshold
# ---------------------------------------------------------------------------
conf_f = C_te[fr, 0]; missed = (S["XGBoost"][1][fr] < thr["XGBoost"]).astype(int)
E = pd.DataFrame({"conf": conf_f, "missed": missed})
E["tercile"] = pd.qcut(E.conf.rank(method="first"), 3, labels=["low", "mid", "high"])
E = E.groupby("tercile", observed=True).agg(mean_conf=("conf", "mean"), miss_rate=("missed", "mean"), n=("missed", "size")).reset_index()
E.to_csv(OUT / "ulb_final_explconf.csv", index=False)

# ---------------------------------------------------------------------------
# 7. One file with everything needed for the chapter
# ---------------------------------------------------------------------------
pd.set_option("display.width", 250)
with open(OUT / "RESULTS_FOR_CHAPTER.txt", "w") as fh:
    fh.write(f"Split: train {len(tr_df)} ({y_tr.sum()} fraud), validation {len(va_df)} ({y_va.sum()} fraud), "
             f"test {len(te_df)} ({y_te.sum()} fraud)\n\n")
    fh.write(f"TABLE (test; thresholds from validation; 95% bootstrap CI, {len(idx)} resamples)\n")
    fh.write(T.round(4).to_string(index=False) + "\n\n")
    fh.write("PAIRED BOOTSTRAP (final design minus reference)\n" + PB.round(4).to_string(index=False) + "\n\n")
    fh.write("LEARNED WEIGHTS (standardized logits)\n" + pd.read_csv(OUT / "ulb_final_weights.csv").to_string(index=False) + "\n\n")
    fh.write("ABLATION (final design, PR-AUC)\n" + A.round(4).to_string(index=False) + "\n\n")
    fh.write("MIMICRY (detection rate at each model's validation threshold)\n" + M.round(3).to_string(index=False) + "\n\n")
    fh.write("EXPLAINABILITY CONFIDENCE (test frauds, XGBoost)\n" + E.round(3).to_string(index=False) + "\n")
print(open(OUT / "RESULTS_FOR_CHAPTER.txt").read())
print(f"All outputs in {OUT.resolve()}")
