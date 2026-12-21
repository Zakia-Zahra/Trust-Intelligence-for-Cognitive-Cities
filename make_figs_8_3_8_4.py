"""
Redraw Fig. 8.3 (reliability diagram) and Fig. 8.4 (explainability confidence)
with series distinguished by MARKERS and LINE STYLES, not by colour alone
(Springer requirement). The numbers are recomputed from the per-fold outputs
already produced by the IEEE-CIS pipeline; nothing is re-trained.

Needs, in the working folder: fold1_global.pkl ... fold4_global.pkl and
fold1_views.pkl ... fold4_views.pkl (written by `fold_run.py k global` and
`fold_run.py k views`, step 2 of the README).

Run:  python make_figs_8_3_8_4.py
Out:  fig8_3.pdf / fig8_3.png (600 dpi), fig8_4.pdf / fig8_4.png (600 dpi),
      fig8_3_data.csv, fig8_4_data.csv, and a printed check against the
      values quoted in the chapter.

Definitions (identical to fuse_eval.py / moe_des.py):
  - raw model        : P['raw'] (boosted model on raw fields), uncalibrated
  - Platt            : logistic regression on logit(raw), fitted on window 'vb'
  - TrustScore       : non-negative logistic fusion of the six sources, fitted on 'vb'
  - kappa            : G['raw']['conf_te'] (top-3 |SHAP| share)
  - missed fraud     : raw score below its F1-optimal threshold on 'vb'
"""
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.metrics import precision_recall_curve
from sklearn.preprocessing import StandardScaler

lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit_lr(X, y, nonneg, C=0.5):  # copied from fuse_eval.py
    sc = StandardScaler().fit(X); Xs = sc.transform(X); d = Xs.shape[1]

    def f(w):
        z = Xs @ w[:d] + w[d]; l = np.sum(np.logaddexp(0, z) - y * z) * C + 0.5 * np.sum(w[:d] ** 2)
        g = np.r_[Xs.T @ (sig(z) - y) * C + w[:d], np.sum(sig(z) - y) * C]; return l, g
    bounds = [(0, None) if nonneg else (None, None)] * d + [(None, None)]
    w = minimize(f, np.zeros(d + 1), jac=True, method="L-BFGS-B", bounds=bounds).x
    return lambda Xn: sig(sc.transform(Xn) @ w[:d] + w[d])


NAMES = ["raw", "union", "behavioral", "device", "context", "reputation_graph"]
plt.rcParams.update({"font.family": "serif", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY, GREEN, PURPLE = "#1F4E79", "#C55A11", "#7F7F7F", "#548235", "#7030A0"

pooled = {"Raw boosted model": [], "Platt-calibrated model": [], "TrustScore": [], "y": []}
conf_rows = []
for k in [1, 2, 3, 4]:
    G = pickle.load(open(f"fold{k}_global.pkl", "rb")); W = pickle.load(open(f"fold{k}_views.pkl", "rb"))
    P = {**G, **W}; y = G["y"]
    Z = {p: np.c_[tuple(lg(P[n][p]) for n in NAMES)] for p in ["vb", "te"]}
    platt = fit_lr(Z["vb"][:, :1], y["vb"], False)
    ts = fit_lr(Z["vb"], y["vb"], True)
    pooled["Raw boosted model"].append(P["raw"]["te"])
    pooled["Platt-calibrated model"].append(platt(Z["te"][:, :1]))
    pooled["TrustScore"].append(ts(Z["te"]))
    pooled["y"].append(y["te"])
    # Fig. 8.4: missed frauds by quintile of kappa
    p_, r_, t_ = precision_recall_curve(y["vb"], P["raw"]["vb"])
    th = t_[np.nanargmax((2 * p_ * r_ / (p_ + r_ + 1e-12))[:-1])]
    yf = y["te"] == 1
    kap = G["raw"]["conf_te"][yf]; missed = (P["raw"]["te"][yf] < th).astype(int)
    q = pd.qcut(pd.Series(kap).rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
    for qi, m in pd.Series(missed).groupby(q.values, observed=True).mean().items():
        conf_rows.append(dict(fold=k, quintile=int(qi), missed_pct=100 * m, n_frauds=int(yf.sum())))

# ---------------- Fig. 8.3: reliability diagram (pooled test windows, 12 equal-frequency bins)
yy = np.concatenate(pooled["y"]); rel = []
for name in ["Raw boosted model", "Platt-calibrated model", "TrustScore"]:
    s = np.concatenate(pooled[name])
    d = pd.DataFrame({"s": s, "y": yy, "b": pd.qcut(s, 12, duplicates="drop")})
    g = d.groupby("b", observed=True).agg(mean_predicted=("s", "mean"), observed=("y", "mean")).reset_index(drop=True)
    g["model"] = name; rel.append(g)
R = pd.concat(rel); R.to_csv("fig8_3_data.csv", index=False)

fig, ax = plt.subplots(figsize=(4.6, 3.6))
hi = max(R.mean_predicted.max(), R.observed.max()) * 1.05
ax.plot([0, hi], [0, hi], color="black", linestyle="--", linewidth=0.8, label="Perfect calibration")
# Platt and TrustScore overlap: large filled squares under small hollow diamonds keep both visible
for name, mk, ls, c, ms, face in [("Raw boosted model", "o", "-", ORANGE, 5, None),
                                  ("Platt-calibrated model", "s", "--", GREY, 7, None),
                                  ("TrustScore", "D", ":", BLUE, 5, "white")]:
    sub = R[R.model == name]; kw = dict(markerfacecolor=face) if face else {}
    ax.plot(sub.mean_predicted, sub.observed, marker=mk, linestyle=ls, color=c, label=name,
            markersize=ms, linewidth=1.5, markeredgewidth=1.2, **kw)
ax.set_xlabel("Mean predicted fraud probability"); ax.set_ylabel("Observed fraud rate")
ax.set_xlim(0, hi); ax.set_ylim(0, hi); ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig("fig8_3.pdf"); fig.savefig("fig8_3.png", dpi=600); plt.close(fig)

# ---------------- Fig. 8.4: share of frauds missed by kappa quintile, one line per fold
Cq = pd.DataFrame(conf_rows); Cq.to_csv("fig8_4_data.csv", index=False)
fig, ax = plt.subplots(figsize=(4.6, 3.2))
for i, (k, mk, ls, c) in enumerate([(1, "o", "-", BLUE), (2, "s", "--", ORANGE), (3, "^", "-.", GREEN), (4, "D", ":", PURPLE)]):
    sub = Cq[Cq.fold == k].sort_values("quintile")
    ax.plot(sub.quintile, sub.missed_pct, marker=mk, linestyle=ls, color=c, label=f"Fold {k}",
            markersize=6, linewidth=1.5, markerfacecolor="white" if i % 2 else c, markeredgewidth=1.2)
ax.set_xticks([1, 2, 3, 4, 5]); ax.set_xticklabels(["1\n(lowest)", "2", "3", "4", "5\n(highest)"])
ax.set_xlabel(r"Quintile of explainability confidence $\kappa$"); ax.set_ylabel("Frauds missed (%)")
ax.set_ylim(0, 100); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig("fig8_4.pdf"); fig.savefig("fig8_4.png", dpi=600); plt.close(fig)

# ---------------- Check against the chapter
top = R[R.model == "Raw boosted model"].iloc[-1]
print(f"Fig. 8.3 check - raw model, top bin: predicted {top.mean_predicted:.2f}, observed {top.observed:.2f} "
      f"(chapter: about 0.36 and 0.28)")
m = Cq.groupby("quintile").missed_pct.mean().round(0)
print("Fig. 8.4 check - mean % missed by quintile:", m.to_dict(), "(chapter: 85, 65, 49, 40, 35)")
print("Written: fig8_3.pdf/png, fig8_4.pdf/png, fig8_3_data.csv, fig8_4_data.csv")
