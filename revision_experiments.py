"""
Additional analyses requested by the reviewers of the full chapter (Dec. 2026).

Run AFTER the standard pipeline (README steps 1-2) and the three extra runs below:
    python prepare_ieee.py --v_only --sel_frac 0.40 --vout ieee_V40_sel40.pkl          # R1.1
    for k in 1 2 3 4: python fold_run.py k global --union_depths 5,6,7 --tag _u          # R1.3 / R3.5
    python fold_run.py 1 global --vfile ieee_V40_sel40.pkl --tag _sel40                 # R1.1
    python fold_run.py 1 views  --vfile ieee_V40_sel40.pkl --tag _sel40                 # R1.1
(fold 1 must also have been run with --save, README step 2, for the drift analysis.)

    python revision_experiments.py            -> revision_outputs/ (CSV files + REVISION_RESULTS.txt)

Each section prints which reviewer comment it answers. Nothing here is tuned on a test window:
fusion weights, calibration, thresholds and policies are fitted on the second validation half ('vb').

Sections
  A  Main table re-computed with the new baselines           (R1.2, R3.1, R3.2)
     - XGBoost on ALL fields (the 'union' booster alone, Platt-calibrated)
     - six-source stacking WITHOUT the non-negativity constraint
     - two-model fusion (raw + all-fields boosters), free and non-negative weights
  B  Union model tuned over depths 5,6,7 instead of 6 only    (R1.3, R3.5)
  C  Disjoint test windows (no row in two folds)              (R1.4)
  D  Paired bootstrap with 95% and 90% intervals; equivalence  (R1.5)
     at a margin of +/-0.01 PR-AUC (two one-sided tests = 90% interval inside the margin)
  E  Cost sensitivity: fraud-loss scale, false-block cost,    (R1.13)
     step-up cost, step-up effectiveness and capacity
  F  kappa as an error detector on ALL test transactions,     (R3.3)
     against standard uncertainty scores
  G  Realistic drift: fold-1 models, no retraining, scored    (R1.12)
     on the later test windows (folds 2-4)
  H  V-column selection on the earliest 40% (inside fold-1 training) instead of 45%   (R1.1)
"""
import os, sys, time, pickle, itertools, platform, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, precision_recall_curve
from sklearn.linear_model import LogisticRegression

exec(open("fuse_eval.py").read().split("V4=['behavioral'")[0])   # fit_lr, ece, per_txn, tune, lg, sig
import fold_run
from moe_des import meta, fit_moe, des_select

OUT = "revision_outputs"; os.makedirs(OUT, exist_ok=True)
NAMES = ["raw", "union", "behavioral", "device", "context", "reputation_graph"]
N_BOOT = int(os.environ.get("N_BOOT", 200))
LOG = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)
def exists(f): return os.path.exists(f)

def load_fold(k, tag=""):
    G = pickle.load(open(f"fold{k}{tag}_global.pkl", "rb")); W = pickle.load(open(f"fold{k}{tag}_views.pkl", "rb"))
    return {**G, **W}

def Zmat(P, names, part): return np.c_[tuple(lg(P[n][part]) for n in names)]

def build_models(P, k, P_u=None, with_moe=True):
    """Every score is (validation-b score, test score). Weights fitted on 'vb' only."""
    y = P["y"]; S = {}
    def add(name, names, nonneg, src=P):
        f, w = fit_lr(Zmat(src, names, "vb"), y["vb"], nonneg)
        S[name] = (f(Zmat(src, names, "vb")), f(Zmat(src, names, "te")), w)
    add("XGBoost (raw fields)", ["raw"], False)
    add("XGBoost (all fields)", ["union"], False)                        # R1.2
    add("Stacking (2 boosted models)", ["raw", "union"], False)          # chapter's stacking = two-model comparison (R3.2)
    add("Two-model fusion, non-negative", ["raw", "union"], True)        # R3.2
    add("Six-source stacking, unconstrained", NAMES, False)              # R3.1
    add("TrustScore (six sources, non-negative)", NAMES, True)
    add("Agents only (edge subset)", NAMES[2:], True)
    if P_u is not None:                                                  # R1.3 / R3.5
        add("XGBoost (all fields), union tuned 5/6/7", ["union"], False, P_u)
        add("Stacking, union tuned 5/6/7", ["raw", "union"], False, P_u)
        add("TrustScore, union tuned 5/6/7", NAMES, True, {**P, "union": P_u["union"]})
    if with_moe:
        Zs = fold_run.setup(k); U = Zs["Uun"]; va_, vb_, te = Zs["va_"], Zs["vb_"], Zs["te"]
        Zl = {p: Zmat(P, NAMES, p) for p in ["va", "vb", "te"]}
        Mr = {"va": meta(U, va_), "vb": meta(U, vb_), "te": meta(U, te)}; mu, sd = Mr["vb"].mean(0), Mr["vb"].std(0) + 1e-9
        Mm = {p: (Mr[p] - mu) / sd for p in Mr}
        moe = fit_moe(Zl["vb"], Mm["vb"], y["vb"]); pv, _ = moe(Zl["vb"], Mm["vb"]); pt, _ = moe(Zl["te"], Mm["te"])
        S["Gated mixture of experts"] = (pv, pt, None)
        zv, _ = des_select(Zl["va"], y["va"], Mm["va"], Zl["vb"], Mm["vb"]); zt, _ = des_select(Zl["va"], y["va"], Mm["va"], Zl["te"], Mm["te"])
        f, _ = fit_lr(zv.reshape(-1, 1), y["vb"], False); S["Dynamic selection (kNN)"] = (f(zv.reshape(-1, 1)), f(zt.reshape(-1, 1)), None)
    return S

def disjoint_mask(k, n_te):
    """Rows of fold k's test window that are NOT also in fold k+1's test window (R1.4)."""
    n = TOTAL_N; b, c = int(n * fold_run.FOLDS[k][1]), int(n * fold_run.FOLDS[k][2])
    te = np.arange(b, c); assert len(te) == n_te
    if k == 4: return np.ones(n_te, bool)
    nb = int(n * fold_run.FOLDS[k + 1][1]); return te < nb

def f1_thr(y, s):
    p, r, t = precision_recall_curve(y, s); return t[np.nanargmax((2 * p * r / (p + r + 1e-12))[:-1])]

# --------------------------------------------------------------------------------------------
t0 = time.time()
TOTAL_N = len(pickle.load(open("ieee_stage1.pkl", "rb"))["df"])
say(f"Python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__} | "
    f"xgboost {__import__('xgboost').__version__} | scikit-learn {__import__('sklearn').__version__} | scipy {__import__('scipy').__version__}")
say(f"IEEE-CIS rows: {TOTAL_N}; bootstrap resamples per comparison: {N_BOOT}")

rows, boot, cost_rows, kap_rows, dis_rows = [], [], [], [], []
CHECK = {}
for k in [1, 2, 3, 4]:
    P = load_fold(k); y = P["y"]; yt = y["te"]; at, av = P["amt_te"], P["amt_vb"]
    P_u = None
    if exists(f"fold{k}_u_global.pkl"):          # only the global stage is re-run with --tag _u
        G_u = pickle.load(open(f"fold{k}_u_global.pkl", "rb"))
        P_u = {**P, "union": G_u["union"]}; say(f"fold {k}: union tuned over depths 5/6/7, chosen depth = {G_u['union']['depth']}")
    S = build_models(P, k, P_u)
    dm = disjoint_mask(k, len(yt))
    # ---- A, B, C: metrics on the full and on the disjoint test window
    for name, (sv, st, w) in S.items():
        tb, ts = tune(sv, y["vb"], av, 10, 1); c = per_txn(st, yt, at, tb, ts, 10, 1)
        rows.append(dict(fold=k, model=name, roc_auc=roc_auc_score(yt, st), pr_auc=average_precision_score(yt, st),
                         brier=brier_score_loss(yt, st), ece=ece(yt, st), cost_per_1000=c.mean() * 1000,
                         weights=None if w is None else np.round(w, 3).tolist()))
        dis_rows.append(dict(fold=k, model=name, n_rows=int(dm.sum()), n_frauds=int(yt[dm].sum()),
                             pr_auc_disjoint=average_precision_score(yt[dm], st[dm])))
    CHECK[k] = {m: average_precision_score(yt, S[m][1]) for m in ["XGBoost (raw fields)", "Stacking (2 boosted models)", "TrustScore (six sources, non-negative)"]}
    # ---- D: paired bootstrap, 95% and 90% intervals, equivalence margin 0.01
    rng = np.random.RandomState(500 + k); n = len(yt); idx = [rng.randint(0, n, n) for _ in range(N_BOOT)]
    TS = S["TrustScore (six sources, non-negative)"][1]
    ap_ts = np.array([average_precision_score(yt[i], TS[i]) for i in idx])
    for ref in [m for m in S if m != "TrustScore (six sources, non-negative)"]:
        d = ap_ts - np.array([average_precision_score(yt[i], S[ref][1][i]) for i in idx])
        lo95, hi95, lo90, hi90 = np.percentile(d, [2.5, 97.5, 5, 95])
        boot.append(dict(fold=k, trustscore_minus=ref, d_mean=d.mean(), lo95=lo95, hi95=hi95, lo90=lo90, hi90=hi90,
                         significant_95=(lo95 > 0) or (hi95 < 0), equivalent_at_0_01=(lo90 > -0.01) and (hi90 < 0.01)))
    # ---- E: cost sensitivity (thresholds re-tuned on validation for every setting)
    def tune_cap(score, yv, amt, cfp, csu, q, m, cap):
        qs = [x for x in [.90, .93, .95, .96, .97, .98, .985, .99, .993, .996, .998] if x >= 1 - cap - 1e-12]
        qv = np.quantile(score, qs); best = None
        for ts_, tb_ in itertools.product(qv, qv):
            if tb_ < ts_: continue
            v = per_txn(score, yv, amt * m, tb_, ts_, cfp, csu, q).sum()
            if best is None or v < best[0]: best = (v, tb_, ts_)
        return best[1], best[2]
    CM = ["XGBoost (raw fields)", "XGBoost (all fields)", "Stacking (2 boosted models)", "Gated mixture of experts", "TrustScore (six sources, non-negative)"]
    for m, cfp, csu, q, cap in itertools.product([0.5, 1, 2], [5, 10, 25], [0.5, 1, 3], [0.7, 0.9], [0.02, 0.05, 0.10]):
        for name in CM:
            sv, st, _ = S[name]; tb, ts = tune_cap(sv, y["vb"], av, cfp, csu, q, m, cap)
            cost_rows.append(dict(fold=k, loss_scale=m, c_fp=cfp, c_su=csu, q=q, capacity=cap, model=name,
                                  cost_per_1000=per_txn(st, yt, at * m, tb, ts, cfp, csu, q).mean() * 1000))
    # ---- F: kappa as an error detector on all test transactions (R3.3)
    pcal_v, pcal_t = S["XGBoost (raw fields)"][0], S["XGBoost (raw fields)"][1]
    th = f1_thr(y["vb"], pcal_v); err = ((pcal_t >= th).astype(int) != yt).astype(int)
    kap = P["raw"]["conf_te"]; margin = np.abs(lg(pcal_t) - lg(np.full_like(pcal_t, th)))
    ent = -(pcal_t * np.log(pcal_t + 1e-12) + (1 - pcal_t) * np.log(1 - pcal_t + 1e-12))
    err_v = ((pcal_v >= th).astype(int) != y["vb"]).astype(int); kap_v = P["raw"]["conf_vb"]
    marg_v = np.abs(lg(pcal_v) - lg(np.full_like(pcal_v, th)))
    lr1 = LogisticRegression(max_iter=1000).fit(np.c_[marg_v], err_v); lr2 = LogisticRegression(max_iter=1000).fit(np.c_[marg_v, kap_v], err_v)
    for subset, msk in [("all test transactions", np.ones(len(yt), bool)), ("test frauds only", yt == 1), ("test legitimate only", yt == 0)]:
        e = err[msk]
        if e.min() == e.max(): continue
        kap_rows.append(dict(fold=k, subset=subset, error_rate=e.mean(),
                             auroc_low_kappa=roc_auc_score(e, -kap[msk]),
                             auroc_small_margin=roc_auc_score(e, -margin[msk]),
                             auroc_entropy=roc_auc_score(e, ent[msk]),
                             auroc_margin_only_LR=roc_auc_score(e, lr1.predict_proba(np.c_[margin[msk]])[:, 1]),
                             auroc_margin_plus_kappa_LR=roc_auc_score(e, lr2.predict_proba(np.c_[margin[msk], kap[msk]])[:, 1])))
    say(f"fold {k} done ({time.time()-t0:.0f}s)")

R = pd.DataFrame(rows); B = pd.DataFrame(boot); C = pd.DataFrame(cost_rows); K = pd.DataFrame(kap_rows); D = pd.DataFrame(dis_rows)
for df_, f in [(R, "A_main_with_new_baselines.csv"), (B, "D_paired_bootstrap_equivalence.csv"), (C, "E_cost_sensitivity_raw.csv"),
               (K, "F_kappa_error_detection.csv"), (D, "C_disjoint_test_windows.csv")]:
    df_.to_csv(f"{OUT}/{f}", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)

say("\n=== CHECK: these must equal the chapter (Table 3: XGBoost 0.538, stacking 0.554, TrustScore 0.555 on average) ===")
say(pd.DataFrame(CHECK).round(4).assign(mean=lambda d: d.mean(1)).to_string())

say("\n=== A/B (R1.2, R1.3, R3.1, R3.2, R3.5): PR-AUC by fold, full test windows ===")
say(R.pivot(index="model", columns="fold", values="pr_auc").round(4).assign(mean=lambda d: d.mean(1)).sort_values("mean").to_string())
say("\n--- ROC-AUC, Brier, ECE, cost (means over folds) ---")
say(R.groupby("model")[["roc_auc", "brier", "ece", "cost_per_1000"]].mean().round(4).to_string())
say("\n--- learned weights per fold (standardized logits; order of NAMES or of the models fused) ---")
say(R[R.weights.notna()][["fold", "model", "weights"]].to_string(index=False))

say("\n=== C (R1.4): PR-AUC on disjoint test windows (overlapping rows assigned to the earlier fold's successor) ===")
say(D.pivot(index="model", columns="fold", values="pr_auc_disjoint").round(4).assign(mean=lambda d: d.mean(1)).sort_values("mean").to_string())
say(D.groupby("fold")[["n_rows", "n_frauds"]].first().to_string())
TSd = D[D.model == "TrustScore (six sources, non-negative)"].set_index("fold").pr_auc_disjoint
for ref in ["XGBoost (raw fields)", "XGBoost (all fields)", "Stacking (2 boosted models)", "Gated mixture of experts"]:
    dd = TSd - D[D.model == ref].set_index("fold").pr_auc_disjoint
    say(f"  TrustScore - {ref}: per fold {dd.round(4).tolist()} ; folds with TrustScore ahead: {(dd > 0).sum()}/4")

say("\n=== D (R1.5): paired bootstrap of PR-AUC differences, TrustScore minus reference ===")
say(B.round(4).to_string(index=False))

say("\n=== E (R1.13): cost sensitivity (cost per 1000 transactions, mean over folds) ===")
Cm = C.groupby(["loss_scale", "c_fp", "c_su", "q", "capacity", "model"]).cost_per_1000.mean().unstack("model")
Cm.to_csv(f"{OUT}/E_cost_sensitivity_by_setting.csv")
best = Cm.idxmin(axis=1).value_counts(); say("Lowest-cost model, number of settings out of %d:" % len(Cm)); say(best.to_string())
for ref in ["XGBoost (raw fields)", "XGBoost (all fields)", "Stacking (2 boosted models)", "Gated mixture of experts"]:
    rel = (Cm[ref] - Cm["TrustScore (six sources, non-negative)"]) / Cm[ref] * 100
    say(f"  TrustScore vs {ref}: cheaper in {(rel > 0).mean()*100:.0f}% of settings; saving median {rel.median():.1f}%, range {rel.min():.1f}% to {rel.max():.1f}%")
say("  By capacity (TrustScore saving vs raw-field XGBoost, median %):")
say(((Cm["XGBoost (raw fields)"] - Cm["TrustScore (six sources, non-negative)"]) / Cm["XGBoost (raw fields)"] * 100).groupby(level="capacity").median().round(1).to_string())

say("\n=== F (R3.3): which score detects the model's errors? AUROC of predicting an error at the F1-optimal threshold ===")
say(K.groupby("subset")[[c for c in K.columns if c.startswith(("error", "auroc"))]].mean().round(3).to_string())
say(K.round(3).to_string(index=False))

# ---- G: realistic drift (R1.12)
if exists("models_fold1_global.pkl") and exists("models_fold1_views.pkl"):
    import xgboost as xgb
    say("\n=== G (R1.12): fold-1 models applied without retraining to later test windows ===")
    Z1 = fold_run.setup(1); U = Z1["Uun"]; yall = Z1["y"]
    M = {**pickle.load(open("models_fold1_global.pkl", "rb")), **pickle.load(open("models_fold1_views.pkl", "rb"))}
    P1 = load_fold(1); yv = P1["y"]["vb"]
    def pred(name, idx):
        b, cols, bi = M[name]; return b.predict(xgb.DMatrix(U.iloc[idx][cols].values.astype("float32")), iteration_range=(0, bi + 1))
    fits = {"XGBoost (raw fields)": (["raw"], False), "XGBoost (all fields)": (["union"], False),
            "Stacking (2 boosted models)": (["raw", "union"], False), "TrustScore (six sources, non-negative)": (NAMES, True),
            "Agents only (edge subset)": (NAMES[2:], True)}
    F1 = {m: fit_lr(Zmat(P1, nm, "vb"), yv, nn)[0] for m, (nm, nn) in fits.items()}
    drift = []
    for kk in [1, 2, 3, 4]:
        b_, c_ = int(TOTAL_N * fold_run.FOLDS[kk][1]), int(TOTAL_N * fold_run.FOLDS[kk][2]); idx = np.arange(b_, c_)
        pr = {n: pred(n, idx) for n in NAMES}; yy = yall[idx]
        for m, (nm, nn) in fits.items():
            s = F1[m](np.c_[tuple(lg(pr[n]) for n in nm)])
            drift.append(dict(window=f"fold {kk} test", model=m, pr_auc_fold1_models=average_precision_score(yy, s), ece=ece(yy, s)))
    G_ = pd.DataFrame(drift); G_.to_csv(f"{OUT}/G_temporal_drift.csv", index=False)
    own = R[R.model.isin(fits)].pivot(index="model", columns="fold", values="pr_auc")
    say("PR-AUC of fold-1 models (no retraining) on each later window:")
    say(G_.pivot(index="model", columns="window", values="pr_auc_fold1_models").round(4).to_string())
    say("ECE of fold-1 models on each later window:")
    say(G_.pivot(index="model", columns="window", values="ece").round(4).to_string())
    say("For comparison, PR-AUC when retrained on each fold (section A):"); say(own.round(4).to_string())
else:
    say("\n=== G skipped: run `python fold_run.py 1 global --save` and `python fold_run.py 1 views --save` first ===")

# ---- H: V-column selection inside fold-1 training (R1.1)
if exists("fold1_sel40_global.pkl") and exists("fold1_sel40_views.pkl"):
    say("\n=== H (R1.1): fold 1 with V columns selected on the earliest 40% (inside fold-1 training only) ===")
    P40 = load_fold(1, "_sel40"); S40 = build_models(P40, 1, None, with_moe=False); S1 = build_models(load_fold(1), 1, None, with_moe=False)
    yt1 = P40["y"]["te"]; h = []
    for m in ["XGBoost (raw fields)", "XGBoost (all fields)", "Stacking (2 boosted models)", "TrustScore (six sources, non-negative)"]:
        h.append(dict(model=m, pr_auc_selection_45=average_precision_score(yt1, S1[m][1]), pr_auc_selection_40=average_precision_score(yt1, S40[m][1])))
    H = pd.DataFrame(h); H["difference"] = H.pr_auc_selection_40 - H.pr_auc_selection_45; H.to_csv(f"{OUT}/H_vselection_40pct.csv", index=False)
    say(H.round(4).to_string(index=False))
    V45 = pd.read_pickle("ieee_V40.pkl").columns; V40 = pd.read_pickle("ieee_V40_sel40.pkl").columns
    say(f"V columns in common between the two selections: {len(set(V45) & set(V40))} of 40")
else:
    say("\n=== H skipped: run the two `--tag _sel40` commands first ===")

open(f"{OUT}/REVISION_RESULTS.txt", "w", encoding="utf-8").write("\n".join(LOG))
say(f"\nAll outputs in {os.path.abspath(OUT)}  ({time.time()-t0:.0f}s)")
