# Code accompanying the chapter "Trust Intelligence for Cognitive Cities" (Springer, Studies in Big Data)
Python 3.11+. Packages: pandas, numpy, scipy, scikit-learn, xgboost, networkx, matplotlib (shap and statsmodels only for the ULB script).
Data: Kaggle IEEE-CIS Fraud Detection, labelled files only: place `train_transaction.csv` and `train_identity.csv` in `ieee/`.

Run order (IEEE-CIS):
1. `python prepare_ieee.py`  -> ieee_stage1.pkl, ieee_stage3_feats.pkl, ieee_V40.pkl (keys, causal history features, 40 V columns chosen on the earliest 45% of time).
2. For k in 1..4: `python fold_run.py k views` and `python fold_run.py k global` (add `--save` for fold 1; these save the boosters used in step 5).
   Seeds: `--seed 2 --tag _s2`, `--seed 3 --tag _s3` (fold 1). Label poisoning: `--flip 0.3 --tag _f30` (fold 1).
3. `python moe_des.py 1 2` and `python moe_des.py 3 4` -> TrustScore, XGBoost, stacking, gated mixture of experts, dynamic selection, agents-only: per-fold metrics and paired bootstrap.
4. `python eval_extra.py` -> seed/poisoning table and the edge-to-cloud cascade.
5. `python deploy_threat.py` -> latency at batch size 1, model sizes, SHAP cost, drift, evasion and explanation-manipulation experiments (fold 1; needs models_fold1_*.pkl).
`fuse_eval.py` defines the shared helpers (calibrated/non-negative fusion, cost policy, ECE); run on its own it also prints exploratory variants that are not used in the chapter.

ULB (secondary): `ulb_experiment_v2.py` (initial design, ensembles, ablation, calibration, bootstrap, evasion). It now uses a stable CRC32 hash for pseudo-entities; the numbers in the chapter were produced with Python's salted hash, so the third decimal of proxy-agent results may differ on re-run.

Known gaps: the figure-drawing code is not included (figures are drawn from the CSV outputs of the scripts above); all timings were taken in a one-core container, not on embedded hardware.
Check: `fold_run.py 1 views` reproduces the validation PR-AUC values of the original run exactly (e.g. behavioural depth 5: 0.6098).

ULB, final design (added for the camera-ready version): `python ulb_final_design.py --data creditcard.csv`
-> outputs_ulb_final/ (Table 8, paired bootstrap, learned weights, ablation, new Fig. 9, explainability confidence).
Protocol identical to IEEE-CIS: train on the first 55% of time, calibrate/fuse/choose ALL thresholds on 55-70%,
test on the last 30% (same 85,443 test transactions). Nothing is tuned on the test set. shap is not required
(TreeSHAP via xgboost pred_contribs). Fusion helper `fit_lr` is copied verbatim from fuse_eval.py.

Figures 8.3 and 8.4 (camera-ready, accessible style): `python make_figs_8_3_8_4.py` in the folder that holds
fold1..4_global.pkl and fold1..4_views.pkl. Recomputes the reliability diagram (pooled test windows, 12
equal-frequency bins) and the missed-fraud rate by quintile of kappa, and redraws both with distinct markers
and line styles (PDF + 600-dpi PNG). It prints a check against the values quoted in the chapter.


## Revision analyses (December 2026, answers to the reviewers of the full chapter)
`python run_revision.py` runs, in order and skipping what is already done: data preparation, the four folds,
the all-fields model tuned over depths 5/6/7 (`--union_depths 5,6,7 --tag _u`), the V-column selection on the
earliest 40% of transactions (`prepare_ieee.py --v_only --sel_frac 0.40`, then fold 1 with `--vfile
ieee_V40_sel40.pkl --tag _sel40`), and `revision_experiments.py`. The defaults of `prepare_ieee.py` and
`fold_run.py` are unchanged. Outputs: `revision_outputs/` (Table 5 of the chapter).

Install: `pip install -r requirements.txt` (or, under Anaconda, `conda install -c conda-forge py-xgboost networkx`),
then `python run_revision.py`, or open `run_revision.py` in Spyder and press F5 (see `LANCER_LES_ANALYSES.md`).

Library versions matter. The revision analyses were run with Python 3.13.9, numpy 2.3.5, pandas 2.3.3,
scipy 1.16.3, scikit-learn 1.7.2 and xgboost 3.1.3 (`requirements.txt`). With these versions the main
comparison gives mean PR-AUC 0.552 (TrustScore), 0.551 (stacking) and 0.540 (XGBoost), slightly different from
Table 3 of the chapter (0.555, 0.554, 0.538), which was computed with earlier versions; the ordering of the
models is the same. See Sect. 5.1 of the chapter and `CHANGELOG.md`.

The data (IEEE-CIS from Kaggle, ULB credit-card data) are not redistributed; download them from their sources.
