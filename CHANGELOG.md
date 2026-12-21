# Changelog

## v1.1 – Revision of Chapter 8 (December 2026)
Code for the reviewers' requests on the chapter "Trust Intelligence for Cognitive Cities".

- `run_revision.py`: one command that re-runs the full IEEE-CIS pipeline and all additional analyses
  (run it with F5 in Spyder or `python run_revision.py`; see `LANCER_LES_ANALYSES.md`).
- `revision_experiments.py`: analyses A–H (XGBoost on all fields, unconstrained six-source stacking,
  two-model fusion, tuning over depths 5–7, disjoint test windows, TOST equivalence, 162-setting
  cost sensitivity, kappa as error detector on all transactions, temporal drift, V-column re-selection).
- `fold_run.py`: new options `--union_depths` and `--vfile`.
- `prepare_ieee.py`: new options `--sel_frac`, `--v_only`, `--vout`.
- `ulb_final_design.py`: ULB evaluation of the final design.
- `revision_outputs/`: result tables (CSV) and `REVISION_RESULTS.txt` produced by the run.

With the versions in `requirements.txt`, results match Table 5 of the chapter. With older library
versions the main tables (Tables 3–4) differ slightly; see Sect. 5.1 of the chapter.

## v1.0 – Chapter as accepted
