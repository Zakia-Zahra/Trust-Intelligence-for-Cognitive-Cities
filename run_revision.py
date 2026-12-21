"""
One command for everything the revision needs (Windows, macOS, Linux or Google Colab):

    python run_revision.py

Put this folder's scripts next to a sub-folder `ieee/` containing the two Kaggle files
train_transaction.csv and train_identity.csv. Steps already done are skipped, so the
command can be re-run after an interruption. Expected time: about 1 to 3 hours on a laptop
(the boosted models are trained with one thread, as in the chapter, so that results are identical).

At the end, send back the folder `revision_outputs/` (zip it). Its file REVISION_RESULTS.txt
starts with a CHECK block that must reproduce the chapter's Table 3 values.
"""
import os, subprocess, sys, time, importlib.util

# Works in Spyder (F5), in a terminal or in Colab: always run from this script's folder
try:
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    pass
print("Working folder:", os.getcwd())

# Check the packages before starting (install them in the Anaconda Prompt if one is missing)
missing = [m for m in ["numpy", "pandas", "scipy", "sklearn", "xgboost", "networkx", "matplotlib"]
           if importlib.util.find_spec(m) is None]
if missing:
    raise SystemExit("Missing packages: " + ", ".join(missing) +
                     "\nOpen the Anaconda Prompt and run:  conda install -c conda-forge py-xgboost networkx"
                     "\n(or: pip install xgboost networkx), then restart Spyder.")

PY = sys.executable
STEPS = [
    # (output that shows the step is done, command)
    ("ieee_V40.pkl",               [PY, "prepare_ieee.py"]),
    ("ieee_V40_sel40.pkl",         [PY, "prepare_ieee.py", "--v_only", "--sel_frac", "0.40", "--vout", "ieee_V40_sel40.pkl"]),
    ("fold1_global.pkl",           [PY, "fold_run.py", "1", "global", "--save"]),
    ("fold1_views.pkl",            [PY, "fold_run.py", "1", "views", "--save"]),
]
for k in [2, 3, 4]:
    STEPS += [(f"fold{k}_global.pkl", [PY, "fold_run.py", str(k), "global"]),
              (f"fold{k}_views.pkl",  [PY, "fold_run.py", str(k), "views"])]
for k in [1, 2, 3, 4]:
    STEPS += [(f"fold{k}_u_global.pkl", [PY, "fold_run.py", str(k), "global", "--union_depths", "5,6,7", "--tag", "_u"])]
STEPS += [("fold1_sel40_global.pkl", [PY, "fold_run.py", "1", "global", "--vfile", "ieee_V40_sel40.pkl", "--tag", "_sel40"]),
          ("fold1_sel40_views.pkl",  [PY, "fold_run.py", "1", "views",  "--vfile", "ieee_V40_sel40.pkl", "--tag", "_sel40"]),
          (os.path.join("revision_outputs", "REVISION_RESULTS.txt"), [PY, "revision_experiments.py"]),
          ("fig8_4.pdf", [PY, "make_figs_8_3_8_4.py"])]

def _find_data():
    """Locate the two Kaggle files, unzip them if needed, and explain what is wrong otherwise."""
    import zipfile, shutil
    need = ["train_transaction.csv", "train_identity.csv"]
    os.makedirs("ieee", exist_ok=True)
    for f in need:
        target = os.path.join("ieee", f)
        if os.path.exists(target):
            continue
        found = None
        for root, dirs, files in os.walk("."):
            for name in files:
                low = name.lower()
                if low == f or low == f + ".csv" or low == f + ".txt":          # also catches "train_transaction.csv.csv"
                    found = os.path.join(root, name); break
                if low in (f + ".zip", "ieee-fraud-detection.zip") and found is None:
                    with zipfile.ZipFile(os.path.join(root, name)) as z:
                        inside = [m for m in z.namelist() if m.lower().endswith(f)]
                        if inside:
                            print(f"Unzipping {inside[0]} from {os.path.join(root, name)} ...", flush=True)
                            with z.open(inside[0]) as src, open(target, "wb") as dst:
                                shutil.copyfileobj(src, dst)
                            found = target; break
            if found: break
        if found and found != target:
            print(f"Found {found}; moving it to {target}", flush=True)
            shutil.move(found, target)
        if not os.path.exists(target):
            print("\nCould not find", f)
            print("Working folder :", os.getcwd())
            print("Its contents   :", sorted(os.listdir("."))[:40])
            print("ieee/ contents :", sorted(os.listdir("ieee")))
            raise SystemExit(f"Put {f} (Kaggle IEEE-CIS Fraud Detection) in the folder: {os.path.abspath('ieee')}")
    print("Data found:", [os.path.join("ieee", f) for f in need], flush=True)
_find_data()

t0 = time.time()
for i, (done, cmd) in enumerate(STEPS, 1):
    if os.path.exists(done):
        print(f"[{i}/{len(STEPS)}] already done: {done}"); continue
    print(f"[{i}/{len(STEPS)}] {' '.join(cmd[1:])}   (elapsed {(time.time()-t0)/60:.0f} min)", flush=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    proc = subprocess.Popen([cmd[0], "-u"] + cmd[1:], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", bufsize=1, env=env)
    for line in proc.stdout:
        print("    " + line.rstrip(), flush=True)
    proc.wait()
    class _R: pass
    r = _R(); r.returncode = proc.returncode
    if r.returncode != 0:
        raise SystemExit(f"Step failed: {' '.join(cmd[1:])}. Fix the error above and run `python run_revision.py` again.")
import shutil
for f in ["fig8_3.pdf", "fig8_4.pdf", "fig8_3_data.csv", "fig8_4_data.csv"]:
    if os.path.exists(f): shutil.copy(f, "revision_outputs")
print(f"\nAll done in {(time.time()-t0)/60:.0f} min. Send back the folder revision_outputs/ (zipped).")
