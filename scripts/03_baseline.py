"""Step 3: logistic-regression baseline (the 'skimmer').

Fits features on TRAIN only, tunes C on DEV by macro-F1, logs everything to MLflow,
and saves the model. The TEST set is NOT touched here: it is opened once, in Step 7.
Run:  python scripts/03_baseline.py
"""
import json, pathlib, sys, time
import joblib, mlflow, numpy as np, pandas as pd, yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from heq.features import FEATURE_NAMES, PairFeaturizer  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs/project.yaml").read_text())
MANIFEST = json.loads((ROOT / "data/manifest.json").read_text())
OUT = ROOT / "artifacts/baseline"
OUT.mkdir(parents=True, exist_ok=True)
read = lambda n: pd.read_csv(ROOT / CFG["data"]["raw_dir"] / CFG["data"]["splits"][n], sep="\t", keep_default_na=False)
train, dev = read("train"), read("dev")

# Clean TRAIN only (never edit dev/test: they are the measuring stick).
if CFG["baseline"]["drop_conflicting_train_pairs"]:
    n_lab = train.groupby(["sentence1", "sentence2"])["label"].transform("nunique")
    before = len(train)
    train = train[n_lab == 1].reset_index(drop=True)
    print(f"Dropped {before - len(train)} train rows whose pair was labelled both ways")


def false_equivalence(y, p):
    """Share of truly DIFFERENT pairs the model called the SAME: FP / (FP + TN)."""
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return fp / max(1, fp + tn)


def scores(y, p):
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro"),
            "false_equivalence": false_equivalence(y, p)}


t0 = time.time()
feat = PairFeaturizer().fit(train.sentence1, train.sentence2)   # vocab + IDF from train only
Xtr, Xdv = feat.transform(train.sentence1, train.sentence2), feat.transform(dev.sentence1, dev.sentence2)
ytr, ydv = train.label.values, dev.label.values
print(f"Features built in {time.time() - t0:.1f}s: {Xtr.shape[1]} per pair")

mlflow.set_tracking_uri(CFG["tracking_uri"].replace("sqlite:///", f"sqlite:///{ROOT}/"))
mlflow.set_experiment("headline-equivalence")
best = None
for C in CFG["baseline"]["C_grid"]:
    with mlflow.start_run(run_name=f"baseline_C={C}"):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, random_state=CFG["seed"]))
        clf.fit(Xtr, ytr)
        m = scores(ydv, clf.predict(Xdv))
        mlflow.log_params({"model": "logreg", "C": C, "features": ",".join(FEATURE_NAMES),
                           "data_revision": MANIFEST["hf_revision"], "train_rows": len(train)})
        mlflow.log_metrics({f"dev_{k}": v for k, v in m.items()})
        print(f"C={C:<5} dev accuracy={m['accuracy']:.3f}  macro-F1={m['macro_f1']:.3f}  false_equivalence={m['false_equivalence']:.3f}")
        if best is None or m["macro_f1"] > best[1]["macro_f1"]:
            best = (C, m, clf)

C, m, clf = best
pdv = clf.predict(Xdv)
print(f"\nSelected C={C} (best dev macro-F1)\n")
print(classification_report(ydv, pdv, target_names=["not_equivalent", "equivalent"], digits=3))
cm = confusion_matrix(ydv, pdv, labels=[0, 1])
print("Confusion matrix (rows = truth, cols = prediction) [not_eq, eq]:\n", cm)

coefs = dict(zip(FEATURE_NAMES, clf[-1].coef_[0].round(3).tolist()))
print("\nStandardised coefficients (+ pushes toward 'equivalent'):")
for k, v in sorted(coefs.items(), key=lambda kv: -abs(kv[1])):
    print(f"   {k:<20} {v:+.3f}")

joblib.dump({"featurizer": feat, "model": clf, "C": C}, OUT / "baseline.joblib")
(OUT / "dev_metrics.json").write_text(json.dumps(
    {"C": C, **{k: round(float(v), 4) for k, v in m.items()}, "confusion_matrix": cm.tolist(), "coefficients": coefs}, indent=2))
print(f"\nSaved {OUT.relative_to(ROOT)}/baseline.joblib and dev_metrics.json")
print("Step 3 OK")
