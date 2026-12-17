"""Steps 6-7: freeze the decision policy on DEV, then open the TEST set exactly once.

1. Thresholds for the uncertain band come from DEV scores only.
2. Both models are scored on TEST once. A lock file records what was evaluated;
   a second run refuses unless --reopen is given (and then it says so in the report).
3. Adoption gate: DistilBERT must beat the baseline's test macro-F1 by >= 3 points
   WITHOUT a worse false-equivalence rate.
Also: paired bootstrap CI, latency, model size, and behaviour tests by category.
Run:  python scripts/07_evaluate.py
"""
import argparse, hashlib, json, pathlib, sys, time
import joblib, mlflow, numpy as np, pandas as pd, yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from heq.inference import Predictor          # noqa: E402
from heq.policy import LOW, MEANING, UNCERTAIN, choose_thresholds, decide  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--reopen", action="store_true", help="re-run on test (recorded in the report)")
ap.add_argument("--reason", default="", help="why the test set is being reopened (required with --reopen)")
args = ap.parse_args()

CFG = yaml.safe_load((ROOT / "configs/project.yaml").read_text())
OUT = ROOT / "artifacts/eval"
OUT.mkdir(parents=True, exist_ok=True)
BEST = ROOT / "artifacts/distilbert/best"
assert BEST.exists(), "Run Step 5 (scripts/05_finetune.py) first"
read = lambda n: pd.read_csv(ROOT / CFG["data"]["raw_dir"] / CFG["data"]["splits"][n], sep="\t", keep_default_na=False)
dev, test = read("dev"), read("test")


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


# ---------- Step 6: policy from DEV only ----------
dev_scores = np.load(BEST / "dev_scores.npy")
t_low, t_high = choose_thresholds(dev_scores, dev.label.values, target=0.95)
print(f"STEP 6  thresholds frozen from dev: meaning_change_risk <= {t_low}  |  uncertain  |  low_change_risk >= {t_high}")
policy = {"t_low": t_low, "t_high": t_high, "target_purity": 0.95}
(OUT / "policy.json").write_text(json.dumps(policy, indent=2))

# ---------- the test-once lock ----------
lock = OUT / "TEST_OPENED.json"
fingerprint = {"model_sha256": sha(BEST / "model.safetensors"), "policy": policy,
               "baseline_sha256": sha(ROOT / "artifacts/baseline/baseline.joblib")}
reopened = False
if lock.exists():
    prev = json.loads(lock.read_text())
    if not args.reopen:
        print("\nThe test set was already opened for this frozen bundle on", prev["opened_utc"])
        print("Results are in artifacts/eval/test_report.json. Use --reopen only with a documented reason.")
        sys.exit(0)
    assert args.reason, "--reopen needs --reason '...' so the audit trail says why"
    reopened = True
lock.write_text(json.dumps({**fingerprint, "reopen_reason": args.reason, "opened_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=2))
print("\nSTEP 7  opening the test set" + (" AGAIN (--reopen, recorded)" if reopened else " for the first time"))


def metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], average=None, zero_division=0)
    return {"accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
            "false_equivalence": fp / max(1, fp + tn),
            "precision_not_eq": p[0], "recall_not_eq": r[0], "precision_eq": p[1], "recall_eq": r[1],
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]}


y = test.label.values

# baseline
bl = joblib.load(ROOT / "artifacts/baseline/baseline.joblib")
Xte = bl["featurizer"].transform(test.sentence1, test.sentence2)
bl_pred = bl["model"].predict(Xte)
m_bl = metrics(y, bl_pred)

# DistilBERT
pr = Predictor(BEST, CFG["transformer"]["max_length"], t_low, t_high, model_version="candidate")
t0 = time.time()
s = pr.scores(test.sentence1.tolist(), test.sentence2.tolist(), batch_size=128)
batch_secs = time.time() - t0
db_pred = (s >= 0.5).astype(int)
m_db = metrics(y, db_pred)

# decision policy on test
dec = np.array([decide(v, t_low, t_high) for v in s])
auto = dec != UNCERTAIN
policy_test = {
    "coverage": float(auto.mean()),
    "share_low_change_risk": float((dec == LOW).mean()),
    "share_uncertain": float((dec == UNCERTAIN).mean()),
    "share_meaning_change_risk": float((dec == MEANING).mean()),
    "precision_low_change_risk": float(y[dec == LOW].mean()) if (dec == LOW).any() else None,
    "precision_meaning_change_risk": float(1 - y[dec == MEANING].mean()) if (dec == MEANING).any() else None,
    "false_equivalence_after_policy": float(((dec == LOW) & (y == 0)).sum() / max(1, (y == 0).sum())),
}

# paired bootstrap: is the macro-F1 gain real or luck?
rng = np.random.default_rng(CFG["seed"])
diffs = []
for _ in range(1000):
    i = rng.integers(0, len(y), len(y))
    diffs.append(f1_score(y[i], db_pred[i], average="macro") - f1_score(y[i], bl_pred[i], average="macro"))
ci = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]

# latency: one request at a time, like the API
lat = []
for a, b in zip(test.sentence1[:200], test.sentence2[:200]):
    t = time.perf_counter(); pr.compare(a, b); lat.append((time.perf_counter() - t) * 1000)
ops = {"device": pr.device, "latency_ms_p50": float(np.percentile(lat, 50)), "latency_ms_p95": float(np.percentile(lat, 95)),
       "throughput_pairs_per_s_batched": len(y) / batch_secs,
       "model_size_mb": (BEST / "model.safetensors").stat().st_size / 1e6,
       "baseline_size_mb": (ROOT / "artifacts/baseline/baseline.joblib").stat().st_size / 1e6}

# behaviour tests (exploratory, hand-written; not a benchmark)
beh = pd.read_csv(ROOT / "data/behaviour_cases.csv")
beh["baseline"] = bl["model"].predict(bl["featurizer"].transform(beh.sentence_a, beh.sentence_b))
beh["distilbert_score"] = pr.scores(beh.sentence_a.tolist(), beh.sentence_b.tolist())
beh["distilbert"] = (beh.distilbert_score >= 0.5).astype(int)
behaviour = {c: {"n": len(g), "baseline_correct": int((g.baseline == g.label).sum()),
                 "distilbert_correct": int((g.distilbert == g.label).sum())} for c, g in beh.groupby("category")}
beh.to_csv(OUT / "behaviour_results.csv", index=False)

# ---------- the gate ----------
gain = m_db["macro_f1"] - m_bl["macro_f1"]
gate_pass = gain >= CFG["gate"]["min_macro_f1_gain"] and m_db["false_equivalence"] <= m_bl["false_equivalence"]

targets = {"accuracy>=0.90": m_db["accuracy"] >= 0.90, "latency_p95<200ms": ops["latency_ms_p95"] < 200,
           "false_equivalence<0.05 (binary)": m_db["false_equivalence"] < 0.05,
           "false_equivalence<0.05 (after policy)": policy_test["false_equivalence_after_policy"] < 0.05}

report = {"reopened": reopened, "reopen_reason": args.reason, "policy": policy, "baseline": m_bl, "distilbert": m_db, "policy_on_test": policy_test,
          "macro_f1_gain": gain, "bootstrap_95ci_gain": ci, "gate_pass": bool(gate_pass), "ops": ops,
          "team_b_targets": targets, "behaviour": behaviour}


def rnd(o):
    """Round floats and turn numpy scalars into plain Python so JSON can store them."""
    if isinstance(o, dict):
        return {k: rnd(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [rnd(v) for v in o]
    if hasattr(o, "item"):            # numpy bool_, int64, float64
        o = o.item()
    return round(o, 4) if isinstance(o, float) else o


(OUT / "test_report.json").write_text(json.dumps(rnd(report), indent=2))

# ---------- print ----------
print(f"\n{'TEST':<22}{'baseline':>10}{'DistilBERT':>12}")
for k in ["accuracy", "macro_f1", "false_equivalence", "precision_eq", "recall_eq", "precision_not_eq", "recall_not_eq"]:
    print(f"{k:<22}{m_bl[k]:>10.3f}{m_db[k]:>12.3f}")
print(f"\nMacro-F1 gain: {gain*100:+.1f} points  (95% bootstrap CI {ci[0]*100:+.1f} to {ci[1]*100:+.1f})")
print(f"GATE (>= +{CFG['gate']['min_macro_f1_gain']*100:.0f} pts and no worse false equivalence): {'PASS' if gate_pass else 'FAIL'}")
print("\nDecision policy on test:", json.dumps(rnd(policy_test), indent=1))
print("\nOps:", json.dumps(rnd(ops), indent=1))
print("\nTeam B targets:", json.dumps(rnd(targets), indent=1))
print("\nBehaviour tests (correct / n):")
for c, v in behaviour.items():
    print(f"   {c:<10} baseline {v['baseline_correct']}/{v['n']}   DistilBERT {v['distilbert_correct']}/{v['n']}")

# ---------- figures for the deck ----------
RED, INK = "#B22222", "#222222"
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for a, (name, m) in zip(ax[:2], [("Baseline (logistic regression)", m_bl), ("DistilBERT (cased)", m_db)]):
    cm = np.array(m["confusion_matrix"])
    a.imshow(cm, cmap="Reds"); a.set_title(name)
    a.set_xticks([0, 1], ["not_eq", "eq"]); a.set_yticks([0, 1], ["not_eq", "eq"])
    a.set_xlabel("predicted"); a.set_ylabel("truth")
    for (i, j), v in np.ndenumerate(cm):
        a.text(j, i, f"{v:,}", ha="center", va="center", color="white" if v > cm.max() / 2 else INK, fontsize=13)
keys = ["accuracy", "macro_f1", "false_equivalence"]
xx = np.arange(len(keys))
ax[2].bar(xx - 0.2, [m_bl[k] for k in keys], 0.4, color=INK, label="baseline")
ax[2].bar(xx + 0.2, [m_db[k] for k in keys], 0.4, color=RED, label="DistilBERT")
ax[2].set_xticks(xx, keys); ax[2].set_ylim(0, 1); ax[2].legend(); ax[2].set_title("Test set")
fig.tight_layout(); fig.savefig(OUT / "test_comparison.png", dpi=150)

mlflow.set_tracking_uri(CFG["tracking_uri"].replace("sqlite:///", f"sqlite:///{ROOT}/"))
mlflow.set_experiment("headline-equivalence")
with mlflow.start_run(run_name="test_evaluation" + ("_reopened" if reopened else "")):
    mlflow.log_params({**policy, "reopened": reopened})
    mlflow.log_metrics({"test_baseline_macro_f1": m_bl["macro_f1"], "test_distilbert_macro_f1": m_db["macro_f1"],
                        "test_distilbert_false_equivalence": m_db["false_equivalence"],
                        "test_coverage": policy_test["coverage"], "latency_ms_p95": ops["latency_ms_p95"]})
    mlflow.log_artifact(str(OUT / "test_report.json")); mlflow.log_artifact(str(OUT / "test_comparison.png"))
print(f"\nWrote {OUT.relative_to(ROOT)}/test_report.json, test_comparison.png, behaviour_results.csv")
print("Steps 6-7 OK")
