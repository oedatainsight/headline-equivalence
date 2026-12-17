"""Step 8: package the frozen model as an immutable, versioned bundle.

bundle = model + tokenizer + policy thresholds + lineage (data revision, metrics, file hashes).
The same bundle is what the API loads and what Docker ships, so test and production run identical bits.
Run:  python scripts/08_package.py
"""
import hashlib, json, pathlib, shutil, subprocess, sys, time
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import heq  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs/project.yaml").read_text())
BEST, EVAL = ROOT / "artifacts/distilbert/best", ROOT / "artifacts/eval"
report = json.loads((EVAL / "test_report.json").read_text())
if not report["gate_pass"]:
    sys.exit("Gate FAILED in Step 7: per the proposal, DistilBERT is not packaged. Discuss with Claude.")

sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
model_sha = sha(BEST / "model.safetensors")
version = f"heq-distilbert-{time.strftime('%Y%m%d')}-{model_sha[:8]}"
try:
    code_rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
except Exception:
    code_rev = f"no-git-{heq.__version__}"

dest = ROOT / "artifacts/bundle" / version
if dest.exists():
    sys.exit(f"{version} already exists: bundles are immutable. Retrain or bump the version instead.")
dest.mkdir(parents=True)
for f in BEST.iterdir():
    if f.name not in {"dev_scores.npy"}:
        shutil.copy2(f, dest / f.name)

meta = {
    "model_version": version,
    "code_revision": code_rev,
    "base_checkpoint": CFG["transformer"]["checkpoint"],
    "max_length": CFG["transformer"]["max_length"],
    "policy": json.loads((EVAL / "policy.json").read_text()),
    "data": json.loads((ROOT / "data/manifest.json").read_text()),
    "test_metrics": {k: report["distilbert"][k] for k in ("accuracy", "macro_f1", "false_equivalence")},
    "files": {f.name: sha(f) for f in sorted(dest.iterdir())},
    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
(dest / "bundle.json").write_text(json.dumps(meta, indent=2))

current = ROOT / "artifacts/bundle/current"      # what the API / Docker image load
if current.exists():
    shutil.rmtree(current)
shutil.copytree(dest, current)
print(f"Bundle {version}\n  -> {dest.relative_to(ROOT)}\n  -> {current.relative_to(ROOT)} (promoted)")
print("Rollback = copy an older bundle folder over 'current' and restart the service.")
print("Step 8 OK")
