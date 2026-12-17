"""Step 1: download PAWS-Wiki Labeled Final from Hugging Face, fingerprint it, write a manifest."""
import datetime, hashlib, json, pathlib
import yaml
from datasets import load_dataset
from huggingface_hub import HfApi

ROOT = pathlib.Path(__file__).resolve().parents[1]
cfg = yaml.safe_load((ROOT / "configs/project.yaml").read_text())["data"]
raw = ROOT / cfg["raw_dir"]
raw.mkdir(parents=True, exist_ok=True)
manifest_path = ROOT / "data/manifest.json"
HF_SPLIT = {"train": "train", "dev": "validation", "test": "test"}

def sha256(path):
    """Fingerprint: change one byte and the whole hash changes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

# 1. Pin the exact dataset version (a git commit on Hugging Face).
old = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
revision = cfg.get("hf_revision") or (old or {}).get("hf_revision")
if revision is None:
    revision = HfApi().dataset_info(cfg["hf_repo"]).sha
    print(f"First download: pinning dataset revision {revision}")
else:
    print(f"Using pinned dataset revision {revision}")

# 2. Download that exact version.
ds = load_dataset(cfg["hf_repo"], cfg["hf_config"], revision=revision)

# 3. Save each split as TSV and fingerprint it.
splits = {}
for name, fname in cfg["splits"].items():
    out = raw / fname
    df = ds[HF_SPLIT[name]].to_pandas()[["id", "sentence1", "sentence2", "label"]]
    df.to_csv(out, sep="\t", index=False)
    rows, expected = len(df), cfg["expected_rows"][name]
    digest = sha256(out)
    print(f"{name:<5} rows={rows:,}  expected={expected:,}  {'OK' if rows == expected else 'MISMATCH'}  sha256={digest[:16]}...")
    if old:
        assert old["splits"][name]["sha256"] == digest, f"{name} changed since the first download!"
    splits[name] = {"path": str(out.relative_to(ROOT)), "rows": rows, "sha256": digest}

# 4. Data manifest = lineage.
manifest = {
    "source": f"https://huggingface.co/datasets/{cfg['hf_repo']}",
    "config": cfg["hf_config"],
    "hf_revision": revision,
    "retrieved_utc": (old or {}).get("retrieved_utc")
    or datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    "splits": splits,
}
manifest_path.write_text(json.dumps(manifest, indent=2))
print(f"\nManifest written: {manifest_path.relative_to(ROOT)}")
ok = all(s["rows"] == cfg["expected_rows"][k] for k, s in splits.items())
print("Step 1 OK" if ok else "Step 1: row counts differ, tell Claude")
