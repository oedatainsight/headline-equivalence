"""Step 2: data audit. Look before you train.

Checks schema, missing text, label balance, duplicates, leakage between splits,
word overlap by label (the PAWS trap), and token lengths (to choose max_length).
Writes artifacts/audit/audit.json and artifacts/audit/audit.png (for the deck).
Run:  python scripts/02_audit.py
"""
import json, pathlib, re
import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs/project.yaml").read_text())
OUT = ROOT / "artifacts/audit"
OUT.mkdir(parents=True, exist_ok=True)
report = {}

# ---------- load ----------
splits = {
    name: pd.read_csv(ROOT / CFG["data"]["raw_dir"] / fname, sep="\t", keep_default_na=False)
    for name, fname in CFG["data"]["splits"].items()
}

# ---------- 1. schema + missing ----------
print("1. SCHEMA AND MISSING TEXT")
for name, df in splits.items():
    assert list(df.columns) == ["id", "sentence1", "sentence2", "label"], df.columns
    labels = sorted(df["label"].unique().tolist())
    blank = int(((df["sentence1"].str.strip() == "") | (df["sentence2"].str.strip() == "")).sum())
    print(f"   {name:<5} rows={len(df):,}  labels={labels}  blank_text_rows={blank}")
    assert set(labels) <= {0, 1}
    report.setdefault(name, {})["blank_rows"] = blank

# ---------- 2. label balance ----------
print("\n2. LABEL BALANCE (share of label 1 = paraphrase)")
for name, df in splits.items():
    p1 = df["label"].mean()
    print(f"   {name:<5} paraphrase={p1:.1%}  not_paraphrase={1 - p1:.1%}")
    report[name]["share_label_1"] = round(float(p1), 4)

# ---------- 3. duplicates inside each split ----------
print("\n3. DUPLICATES INSIDE EACH SPLIT")
for name, df in splits.items():
    exact = int(df.duplicated(["sentence1", "sentence2"]).sum())
    fwd = set(zip(df.sentence1, df.sentence2))
    reversed_pairs = sum((b, a) in fwd for a, b in fwd if a != b) // 2
    conflict = int(df.groupby(["sentence1", "sentence2"])["label"].nunique().gt(1).sum())
    print(f"   {name:<5} exact_dup_pairs={exact}  reversed_pairs={reversed_pairs}  same_pair_conflicting_labels={conflict}")
    report[name].update(exact_dups=exact, reversed_pairs=reversed_pairs, label_conflicts=conflict)

# ---------- 4. leakage between splits ----------
print("\n4. LEAKAGE BETWEEN SPLITS")
pairs = {n: set(zip(d.sentence1, d.sentence2)) | set(zip(d.sentence2, d.sentence1)) for n, d in splits.items()}
sents = {n: set(d.sentence1) | set(d.sentence2) for n, d in splits.items()}
ids = {n: set(d.id) for n, d in splits.items()}
report["leakage"] = {}
for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]:
    pa = len(set(zip(splits[b].sentence1, splits[b].sentence2)) & pairs[a])
    sa = len(sents[a] & sents[b])
    ia = len(ids[a] & ids[b])
    print(f"   {a}->{b:<5} shared_pairs={pa}  shared_sentences={sa:,}  shared_ids={ia}")
    report["leakage"][f"{a}_{b}"] = {"pairs": pa, "sentences": sa, "ids": ia}

# ---------- 5. word overlap by label (why PAWS beats bag-of-words) ----------
print("\n5. WORD OVERLAP BY LABEL  (Jaccard = |A n B| / |A u B|)")
tok = lambda s: set(re.findall(r"\w+", s.lower()))
train = splits["train"].copy()
train["jaccard"] = [len(tok(a) & tok(b)) / max(1, len(tok(a) | tok(b))) for a, b in zip(train.sentence1, train.sentence2)]
for lab, g in train.groupby("label"):
    print(f"   label={lab}  mean={g.jaccard.mean():.3f}  median={g.jaccard.median():.3f}")
report["jaccard_by_label"] = {int(k): round(float(v), 4) for k, v in train.groupby("label").jaccard.mean().items()}

# ---------- 6. token lengths (choose max_length) ----------
print("\n6. TOKEN LENGTHS (DistilBERT cased tokenizer, both sentences together)")
tk = AutoTokenizer.from_pretrained(CFG["transformer"]["checkpoint"])
report["token_lengths"] = {}
all_lens = []
for name, df in splits.items():
    enc = tk(df.sentence1.tolist(), df.sentence2.tolist(), truncation=False)
    lens = np.array([len(x) for x in enc["input_ids"]])
    all_lens.append(lens)
    q = {f"p{p}": int(np.percentile(lens, p)) for p in (50, 95, 99)}
    over = {f"over_{m}": int((lens > m).sum()) for m in (64, 128, 256)}
    print(f"   {name:<5} {q}  max={lens.max()}  {over}")
    report["token_lengths"][name] = {**q, "max": int(lens.max()), **over}
lens = np.concatenate(all_lens)
suggest = next(m for m in (64, 96, 128, 192, 256, 512) if (lens > m).mean() == 0 or (lens > m).sum() <= 5)
report["suggested_max_length"] = suggest
print(f"   -> suggested max_length = {suggest}  (pairs longer than this: {(lens > suggest).sum()})")

# ---------- figure for the deck ----------
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
shares = [report[n]["share_label_1"] for n in splits]
ax[0].bar(list(splits), shares, color="#B22222"); ax[0].bar(list(splits), [1 - s for s in shares], bottom=shares, color="#222222")
ax[0].set_title("Label balance (red = paraphrase)"); ax[0].set_ylim(0, 1)
for lab, c in [(0, "#222222"), (1, "#B22222")]:
    ax[1].hist(train[train.label == lab].jaccard, bins=40, alpha=0.6, color=c, label=f"label {lab}")
ax[1].set_title("Word overlap (Jaccard) by label, train"); ax[1].legend()
ax[2].hist(lens, bins=60, color="#222222"); ax[2].axvline(suggest, color="#B22222", ls="--")
ax[2].set_title(f"Pair token length (max_length={suggest})")
fig.tight_layout(); fig.savefig(OUT / "audit.png", dpi=150)

(OUT / "audit.json").write_text(json.dumps(report, indent=2))
print(f"\nWrote {OUT.relative_to(ROOT)}/audit.json and audit.png")
print("Step 2 OK")
