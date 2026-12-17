"""Step 5: fine-tune cased DistilBERT as a cross-encoder (the 'careful reader').

Plain PyTorch loop so every moving part is visible:
  forward pass -> cross-entropy loss -> backprop -> AdamW step -> learning-rate schedule.
Selects the best epoch and learning rate by DEV macro-F1. Test stays sealed until Step 7.

Run a 2-minute smoke test first:   python scripts/05_finetune.py --smoke
Then the real run:                 python scripts/05_finetune.py
"""
import argparse, json, pathlib, random, shutil, sys, time
import mlflow, numpy as np, pandas as pd, torch, yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true", help="tiny run to check the pipeline end to end")
args = ap.parse_args()

ROOT = pathlib.Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs/project.yaml").read_text())
T = CFG["transformer"]
MANIFEST = json.loads((ROOT / "data/manifest.json").read_text())
OUT = ROOT / ("artifacts/smoke" if args.smoke else "artifacts/distilbert")
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Device: {DEVICE}")


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


# ---------- data (same cleaning rule as the baseline) ----------
read = lambda n: pd.read_csv(ROOT / CFG["data"]["raw_dir"] / CFG["data"]["splits"][n], sep="\t", keep_default_na=False)
train, dev = read("train"), read("dev")
if CFG["baseline"]["drop_conflicting_train_pairs"]:
    train = train[train.groupby(["sentence1", "sentence2"])["label"].transform("nunique") == 1].reset_index(drop=True)
epochs, lrs = T["epochs"], T["learning_rates"]
if args.smoke:
    train, dev = train.sample(512, random_state=0), dev.sample(512, random_state=0)
    epochs, lrs = 1, lrs[:1]
print(f"Train pairs: {len(train):,}   Dev pairs: {len(dev):,}")

# ---------- tokenize: [CLS] A [SEP] B [SEP] ----------
tok = AutoTokenizer.from_pretrained(T["checkpoint"])


def encode(df):
    enc = tok(df.sentence1.tolist(), df.sentence2.tolist(), truncation=False)
    longest = max(len(x) for x in enc["input_ids"])
    assert longest <= T["max_length"], f"pair of {longest} tokens exceeds max_length; refusing to truncate"
    return [{"input_ids": i, "attention_mask": m, "labels": int(y)}
            for i, m, y in zip(enc["input_ids"], enc["attention_mask"], df.label)]


def collate(items):
    # dynamic padding: pad only to the longest pair in THIS batch
    batch = tok.pad([{k: v for k, v in it.items() if k != "labels"} for it in items], return_tensors="pt")
    batch["labels"] = torch.tensor([it["labels"] for it in items])
    return batch


train_ds, dev_ds = encode(train), encode(dev)
dev_loader = DataLoader(dev_ds, batch_size=128, shuffle=False, collate_fn=collate)


@torch.no_grad()
def evaluate(model):
    model.eval()
    probs, losses = [], []
    for b in dev_loader:
        b = {k: v.to(DEVICE) for k, v in b.items()}
        out = model(**b)
        losses.append(out.loss.item() * len(b["labels"]))
        probs.append(torch.softmax(out.logits, dim=-1)[:, 1].float().cpu().numpy())  # score_equivalent
    p = np.concatenate(probs)
    y = dev.label.values
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return p, {"dev_loss": sum(losses) / len(y), "dev_accuracy": accuracy_score(y, pred),
               "dev_macro_f1": f1_score(y, pred, average="macro"), "dev_false_equivalence": fp / max(1, fp + tn)}


mlflow.set_tracking_uri(CFG["tracking_uri"].replace("sqlite:///", f"sqlite:///{ROOT}/"))
mlflow.set_experiment("headline-equivalence-smoke" if args.smoke else "headline-equivalence")
overall = {"macro_f1": -1}
curves = {}

for lr in lrs:
    seed_all(CFG["seed"])
    g = torch.Generator().manual_seed(CFG["seed"])
    train_loader = DataLoader(train_ds, batch_size=T["batch_size"], shuffle=True, collate_fn=collate, generator=g)
    model = AutoModelForSequenceClassification.from_pretrained(
        T["checkpoint"], num_labels=2,
        id2label={0: "not_equivalent", 1: "equivalent"}, label2id={"not_equivalent": 0, "equivalent": 1},
    ).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = epochs * len(train_loader)
    warm = max(1, int(0.06 * total))
    # learning rate: ramp up for 6% of steps (warmup), then decay linearly to 0
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    run_dir = OUT / f"lr_{lr}"
    curves[lr] = {"step": [], "train_loss": [], "epoch_dev_f1": []}
    best_f1 = -1
    with mlflow.start_run(run_name=f"distilbert_lr={lr}{'_smoke' if args.smoke else ''}"):
        mlflow.log_params({"model": T["checkpoint"], "lr": lr, "epochs": epochs, "batch_size": T["batch_size"],
                           "max_length": T["max_length"], "warmup_steps": warm, "device": DEVICE,
                           "data_revision": MANIFEST["hf_revision"], "train_rows": len(train)})
        step, t0, running = 0, time.time(), []
        for ep in range(1, epochs + 1):
            model.train()
            for b in train_loader:
                b = {k: v.to(DEVICE) for k, v in b.items()}
                loss = model(**b).loss          # cross-entropy: -log p(true label)
                loss.backward()                 # backprop: gradient of loss w.r.t. every weight
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                step += 1
                running.append(loss.item())
                if step % 50 == 0 or step == total:
                    avg = float(np.mean(running[-50:]))
                    mlflow.log_metric("train_loss", avg, step=step)
                    curves[lr]["step"].append(step); curves[lr]["train_loss"].append(avg)
                if step % 200 == 0:
                    el = time.time() - t0
                    print(f"  lr={lr} epoch {ep} step {step}/{total}  loss={np.mean(running[-200:]):.3f}  "
                          f"elapsed {el/60:.1f} min, ~{el/step*(total-step)/60:.0f} min left")
            probs, m = evaluate(model)
            mlflow.log_metrics(m, step=step)
            curves[lr]["epoch_dev_f1"].append(m["dev_macro_f1"])
            print(f"lr={lr} epoch {ep}: dev macro-F1={m['dev_macro_f1']:.3f}  acc={m['dev_accuracy']:.3f}  "
                  f"false_equiv={m['dev_false_equivalence']:.3f}  dev_loss={m['dev_loss']:.3f}")
            if m["dev_macro_f1"] > best_f1:     # keep the best epoch of this run
                best_f1 = m["dev_macro_f1"]
                model.save_pretrained(run_dir); tok.save_pretrained(run_dir)
                np.save(run_dir / "dev_scores.npy", probs)
                (run_dir / "dev_metrics.json").write_text(json.dumps({"lr": lr, "epoch": ep, **m}, indent=2))
        mlflow.log_metric("best_dev_macro_f1", best_f1)
        mlflow.log_metric("train_minutes", (time.time() - t0) / 60)
    if best_f1 > overall["macro_f1"]:
        overall = {"macro_f1": best_f1, "lr": lr, "dir": run_dir}
    del model, opt
    if DEVICE == "mps":
        torch.mps.empty_cache()

# ---------- pick the winner (by dev only) ----------
best_dir = OUT / "best"
if best_dir.exists():
    shutil.rmtree(best_dir)
shutil.copytree(overall["dir"], best_dir)
print(f"\nSelected lr={overall['lr']} (dev macro-F1={overall['macro_f1']:.3f}) -> {best_dir.relative_to(ROOT)}")

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for lr, c in curves.items():
    ax[0].plot(c["step"], c["train_loss"], label=f"lr={lr}")
    ax[1].plot(range(1, len(c["epoch_dev_f1"]) + 1), c["epoch_dev_f1"], marker="o", label=f"lr={lr}")
ax[0].set_title("Training loss (cross-entropy)"); ax[0].set_xlabel("step"); ax[0].legend()
ax[1].set_title("Dev macro-F1 by epoch"); ax[1].set_xlabel("epoch"); ax[1].legend()
fig.tight_layout(); fig.savefig(OUT / "training_curves.png", dpi=150)
print(f"Saved {OUT.relative_to(ROOT)}/training_curves.png")
print("Step 5 smoke OK" if args.smoke else "Step 5 OK")
