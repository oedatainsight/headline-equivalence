# Headline Equivalence: does a rewritten headline still tell the same story?

[![ci](https://github.com/oedatainsight/headline-equivalence/actions/workflows/ci.yml/badge.svg)](https://github.com/oedatainsight/headline-equivalence/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Model](https://img.shields.io/badge/model-DistilBERT%20cross--encoder-orange)
![Serving](https://img.shields.io/badge/serving-FastAPI%20%2B%20Docker-009688)
![Tracking](https://img.shields.io/badge/tracking-MLflow-0194E2)

A fine-tuned **cased DistilBERT cross-encoder** that scores whether two headlines mean the same thing, wrapped in a **reproducible MLOps pipeline**: pinned and checksummed data, a pre-registered adoption gate, a test set that can only be opened once, a versioned model bundle, and a FastAPI service in Docker with CI.

> **Same words, different story:** "Editor interviews mayor" vs. "Mayor interviews editor"
> **Different words, same story:** "Mayor rejects closure plan" vs. "Closure plan rejected by mayor"
>
> A bag-of-words model can't tell these apart. This project measures how far a cross-encoder gets, and where it still fails.

Built as a group project (Team B) for an AI/ML Ops course. It is designed as a candidate component for [**Headline Hunt**](https://playgisthunt.com/headline.html), a daily reading game by Gist Hunt that is built on exactly this "same story or not?" judgement.

📑 **Slides:** [view the deck as PDF](docs/deck/Headline_Equivalence_TeamB.pdf) (19 slides) · [PowerPoint](docs/deck/Headline_Equivalence_TeamB.pptx)

<p>
  <a href="docs/deck/Headline_Equivalence_TeamB.pdf"><img src="docs/slides/slide-09.png" alt="Slide 9: held-out test evaluation and adoption gate" width="32%"></a>
  <a href="docs/deck/Headline_Equivalence_TeamB.pdf"><img src="docs/slides/slide-10.png" alt="Slide 10: error analysis and selective classification policy" width="32%"></a>
  <a href="docs/deck/Headline_Equivalence_TeamB.pdf"><img src="docs/slides/slide-17.png" alt="Slide 17: end-to-end pipeline demonstration" width="32%"></a>
</p>

---

## Results at a glance

Held-out PAWS-Wiki test set (8,000 pairs), scored once after every choice was frozen on dev.

| | Baseline (logistic regression) | **DistilBERT** |
|---|---:|---:|
| Macro-F1 | 0.533 | **0.890** |
| Accuracy | 54.2% | **89.1%** |
| False equivalence (different story called "same") | 63.6% | **12.8%** |
| False equivalence with the uncertainty policy | n/a | **1.3%** (70% of pairs decided automatically) |
| p95 latency per request (Apple GPU) | n/a | 5.2 ms |

- **Adoption gate: PASS.** +35.7 macro-F1 points over the baseline; 95% paired-bootstrap interval **+34.6 to +37.1**, against a pre-registered bar of +3.
- **Misses reported next to wins:** accuracy came in at 89.1% against a 90% target, and binary false equivalence (12.8%) missed its 5% target. It only meets the target once the uncertainty policy routes doubtful pairs to a human.

Full numbers: [`reports/test_report.json`](reports/test_report.json).

## Why it's hard: overlap tells you nothing here

<img src="docs/images/data_audit.png" alt="Data audit: label balance, word overlap by label, token lengths" width="100%">

PAWS (Paraphrase Adversaries from Word Scrambling) is built so that both classes share the same words. Mean word overlap (Jaccard) is **0.893 for paraphrases and 0.893 for non-paraphrases**. The audit predicted the baseline's failure before it was trained: on dev it scored *below* the 55.8% you'd get by always answering "not equivalent". Only word order and structure separate the classes, so the model has to read both sentences together.

## Approach

**Model.** `distilbert-base-cased` as a cross-encoder: `[CLS] headline A [SEP] headline B [SEP]` goes through the network as one input, so attention compares every word in A with every word in B, including position. Cased because "US" vs "us" and "May" vs "may" matter in headlines.

**Training.** Cross-entropy, AdamW with 6% warm-up and linear decay, 3 epochs, batch 32, learning rates {2e-5, 3e-5}, about 23 min per run on Apple Silicon (MPS). A 512-pair smoke run proved the loop end to end first. Model selection used dev only.

<img src="docs/images/training_curves.png" alt="Training loss and dev macro-F1 by epoch" width="100%">

The loss sits at 0.69 (= ln 2, a coin flip) until about step 600, then the model "gets it". At lr 3e-5 epoch 3 overfit (dev loss 0.282 → 0.330), and keeping the best epoch acts as early stopping. The two learning rates differ by 0.0002 macro-F1, so the result does not hinge on that choice.

**Selective classification.** A binary 12.8% false-equivalence rate is too high for an editor to trust, so a policy sits on top of the score. Thresholds were frozen on dev so each automatic zone is at least 95% pure:

| Score | Decision | Share of test | Precision on test |
|---|---|---:|---:|
| ≥ 0.99 | `low_change_risk` | 19.4% | 96.3% truly the same |
| 0.36 – 0.99 | `uncertain` → human editor | 29.7% | n/a |
| ≤ 0.36 | `meaning_change_risk` | 50.9% | 93.8% truly different |

## MLOps pipeline

```mermaid
flowchart LR
    A[Acquire<br/>pinned HF revision<br/>SHA-256 per split] --> B[Validate<br/>audit, leakage,<br/>label conflicts]
    B --> C[Train<br/>baseline + DistilBERT<br/>MLflow tracking]
    C --> D{Gate<br/>select on dev<br/>score test once}
    D -- pass --> E[Package<br/>versioned bundle<br/>+ file hashes]
    D -. fail .-> X[stop]
    E --> F[Serve<br/>FastAPI in Docker]
    F --> G[Monitor<br/>drift, uncertain rate,<br/>editor overrides]
```

| Practice | How it's done here |
|---|---|
| Data lineage | Pinned Hugging Face revision `161ece95` plus a SHA-256 fingerprint per split in [`data/manifest.json`](data/manifest.json). If a byte changes, the pipeline stops. |
| Config as code | One file, [`configs/project.yaml`](configs/project.yaml). A run is fully described by code commit + config + data checksum. |
| Pre-registered success criteria | Targets and the +3 macro-F1 gate were fixed in the proposal before training. |
| Test-once lock | [`scripts/07_evaluate.py`](scripts/07_evaluate.py) refuses to re-score the test set without a written reason. The one reopening (a crash before any numbers were shown) is on record in [`reports/TEST_OPENED.json`](reports/TEST_OPENED.json). |
| Immutable release bundle | `heq-distilbert-20261210-a4a92dce`: model, tokenizer, thresholds, data revision and file hashes ([`reports/bundle.json`](reports/bundle.json)). Rollback = restore the previous bundle. |
| Training/serving parity | A test checks that the API path returns the same score as the batch evaluation path. |
| CI | GitHub Actions runs config checks and unit + API-contract tests on every push. Training is triggered by hand, never by CI. |
| Safe serving | Over-length inputs are rejected with `422`, never silently truncated. One structured log line per request, with no raw text logged. |

## Where the model doesn't transfer (yet)

PAWS is Wikipedia sentences; the real target is headlines. Twenty hand-written headline probes ([`data/behaviour_cases.csv`](data/behaviour_cases.csv), CheckList-style):

| Probe category | DistilBERT | Baseline |
|---|:---:|:---:|
| Role swaps ("Editor interviews mayor" ↔ "Mayor interviews editor") | 3/3 | 1/3 |
| Flipped actions | 3/3 | 1/3 |
| Number changes | 2/3 | 0/3 |
| Passive voice ("Closure plan rejected by mayor") | **0/3** | 3/3 |
| Negation | **0/3** | 0/3 |
| Synonyms | 1/3 | 3/3 |
| Certainty / hedging | 1/2 | 1/2 |

PAWS paraphrases reuse the same words, so a rewrite that *adds* words ("rejected **by**") looks like a change to it. In causal terms this is a **transportability** problem: P_PAWS(Y | X) ≠ P_headlines(Y | X). It's a small probe set, so treat it as a warning light rather than a measurement. It is the reason for the shadow-mode rollout below.

## Proposed use in Headline Hunt

[Headline Hunt](https://playgisthunt.com/headline.html) shows players a real headline and several rewordings; they have to spot which ones keep the story and which quietly change it. The classifier is designed as a building block for that content pipeline:

- **New sources:** group headlines from different outlets that tell the same story, so a duplicate is never served twice.
- **Revisions:** flag when an outlet's headline edit changes meaning, not just wording.
- **Source onboarding:** score a new source in shadow mode and compare its score profile with trusted sources before acting on it.
- **Puzzle quality:** check that each faithful retelling keeps the story and each near-miss changes it, with uncertain cases going to an editor.

Rollout plan: (1) shadow mode, act on nothing → (2) flags for editors only → (3) a randomised comparison, where a coin (not the model) decides which half of a new source's headlines get the checks. People always make the final editorial call.

## Run it

Python 3.12. Steps are numbered and run from the repo root:

```bash
pip install -r requirements.txt
python scripts/00_check_env.py         # environment check
python scripts/01_download.py          # data/raw/*.tsv, verified against data/manifest.json
python scripts/02_audit.py             # artifacts/audit/
python scripts/03_baseline.py          # artifacts/baseline/
python scripts/04_tokenize_demo.py     # shows what the cross-encoder sees
python scripts/05_finetune.py          # artifacts/distilbert/ (about 23 min per lr on Apple Silicon)
python scripts/07_evaluate.py          # artifacts/eval/ (the test set can be opened once)
python scripts/08_package.py           # artifacts/bundle/<version> and bundle/current
pytest -q                              # 9 tests; model tests run once a bundle exists
```

Serve and call it:

```bash
uvicorn service.app:app --port 8000    # interactive docs at http://localhost:8000/docs
python scripts/demo_client.py
```

```http
POST /compare
{"sentence_a": "Editor interviews mayor", "sentence_b": "Mayor interviews editor"}

200 OK
{"prediction": "not_equivalent", "score_equivalent": 0.281, "decision": "meaning_change_risk",
 "model_version": "heq-distilbert-20261210-a4a92dce", "request_id": "…", "latency_ms": …}
```

Docker (CPU, ships exactly one frozen bundle):

```bash
docker build -t heq-api . && docker run -p 8000:8000 heq-api
```

Experiment tracking: `mlflow ui --backend-store-uri sqlite:///mlflow.db`

> Trained weights (263 MB) and the raw data aren't committed. The data is re-downloaded from the pinned revision and checked against its hashes; the model is reproduced by steps 5–8.

## Repository layout

```
configs/project.yaml     every setting in one place
scripts/00–08            the pipeline, one numbered step per script
src/heq/                 features, decision policy, inference
service/app.py           FastAPI: /compare, /health, /version
tests/                   unit, API-contract (fake model) and real-bundle parity tests
reports/                 frozen results: audit, dev/test metrics, policy, bundle record
data/                    manifest (pinned revision + hashes) and headline behaviour probes
docs/                    deck (PDF + PPTX), slide previews and figures
.github/workflows/ci.yml CI on every push
```

## Next steps

- About 120 team-labelled headline pairs to fine-tune and evaluate on the real domain (passive voice, negation)
- Probability calibration
- CPU latency measured inside the Docker container
- Shadow mode on one live source

## Team

Built as a group project (Team B) for an AI/ML Ops course.

## References

- Zhang, Baldridge & He (2019). *PAWS: Paraphrase Adversaries from Word Scrambling.* NAACL-HLT.
- Sanh, Debut, Chaumond & Wolf (2019). *DistilBERT, a distilled version of BERT.* arXiv:1910.01108.
- Ribeiro, Wu, Guestrin & Singh (2020). *Beyond Accuracy: Behavioral Testing of NLP Models with CheckList.* ACL.
- Data: [google-research-datasets/paws](https://huggingface.co/datasets/google-research-datasets/paws), `labeled_final`, revision `161ece95`.
