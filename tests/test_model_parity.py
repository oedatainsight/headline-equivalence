"""Training/serving parity and behaviour checks on the REAL bundle (skipped if absent)."""
import json, pathlib
import pytest

BUNDLE = pathlib.Path(__file__).resolve().parents[1] / "artifacts/bundle/current"
pytestmark = [pytest.mark.model, pytest.mark.skipif(not (BUNDLE / "bundle.json").exists(), reason="no bundle")]


def test_bundle_hashes_match():
    import hashlib
    meta = json.loads((BUNDLE / "bundle.json").read_text())
    for name, h in meta["files"].items():
        assert hashlib.sha256((BUNDLE / name).read_bytes()).hexdigest() == h, f"{name} was modified"


def test_api_path_equals_batch_path():
    import torch
    from heq.inference import Predictor
    p = Predictor.from_bundle(BUNDLE, device="cpu")
    a, b = "Mayor rejects closure plan", "Closure plan rejected by mayor"
    single = p.compare(a, b)["score_equivalent"]
    enc = p.tok(a, b, return_tensors="pt")
    with torch.no_grad():
        direct = torch.softmax(p.model(**enc).logits, -1)[0, 1].item()
    assert abs(single - direct) < 1e-3
