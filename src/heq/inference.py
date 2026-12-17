"""One predictor used by evaluation, the API and the tests (no training/serving skew)."""
import json, pathlib, uuid
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from .errors import InputTooLong
from .policy import decide

LABELS = {0: "not_equivalent", 1: "equivalent"}


class Predictor:
    def __init__(self, model_dir, max_length: int, t_low: float, t_high: float,
                 model_version: str = "dev", device: str | None = None):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
        self.max_length, self.t_low, self.t_high = max_length, t_low, t_high
        self.model_version = model_version

    @classmethod
    def from_bundle(cls, bundle_dir, device=None):
        meta = json.loads((pathlib.Path(bundle_dir) / "bundle.json").read_text())
        return cls(bundle_dir, meta["max_length"], meta["policy"]["t_low"], meta["policy"]["t_high"],
                   meta["model_version"], device)

    def token_length(self, a: str, b: str) -> int:
        return len(self.tok(a, b)["input_ids"])

    @torch.no_grad()
    def scores(self, a_list, b_list, batch_size: int = 64) -> np.ndarray:
        out = []
        for i in range(0, len(a_list), batch_size):
            enc = self.tok(list(a_list[i:i + batch_size]), list(b_list[i:i + batch_size]),
                           padding=True, truncation=False, return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits
            out.append(torch.softmax(logits, dim=-1)[:, 1].float().cpu().numpy())
        return np.concatenate(out)

    def compare(self, a: str, b: str) -> dict:
        n = self.token_length(a, b)
        if n > self.max_length:   # never silently truncate: refuse instead
            raise InputTooLong(f"pair is {n} tokens; the limit is {self.max_length}")
        s = float(self.scores([a], [b])[0])
        return {
            "prediction": LABELS[int(s >= 0.5)],
            "score_equivalent": round(s, 4),
            "decision": decide(s, self.t_low, self.t_high),
            "model_version": self.model_version,
            "request_id": str(uuid.uuid4()),
        }
