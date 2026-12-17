"""Inference API.  Run locally:  uvicorn service.app:app --port 8000   (from the project folder)

POST /compare  {sentence_a, sentence_b} -> prediction, score_equivalent, decision, model_version, request_id
GET  /health   ready only after the model has loaded
GET  /version  model version, code revision, data revision
"""
import json, logging, os, pathlib, sys, time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from heq.errors import InputTooLong  # noqa: E402

log = logging.getLogger("heq")
logging.basicConfig(level=logging.INFO, format="%(message)s")
STATE: dict = {}


class FakePredictor:
    """Used only by CI contract tests (HEQ_FAKE_MODEL=1): no model download needed."""
    model_version, max_length, meta = "fake-0", 192, {"code_revision": "ci", "data": {"hf_revision": "none"}}

    def compare(self, a, b):
        if len(a.split()) + len(b.split()) > self.max_length:
            raise InputTooLong("too long")
        sa, sb = set(a.lower().split()), set(b.lower().split())
        s = len(sa & sb) / max(1, len(sa | sb))
        return {"prediction": "equivalent" if s >= .5 else "not_equivalent", "score_equivalent": round(s, 4),
                "decision": "uncertain", "model_version": self.model_version, "request_id": "fake"}


@asynccontextmanager
async def lifespan(app):
    if os.getenv("HEQ_FAKE_MODEL") == "1":
        STATE["predictor"] = FakePredictor()
    else:
        from heq.inference import Predictor
        bundle = pathlib.Path(os.getenv("HEQ_BUNDLE", ROOT / "artifacts/bundle/current"))
        p = Predictor.from_bundle(bundle, device=os.getenv("HEQ_DEVICE"))
        p.meta = json.loads((bundle / "bundle.json").read_text())
        STATE["predictor"] = p
    yield
    STATE.clear()


app = FastAPI(title="Headline equivalence API", version="1.0", lifespan=lifespan)


class CompareRequest(BaseModel):
    sentence_a: str = Field(..., min_length=1, max_length=1000, examples=["Mayor rejects closure plan"])
    sentence_b: str = Field(..., min_length=1, max_length=1000, examples=["Closure plan rejected by mayor"])

    @field_validator("sentence_a", "sentence_b")
    @classmethod
    def not_blank(cls, v):
        if not v.strip():
            raise ValueError("must not be blank")
        return v


class CompareResponse(BaseModel):
    prediction: Literal["equivalent", "not_equivalent"]
    score_equivalent: float
    decision: Literal["low_change_risk", "uncertain", "meaning_change_risk"]
    model_version: str
    request_id: str
    latency_ms: float


@app.get("/health")
def health():
    if "predictor" not in STATE:
        raise HTTPException(503, "model not loaded")
    return {"status": "ready", "model_version": STATE["predictor"].model_version}


@app.get("/version")
def version():
    p = STATE["predictor"]
    return {"model_version": p.model_version, "code_revision": p.meta["code_revision"],
            "data_revision": p.meta["data"]["hf_revision"]}


@app.post("/compare", response_model=CompareResponse)
def compare(req: CompareRequest):
    t = time.perf_counter()
    try:
        out = STATE["predictor"].compare(req.sentence_a, req.sentence_b)
    except InputTooLong as e:
        raise HTTPException(422, f"Input too long: {e}. Rejected rather than truncated.")
    out["latency_ms"] = round((time.perf_counter() - t) * 1000, 2)
    # one structured log line per request = raw material for monitoring (no raw text logged)
    log.info(json.dumps({"event": "compare", "request_id": out["request_id"], "len_a": len(req.sentence_a),
                         "len_b": len(req.sentence_b), "score": out["score_equivalent"],
                         "decision": out["decision"], "latency_ms": out["latency_ms"],
                         "model_version": out["model_version"]}))
    return out
