"""FastAPI service exposing the cached cross-lingual Danish NER model.

Run:  uvicorn app:app --reload --port 8000
The model artifact must exist first:  python scripts/train.py
"""

import json
from pathlib import Path
from typing import List

import spacy
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO_ROOT / "models" / "transfer-da"
METRICS_PATH = REPO_ROOT / "models" / "metrics.json"

MODEL_DESCRIPTION = (
    "spaCy NER trained on high-resource English (CoNLL-2003) and fine-tuned on "
    "low-resource Danish. Danish stands in as a proxy for genuinely low-resource / "
    "Indigenous languages where the same cross-lingual transfer technique applies."
)

app = FastAPI(title="Low-Resource NER", description=MODEL_DESCRIPTION, version="1.0.0")

# Allow the Blazor WebAssembly frontend (served from a different origin) to call us.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_model = None
_metrics: dict = {}


@app.on_event("startup")
def _load():
    global _model, _metrics
    if MODEL_DIR.exists():
        _model = spacy.load(MODEL_DIR)
    if METRICS_PATH.exists():
        _metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))


class AnnotateRequest(BaseModel):
    text: str


class Entity(BaseModel):
    start: int
    end: int
    label: str
    text: str


class AnnotateResponse(BaseModel):
    text: str
    entities: List[Entity]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.get("/info")
def info():
    entity_types = _metrics.get("entity_types", ["LOC", "MISC", "ORG", "PER"])
    return {
        "description": MODEL_DESCRIPTION,
        "entity_types": entity_types,
        "metrics": _metrics,
        "model_loaded": _model is not None,
    }


@app.post("/annotate", response_model=AnnotateResponse)
def annotate(req: AnnotateRequest):
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run `python scripts/train.py` first.",
        )
    doc = _model(req.text)
    entities = [
        Entity(start=e.start_char, end=e.end_char, label=e.label_, text=e.text)
        for e in doc.ents
    ]
    return AnnotateResponse(text=req.text, entities=entities)
