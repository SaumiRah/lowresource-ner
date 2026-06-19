# Low-Resource NER — Cross-Lingual Transfer Demonstrator

A small full-stack project that builds a **named-entity recognizer (NER)** for a lower-resource language by transferring knowledge from a high-resource one. A Python
linguistics backend (spaCy) trains and serves the model; a C#/Blazor frontend lets you paste text and see the entities it finds.

> **Disclaimers** 
> - This demo uses an open, annotated **Danish** dataset. Danish is *not* an endangered or genuinely low-resource language; it simply has *less* annotated data than English, which makes it a
> convenient stand-in. The point is the **technique**: train where data is plentiful
> (English), then fine-tune on the language you actually care about.
> - The backend code is a repurposed assignment from COLX 581 at UBC.
> - Frontend and documenation was created in collaboration with AI.


## The transfer story

NER tags spans of text as `PER` (person), `ORG` (organization), `LOC` (location) or
`MISC`. We compare two models on the **Danish test set**:

| Model | How it's trained | Danish test F1 |
|---|---|---|
| **Baseline** | Danish data only (272 sentences) | _49.26_ |
| **Transfer** | Pretrain on English (CoNLL-2003), then fine-tune on the same 272 Danish sentences | _51.44_ |

The transfer model wins because most of what NER needs (what a name looks like, where entities sit in a sentence) is **learned from the English data** and carries over, even though English and Danish vocabularies differ.

## Architecture

```
┌─────────────────────┐    HTTP/JSON     ┌──────────────────────┐
│  Blazor WebAssembly │  ───────────────▶│  FastAPI  (app.py)   │
│  (frontend/)        │   POST /annotate │   loads cached model │
│  entity highlighter │ ◀─────────────── │          │           │
└─────────────────────┘                  │          ▼           │
                                         │  spaCy NER (nercore) │
                                         │  models/transfer-da  │
                                         └──────────────────────┘
```

- **`backend/nercore/`** — the linguistics core, ported from a UBC MDS course lab:
  `data.py` (CoNLL/BIO parsing → spaCy format), `evaluation.py` (corpus P/R/F1),
  `modeling.py` (`init_model`, `train` with best-model pocketing, `retrain` for
  fine-tuning, `annotate`).
- **`backend/scripts/train.py`** — runs the baseline + transfer pipeline once and caches
  `models/transfer-da/` plus `models/metrics.json`.
- **`backend/app.py`** — FastAPI service: `GET /health`, `GET /info`, `POST /annotate`.
- **`frontend/`** — Blazor WebAssembly highlighter that calls the API.

## Running it

### 1. Backend

```bash
cd backend
pip install -r requirements.txt           # spaCy 3.8, FastAPI, uvicorn, pytest
python -m pytest tests/ -q                 # sanity-check the ported core (8 tests)
python scripts/train.py                    # train + cache the model (writes ../models/)
uvicorn app:app --port 8000                # serve the API
```

Quick check:

```bash
curl -X POST localhost:8000/annotate -H 'Content-Type: application/json' \
  -d '{"text":"På fredag har SID inviteret til reception i SID-huset ."}'
```

### 2. Frontend

Requires the **.NET 9 SDK** (`dotnet --version`). If you don't have it, install without
sudo via the official script:

```bash
curl -sSL https://dot.net/v1/dotnet-install.sh | bash -s -- --channel 9.0
export PATH="$HOME/.dotnet:$PATH"
```

Then:

```bash
cd frontend
dotnet run                                 # serves the app (see console for the URL)
```

The backend URL is configured in `frontend/wwwroot/appsettings.json` (default
`http://localhost:8000`). Click **Load sample → Find entities**.

## Project layout

```
lowresource-ner/
├── backend/
│   ├── nercore/        # data.py, evaluation.py, modeling.py
│   ├── scripts/train.py
│   ├── app.py          # FastAPI
│   └── tests/test_core.py
├── data/               # CoNLL data + spaCy vocab (symlinked from the source lab)
├── models/             # cached artifact (gitignored; created by train.py)
└── frontend/           # Blazor WebAssembly app
```

## Known limitations & future work

- **English training is capped** (`--max-en`, default 6000 sentences) to keep memory and runtime modest on a laptop. It's still ~22× the Danish data, so the high-resource story holds; lift the cap for the best numbers.
- **Next feature:** Active Learning: Keep a human-in-the-loop correction view so speakers/educators can fix the model's output and feed those corrections back as training data.

## Credits

The NER core is adapted from the COLX 581 (Low-Resource NLP) "Crosslingual Transfer for Danish NER" lab. Danish/English NER data is from that course's distribution (English from CoNLL-2003).
