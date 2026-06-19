"""Train the cross-lingual NER models and cache the transfer model to disk.

Pipeline:
  1. Baseline: train an NER model on Danish only -> evaluate on Danish test.
  2. Transfer: train on (large) English NER, fine-tune on Danish -> evaluate on Danish test.
  3. Save the transfer model to ``models/transfer-da`` and write ``models/metrics.json``.

Run once; the API loads the cached artifact at startup.

    python scripts/train.py [--epochs-en 5] [--epochs-da 10] [--use-vectors]
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# Allow running as `python scripts/train.py` from the backend dir.
BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from nercore import (  # noqa: E402
    annotate,
    evaluate,
    get_spacy_ner_data,
    read_data,
    retrain,
    train,
)

REPO_ROOT = BACKEND_DIR.parent
DATA_DIR = REPO_ROOT / "data"
MODELS_DIR = REPO_ROOT / "models"


def load(name):
    with open(DATA_DIR / name, encoding="utf-8") as f:
        return get_spacy_ner_data(read_data(f))


def score(model, gold, label):
    p, r, f = evaluate(annotate(gold, model), gold)
    print("\n=== %s on Danish test: P %.2f%% R %.2f%% F1 %.2f%% ===\n" % (label, p, r, f))
    return {"precision": round(p, 2), "recall": round(r, 2), "f1": round(f, 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs-en", type=int, default=5)
    ap.add_argument("--epochs-da", type=int, default=10)
    ap.add_argument("--max-en", type=int, default=6000,
                    help="Cap English training sentences (memory/time). 0 = use all.")
    ap.add_argument("--use-vectors", action="store_true",
                    help="Attempt to load bundled embeddings (see modeling.py caveat).")
    args = ap.parse_args()

    print("Loading data...")
    da_train = load("danish-train.conll")
    da_dev = load("danish-dev.conll")
    da_test = load("danish-test.conll")
    en_train = load("english-train.conll")
    en_dev = load("english-dev.conll")
    entity_types = sorted({e[2] for _s, a in da_train for e in a["entities"]})
    print(f"Danish train/dev/test = {len(da_train)}/{len(da_dev)}/{len(da_test)} sentences; "
          f"English train = {len(en_train)}; entity types = {entity_types}")

    print("\n--- [1/2] Baseline: Danish-only ---")
    baseline_model = train(da_train, da_dev, args.epochs_da, "da", use_vectors=args.use_vectors)
    baseline_metrics = score(baseline_model, da_test, "Baseline (Danish-only)")
    del baseline_model  # free memory before the heavier English pretrain

    if args.max_en and len(en_train) > args.max_en:
        en_train = en_train[: args.max_en]
        print(f"(capped English train to {len(en_train)} sentences)")
    # Evaluate the high-resource model on a dev slice to keep memory/time modest.
    en_dev_eval = en_dev[:500]

    print("\n--- [2/2] Transfer: English pretrain -> Danish fine-tune ---")
    english_model = train(en_train, en_dev_eval, args.epochs_en, "en",
                          use_vectors=args.use_vectors, pocket=False)
    transfer_model = retrain(da_train, da_dev, args.epochs_da, english_model)
    del english_model
    transfer_metrics = score(transfer_model, da_test, "Transfer (EN->DA)")

    MODELS_DIR.mkdir(exist_ok=True)
    out = MODELS_DIR / "transfer-da"
    transfer_model.to_disk(out)
    print(f"Saved transfer model -> {out}")

    metrics = {
        "baseline": baseline_metrics,
        "transfer": transfer_metrics,
        "entity_types": entity_types,
        "epochs_en": args.epochs_en,
        "epochs_da": args.epochs_da,
        "use_vectors": args.use_vectors,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Wrote metrics -> {MODELS_DIR / 'metrics.json'}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
