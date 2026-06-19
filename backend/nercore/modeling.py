"""Modeling for NER: initialize, train (with pocketing), fine-tune and annotate.

The headline technique is cross-lingual transfer: train a model on high-resource
English NER, then fine-tune (``retrain``) on low-resource Danish.

Note on embeddings: the lab shipped a spaCy vocab (key2row/strings.json/lexemes.bin)
but *without* the actual vector matrix, so ``use_vectors=True`` loads an empty
(0, 0) vector table under spaCy 3.x and provides no benefit. It is kept as an opt-in
flag for completeness; the transfer effect here comes from fine-tuning model weights.
"""

from copy import deepcopy
from pathlib import Path
from random import seed, shuffle
from typing import List, Optional, Tuple

import numpy as np
import spacy
from spacy.training import Example
from spacy.util import compounding, minibatch

from .data import SpacyExample
from .evaluation import evaluate

# Directory holding the bundled spaCy vocab (used only when use_vectors=True).
VOCAB_DIR = Path(__file__).resolve().parents[2] / "data"


def _set_seeds() -> None:
    seed(0)
    np.random.seed(0)
    spacy.util.fix_random_seed(0)


def init_model(
    spacy_train_data: List[SpacyExample],
    language: str,
    use_vectors: bool = False,
):
    """Create a blank spaCy pipeline with an NER component and registered labels.

    Returns ``(model, optimizer)``. Set ``use_vectors=True`` to attempt loading the
    bundled bilingual embeddings (see module docstring for the caveat).
    """
    model = spacy.blank(language)
    _set_seeds()

    if use_vectors:
        model.vocab.from_disk(str(VOCAB_DIR))
        ner = model.add_pipe(
            "ner",
            config={"model": {"tok2vec": {"pretrained_vectors": True}}},
            last=True,
        )
    else:
        ner = model.add_pipe("ner", last=True)

    for _sent, annotations in spacy_train_data:
        for ent in annotations.get("entities"):
            ner.add_label(ent[2])

    # Train only the NER component.
    pipe_exceptions = ["ner"]
    other_pipes = [p for p in model.pipe_names if p not in pipe_exceptions]
    model.disable_pipes(*other_pipes)
    optimizer = model.begin_training()
    return model, optimizer


def annotate(spacy_data: List[SpacyExample], model) -> List[SpacyExample]:
    """Run ``model`` over each sentence and return predictions in spaCy format."""
    result: List[SpacyExample] = []
    for sentence, _ in spacy_data:
        result.append((sentence, {"entities": []}))
        doc = model(sentence)
        for entity in doc.ents:
            result[-1][1]["entities"].append(
                (entity.start_char, entity.end_char, entity.label_)
            )
    return result


def _run_epochs(model, spacy_train_data, spacy_dev_data, epochs, batcher, drop, pocket=True):
    """Shared training loop.

    With ``pocket=True`` (default) the best model on dev F1 is kept (via deepcopy).
    With ``pocket=False`` no copies are made and the final model is returned -- use
    this for the high-resource pretrain step where per-epoch deepcopies are costly.
    """
    spacy_train_data = deepcopy(spacy_train_data)
    best_f = 0.0
    best_model = model
    for itn in range(epochs):
        losses: dict = {}
        shuffle(spacy_train_data)
        for batch in minibatch(spacy_train_data, size=batcher):
            texts, annotations = zip(*batch)
            examples = [
                Example.from_dict(model.make_doc(texts[j]), annotations[j])
                for j in range(len(texts))
            ]
            model.update(examples, losses=losses, drop=drop)

        dev_sys = annotate(spacy_dev_data, model)
        p, r, f = evaluate(dev_sys, spacy_dev_data)
        print(
            "Epoch %2u | loss %.4f | P %.2f%% R %.2f%% F1 %.2f%%"
            % (itn + 1, losses.get("ner", 0.0), p, r, f)
        )
        if pocket and f > best_f:
            print("  new best (F1 %.2f%%) -> pocketed" % f)
            best_f = f
            best_model = deepcopy(model)
    return best_model if pocket else model


def train(
    spacy_train_data: List[SpacyExample],
    spacy_dev_data: List[SpacyExample],
    epochs: int,
    language: str,
    use_vectors: bool = False,
    pocket: bool = True,
):
    """Train an NER model from scratch, returning the best model on dev F1.

    Set ``pocket=False`` for memory-frugal high-resource pretraining (keeps the
    final model instead of deepcopying the best one each epoch).
    """
    model, _ = init_model(spacy_train_data, language, use_vectors=use_vectors)
    return _run_epochs(
        model, spacy_train_data, spacy_dev_data, epochs,
        batcher=5, drop=0.1, pocket=pocket,
    )


def retrain(
    spacy_train_data: List[SpacyExample],
    spacy_dev_data: List[SpacyExample],
    epochs: int,
    model,
):
    """Fine-tune an already-trained model on new (low-resource) data."""
    model = deepcopy(model)
    return _run_epochs(
        model, spacy_train_data, spacy_dev_data, epochs,
        batcher=compounding(5.0, 32.0, 1.001), drop=0.0,
    )
