"""nercore: cross-lingual NER pipeline (data handling, evaluation, modeling).

Ported and cleaned up from the COLX 581 "Crosslingual Transfer for Danish NER" lab.
"""

from .data import read_data, get_entity, get_spacy_ner_data
from .evaluation import evaluate
from .modeling import init_model, annotate, train, retrain

__all__ = [
    "read_data",
    "get_entity",
    "get_spacy_ner_data",
    "evaluate",
    "init_model",
    "annotate",
    "train",
    "retrain",
]
