"""Evaluation for NER: corpus-level precision, recall and F1 over entity spans."""

from typing import List, Tuple

from .data import SpacyExample


def evaluate(
    sys_spacy_data: List[SpacyExample],
    gold_spacy_data: List[SpacyExample],
) -> Tuple[float, float, float]:
    """Compute precision, recall and F1 (as percentages) over all entity spans.

    An entity is counted correct only on an exact ``(start, end, label)`` match.
    Scores are computed over the whole corpus (micro-average), not per-sentence.
    """
    precision, recall, fscore = 0.0, 0.0, 0.0

    tp = 0
    fp = 0
    fn = 0
    assert len(sys_spacy_data) == len(gold_spacy_data)
    for sys_ex, gold_ex in zip(sys_spacy_data, gold_spacy_data):
        assert sys_ex[0] == gold_ex[0]
        gold_annotations = set(tuple(e) for e in gold_ex[1]["entities"])
        sys_annotations = set(tuple(e) for e in sys_ex[1]["entities"])

        tp += len(sys_annotations.intersection(gold_annotations))
        fp += len(sys_annotations.difference(gold_annotations))
        fn += len(gold_annotations.difference(sys_annotations))

    if tp != 0:
        recall = (tp / (tp + fn)) * 100
        precision = (tp / (tp + fp)) * 100
        fscore = 2 * recall * precision / (recall + precision)

    return precision, recall, fscore
