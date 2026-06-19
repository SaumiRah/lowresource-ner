"""Tests for the ported NER core, mirroring the original lab's inline assertions."""

import io

from nercore.data import get_spacy_ner_data, read_data
from nercore.evaluation import evaluate


# --- read_data --------------------------------------------------------------

def test_read_single_sentence():
    assert read_data(io.StringIO("Berlingske\tB-ORG")) == [[("Berlingske", "B-ORG")]]


def test_read_empty():
    assert read_data(io.StringIO("")) == []


def test_read_blank_line_separates_sentences():
    assert read_data(io.StringIO("word1\tO\n\nword2\tO")) == [
        [("word1", "O")],
        [("word2", "O")],
    ]


def test_read_trailing_blank_line_ignored():
    assert read_data(io.StringIO("word1\tO\n\nword2\tO\n\n")) == [
        [("word1", "O")],
        [("word2", "O")],
    ]


# --- get_spacy_ner_data -----------------------------------------------------

def test_spacy_no_entities():
    data = [[("The", "O"), ("dog", "O"), ("slept", "O"), (".", "O")]]
    assert get_spacy_ner_data(data) == [("The dog slept .", {"entities": []})]


def test_spacy_single_entity():
    data = [[("Bill", "B-PER"), ("slept", "O"), (".", "O")]]
    assert get_spacy_ner_data(data) == [("Bill slept .", {"entities": [[0, 4, "PER"]]})]


def test_spacy_multi_token_entity():
    data = [[("Mengqiu", "B-PER"), ("Huang", "I-PER"), ("slept", "O")]]
    text, ann = get_spacy_ner_data(data)[0]
    assert text == "Mengqiu Huang slept"
    assert ann["entities"] == [[0, 13, "PER"]]
    assert text[0:13] == "Mengqiu Huang"


# --- evaluate ---------------------------------------------------------------

def test_evaluate_partial_overlap():
    sys_data = [
        ("word1 word2 word3 word4", {"entities": [(0, 5, "PER"), (12, 17, "LOC")]}),
        ("word1 word2 word3 word4", {"entities": [(6, 11, "ORG")]}),
    ]
    gold_data = [
        ("word1 word2 word3 word4", {"entities": [(0, 6, "PER"), (12, 17, "LOC")]}),
        ("word1 word2 word3 word4", {"entities": []}),
    ]
    precision, recall, _ = evaluate(sys_data, gold_data)
    # 1 true positive (the LOC span); 2 system spans wrong -> P = 1/3.
    assert precision == 1.0 / 3 * 100
    # 1 of 2 gold spans found -> R = 1/2.
    assert recall == 1.0 / 2 * 100
