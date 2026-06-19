"""Data handling for NER: read CoNLL/BIO files and convert to spaCy format.

The on-disk format is two tab-separated columns (token, BIO tag) with blank lines
separating sentences. Entity types: LOC, MISC, ORG, PER.
"""

from typing import Dict, List, Tuple

Sentence = List[Tuple[str, str]]
SpacyExample = Tuple[str, Dict[str, list]]


def read_data(file) -> List[Sentence]:
    """Read a CoNLL/BIO file-like object into a list of sentences.

    Each sentence is a list of ``(token, bio_tag)`` pairs, e.g.
    ``("Jyllands-Posten", "B-ORG")``. Blank lines separate sentences.
    """
    data: List[Sentence] = [[]]
    for line in file:
        try:
            word, tag = line.strip().split("\t")
            data[-1].append((word, tag))
        except ValueError:
            # Blank line (or malformed) -> sentence boundary.
            data.append([])
    return [s for s in data if s != []]


def get_entity(tag: str) -> str:
    """Strip the BIO prefix from a tag, e.g. ``B-ORG`` -> ``ORG``."""
    return tag[2:]


def get_spacy_ner_data(data: List[Sentence]) -> List[SpacyExample]:
    """Convert BIO-tagged sentences into spaCy NER training format.

    Each example is ``(sentence_text, {"entities": [[start, end, label], ...]})``
    where start/end are character offsets into the space-joined sentence.
    """
    result: List[SpacyExample] = []
    for s in data:
        sentence = ""
        entities: List[list] = []
        index = 0
        for i, (token, tag) in enumerate(s):
            # Close the previous entity when a new B- or O tag begins.
            if tag[0] in ["B", "O"] and entities != [] and entities[-1][1] == -1:
                entities[-1][1] = index
            if i > 0:
                sentence += " "
                index += 1
            if tag[0] == "B":
                entities.append([index, -1, get_entity(tag)])
            sentence += token
            index += len(token)
        # Close any entity that runs to the end of the sentence.
        if entities != [] and entities[-1][1] == -1:
            entities[-1][1] = index
        result.append((sentence, {"entities": entities}))
    return result
