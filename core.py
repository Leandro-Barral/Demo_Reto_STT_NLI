import re
from dataclasses import dataclass


_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?;])\s+|\n+")
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_STOPWORDS = {
    "a",
    "al",
    "con",
    "de",
    "del",
    "el",
    "en",
    "es",
    "la",
    "las",
    "los",
    "o",
    "para",
    "por",
    "se",
    "un",
    "una",
    "y",
}


@dataclass(frozen=True)
class CandidatePair:
    new_sentence: str
    reference_sentence: str
    lexical_overlap: float


def split_sentences(text: str) -> list[str]:
    """Split text into non-empty sentences."""
    return [part.strip() for part in _SENTENCE_BOUNDARY.split(text) if part.strip()]


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in _WORD.findall(text.lower())
        if token not in _STOPWORDS
    }


def select_candidate_pairs(
    new_sentences: list[str],
    reference_sentences: list[str],
    *,
    top_k: int = 2,
    minimum_overlap: float = 0.08,
) -> list[CandidatePair]:
    """Select likely sentence pairs with a small lexical retrieval step."""
    candidates: list[CandidatePair] = []

    for new_sentence in new_sentences:
        new_tokens = _tokens(new_sentence)
        if not new_tokens:
            continue

        ranked: list[CandidatePair] = []
        for reference_sentence in reference_sentences:
            reference_tokens = _tokens(reference_sentence)
            union = new_tokens | reference_tokens
            if not union:
                continue
            overlap = len(new_tokens & reference_tokens) / len(union)
            if overlap >= minimum_overlap:
                ranked.append(
                    CandidatePair(
                        new_sentence=new_sentence,
                        reference_sentence=reference_sentence,
                        lexical_overlap=overlap,
                    )
                )

        candidates.extend(
            sorted(ranked, key=lambda pair: pair.lexical_overlap, reverse=True)[
                :top_k
            ]
        )

    return candidates


def is_high_confidence_contradiction(relation: str, confidence: float) -> bool:
    """Return whether an NLI result meets the demo's display threshold."""
    return relation == "contradiction" and confidence > 0.97
