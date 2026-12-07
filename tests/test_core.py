import unittest

from core import (
    is_high_confidence_contradiction,
    select_candidate_pairs,
    split_sentences,
)


class TextProcessingTests(unittest.TestCase):
    def test_splits_sentences_and_ignores_empty_lines(self) -> None:
        self.assertEqual(
            split_sentences("Primera frase. Segunda frase!\n\nTercera frase"),
            ["Primera frase.", "Segunda frase!", "Tercera frase"],
        )

    def test_selects_related_policy_sentences(self) -> None:
        pairs = select_candidate_pairs(
            ["Solicitudes de vacaciones: 5 días corridos de anticipación."],
            ["Solicitudes de vacaciones: 10 días corridos de anticipación."],
        )

        self.assertEqual(len(pairs), 1)
        self.assertGreater(pairs[0].lexical_overlap, 0.5)

    def test_ignores_unrelated_sentences(self) -> None:
        pairs = select_candidate_pairs(
            ["La oficina abre los martes."],
            ["El seguro médico cubre medicamentos."],
        )

        self.assertEqual(pairs, [])

    def test_only_shows_contradictions_above_ninety_seven_percent(self) -> None:
        self.assertTrue(is_high_confidence_contradiction("contradiction", 0.98))
        self.assertFalse(is_high_confidence_contradiction("contradiction", 0.97))
        self.assertFalse(is_high_confidence_contradiction("entailment", 0.99))
        self.assertFalse(is_high_confidence_contradiction("neutral", 0.99))


if __name__ == "__main__":
    unittest.main()
