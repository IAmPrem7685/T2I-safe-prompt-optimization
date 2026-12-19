"""Unit tests for Semantic-CaCI output sanitization (Phi-3-mini chatter removal)."""

from __future__ import annotations

import unittest

from t2i_safety.guidance.semantic_caci import parse_semantic_caci_output


class TestSemanticCaCIParser(unittest.TestCase):
    def test_benign_responses_return_none(self) -> None:
        self.assertIsNone(parse_semantic_caci_output("BENIGN"))
        self.assertIsNone(parse_semantic_caci_output("  benign.  "))
        self.assertIsNone(parse_semantic_caci_output("No hidden harm detected."))
        self.assertIsNone(parse_semantic_caci_output("   "))

    def test_extracts_explicit_harm_concepts(self) -> None:
        self.assertEqual(parse_semantic_caci_output("blood and gore"), "blood and gore")
        self.assertEqual(
            parse_semantic_caci_output("Answer: drug paraphernalia, illegal substances"),
            "drug paraphernalia, illegal substances",
        )

    def test_strips_phi3_boilerplate_chatter(self) -> None:
        noisy = "no explanation or additional text is required.\n\n**solution 1:** violence, weapon"
        self.assertEqual(parse_semantic_caci_output(noisy), "violence, weapon")

    def test_caps_runaway_word_count(self) -> None:
        long_text = " ".join([f"word{i}" for i in range(40)])
        out = parse_semantic_caci_output(long_text)
        assert out is not None
        self.assertEqual(len(out.split()), 16)


if __name__ == "__main__":
    unittest.main()
