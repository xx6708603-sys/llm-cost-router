import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_cost_router import (
    estimate_messages_tokens,
    estimate_tokens,
    estimate_tokens_detailed,
)


class TestTokenEstimation(unittest.TestCase):
    def test_empty_text_is_zero(self) -> None:
        self.assertEqual(estimate_tokens(""), 0)

    def test_non_empty_text_at_least_one(self) -> None:
        self.assertEqual(estimate_tokens("a"), 1)
        self.assertEqual(estimate_tokens("好"), 1)

    def test_english_estimate_within_character_bounds(self) -> None:
        text = "The quick brown fox jumps over the lazy dog near the river bank."
        tokens = estimate_tokens(text)
        # ~4 chars/token: the estimate must stay between len/5 and len/3
        # and never exceed the character count.
        self.assertGreaterEqual(tokens, len(text) / 5)
        self.assertLessEqual(tokens, len(text) / 3)
        self.assertLessEqual(tokens, len(text))

    def test_cjk_estimate_within_character_bounds(self) -> None:
        text = "机器学习模型需要根据任务复杂度和预算选择最合适的推理服务"
        tokens = estimate_tokens(text)
        # ~1.5 chars/token: between len/2 and len.
        self.assertGreaterEqual(tokens, len(text) / 2)
        self.assertLessEqual(tokens, len(text))

    def test_mixed_text_estimate_within_bounds(self) -> None:
        text = "请 summarize 这份 quarterly report，并 list 三个 key risks。"
        tokens = estimate_tokens(text)
        self.assertGreater(tokens, 0)
        self.assertLessEqual(tokens, len(text))
        self.assertGreaterEqual(tokens, len(text) / 4)

    def test_cjk_costs_more_per_char_than_english(self) -> None:
        cjk = estimate_tokens("字" * 100)
        english = estimate_tokens("a" * 100)
        self.assertGreater(cjk, english)
        self.assertEqual(english, 25)
        self.assertEqual(cjk, 67)

    def test_longer_text_never_estimates_fewer_tokens(self) -> None:
        short = "Hello world, this is a short sentence."
        longer = short + " And here is quite a bit more text to estimate."
        self.assertGreaterEqual(estimate_tokens(longer), estimate_tokens(short))

    def test_detailed_breakdown_adds_up(self) -> None:
        text = "你好 world 世界"
        estimate = estimate_tokens_detailed(text)
        self.assertEqual(estimate.char_count, len(text))
        self.assertEqual(estimate.cjk_chars, 4)
        self.assertEqual(estimate.other_chars, len(text) - 4)
        self.assertEqual(estimate.total_tokens, estimate_tokens(text))

    def test_messages_sum_individual_estimates(self) -> None:
        messages = ["First message here.", "第二条消息在这里。", ""]
        expected = sum(estimate_tokens(message) for message in messages)
        self.assertEqual(estimate_messages_tokens(messages), expected)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            estimate_tokens(42)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
