"""Character-level token estimation for mixed Chinese/English text.

This is a heuristic *estimate*, not a tokenizer. It exists so routing
and budgeting can happen before a request is sent, without shipping a
model-specific tokenizer. Do not use it for billing: always reconcile
against the token counts your provider reports.

Heuristic:
    - CJK characters (Han, kana, Hangul) count as ~0.67 tokens each,
      i.e. roughly 1.5 characters per token.
    - All other characters (Latin letters, digits, punctuation,
      whitespace) count as ~0.25 tokens each, i.e. roughly
      4 characters per token, the usual English rule of thumb.

The result is rounded up and is at least 1 for non-empty text, and it
never exceeds the character count of the input.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

_CJK_RANGES = (
    (0x3400, 0x4DBF),  # CJK Extension A
    (0x4E00, 0x9FFF),  # CJK Unified Ideographs
    (0xF900, 0xFAFF),  # CJK Compatibility Ideographs
    (0x3040, 0x30FF),  # Hiragana + Katakana
    (0xAC00, 0xD7AF),  # Hangul Syllables
)

CJK_TOKENS_PER_CHAR = 0.67
OTHER_TOKENS_PER_CHAR = 0.25


def _is_cjk(char: str) -> bool:
    code = ord(char)
    return any(low <= code <= high for low, high in _CJK_RANGES)


@dataclass(frozen=True)
class TokenEstimate:
    """Breakdown behind an :func:`estimate_tokens` result."""

    total_tokens: int
    char_count: int
    cjk_chars: int
    other_chars: int


def estimate_tokens_detailed(text: str) -> TokenEstimate:
    """Estimate tokens for ``text`` and return the character breakdown."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    cjk_chars = sum(1 for char in text if _is_cjk(char))
    other_chars = len(text) - cjk_chars
    if not text:
        return TokenEstimate(0, 0, 0, 0)
    raw = cjk_chars * CJK_TOKENS_PER_CHAR + other_chars * OTHER_TOKENS_PER_CHAR
    total = min(len(text), max(1, math.ceil(raw)))
    return TokenEstimate(
        total_tokens=total,
        char_count=len(text),
        cjk_chars=cjk_chars,
        other_chars=other_chars,
    )


def estimate_tokens(text: str) -> int:
    """Return an estimated token count for ``text``.

    Estimate only -- see the module docstring. Empty text estimates
    to 0; any non-empty text estimates to at least 1.
    """
    return estimate_tokens_detailed(text).total_tokens


def estimate_messages_tokens(messages: list[str]) -> int:
    """Estimate the combined tokens of several message strings."""
    return sum(estimate_tokens(message) for message in messages)
