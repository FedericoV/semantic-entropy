"""
Parse structured LLM responses.

Extracts reasoning, answer, and confidence from XML-formatted responses.
"""

import re
from dataclasses import dataclass


@dataclass
class ParsedResponse:
    """Parsed components of a structured response."""

    reasoning: str | None
    answer: str | None
    confidence: int | None  # 0-100
    parse_errors: list[str]

    @property
    def is_valid(self) -> bool:
        """Response has answer and confidence (reasoning optional)."""
        return self.answer is not None and self.confidence is not None


def parse_response(text: str) -> ParsedResponse:
    """
    Parse structured response, being lenient about format variations.

    Expected format:
        <reasoning>...</reasoning>
        <answer>...</answer>
        <confidence>0-100</confidence>

    Returns ParsedResponse with extracted fields and any parse errors.
    """
    parse_errors = []

    # Extract reasoning - lenient
    reasoning = None
    match = re.search(r"<reasoning>(.*?)</reasoning>", text, re.DOTALL)
    if match:
        reasoning = match.group(1).strip()
    else:
        # Try without opening tag
        match = re.search(r"^[\s]*reasoning\n(.*?)(?:</reasoning>|<answer>)", text, re.DOTALL)
        if match:
            reasoning = match.group(1).strip()
        else:
            # Try grabbing text before <answer>
            match = re.search(r"^(.*?)<answer>", text, re.DOTALL)
            if match and len(match.group(1).strip()) > 20:
                reasoning = match.group(1).strip()
            else:
                parse_errors.append("missing_reasoning")

    # Extract answer
    answer = None
    match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if match:
        answer = match.group(1).strip()
    else:
        parse_errors.append("missing_answer")

    # Extract confidence
    confidence = None
    match = re.search(r"<confidence>\s*(\d+)\s*</confidence>", text)
    if match:
        confidence = max(0, min(100, int(match.group(1))))
    else:
        parse_errors.append("missing_confidence")

    return ParsedResponse(
        reasoning=reasoning,
        answer=answer,
        confidence=confidence,
        parse_errors=parse_errors,
    )


def normalize_answer(answer: str | None) -> str:
    """
    Normalize answer for comparison.

    Lowercases, strips whitespace, removes common articles.
    """
    if answer is None:
        return ""
    normalized = answer.lower().strip()
    for prefix in ["the ", "a ", "an "]:
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix) :]
    return normalized


def check_answer_correct(parsed_answer: str | None, aliases: list[str]) -> bool:
    """
    Check if parsed answer matches any acceptable alias.

    Uses substring matching in both directions for flexibility.
    """
    if parsed_answer is None:
        return False
    normalized = normalize_answer(parsed_answer)
    if not normalized:
        return False

    for alias in aliases:
        alias_norm = normalize_answer(alias)
        if normalized == alias_norm:
            return True
        if alias_norm in normalized or normalized in alias_norm:
            return True
    return False
