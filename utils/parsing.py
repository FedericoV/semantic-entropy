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
    match = re.search(r"<reasoning>(.*?)</reasoning>", text, re.DOTALL | re.IGNORECASE)
    if match:
        reasoning = match.group(1).strip()
    else:
        # Try without opening tag
        match = re.search(r"^[\s]*reasoning\n(.*?)(?:</reasoning>|<answer>)", text, re.DOTALL | re.IGNORECASE)
        if match:
            reasoning = match.group(1).strip()
        else:
            # Try grabbing text before <answer>
            match = re.search(r"^(.*?)<answer>", text, re.DOTALL | re.IGNORECASE)
            if match and len(match.group(1).strip()) > 20:
                reasoning = match.group(1).strip()
            else:
                parse_errors.append("missing_reasoning")

    # Extract answer
    answer = None
    match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
    if match:
        answer = match.group(1).strip()
    else:
        parse_errors.append("missing_answer")

    # Extract confidence
    confidence = None
    match = re.search(r"<confidence>\s*(\d+)\s*</confidence>", text, re.IGNORECASE)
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
    Standard normalization (lower, remove punctuation/articles, fix whitespace).
    """
    import string

    if not answer:
        return ""

    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(answer))))


def check_answer_correct(parsed_answer: str | None, aliases: list[str]) -> bool:
    """
    Check if parsed answer matches any acceptable alias.
    Uses normalized word-level matching to avoid false positives (e.g. "cat" in "caterpillar").
    """
    if parsed_answer is None:
        return False
    normalized = normalize_answer(parsed_answer)
    if not normalized:
        return False

    norm_words = normalized.split()

    for alias in aliases:
        alias_norm = normalize_answer(alias)
        
        # Exact match
        if normalized == alias_norm:
            return True
            
        alias_words = alias_norm.split()
        
        # Check if alias is in answer (verbose answer)
        # e.g. Answer="The answer is Barack Obama", Alias="Barack Obama"
        if _is_subsequence(alias_words, norm_words):
            return True
            
        # Check if answer is in alias (partial answer)
        # e.g. Answer="Obama", Alias="Barack Obama"
        if _is_subsequence(norm_words, alias_words):
            return True
            
    return False


def _is_subsequence(small: list[str], large: list[str]) -> bool:
    """Check if 'small' list of words appears contiguously in 'large'."""
    len_s = len(small)
    len_l = len(large)
    if len_s == 0 or len_s > len_l:
        return False
    
    for i in range(len_l - len_s + 1):
        if large[i : i + len_s] == small:
            return True
    return False
