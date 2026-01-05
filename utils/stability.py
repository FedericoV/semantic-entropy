"""
Stability (semantic entropy) computation.

Measures consistency of answers across rollouts as a proxy for uncertainty.
"""

import math
from collections import defaultdict

from utils.parsing import normalize_answer


def compute_entropy(counts: dict[str, int]) -> float:
    """
    Compute Shannon entropy from count dict.

    Args:
        counts: Dict mapping values to their counts.

    Returns:
        Shannon entropy in nats.
    """
    total = sum(counts.values())
    if total == 0:
        return 0.0

    entropy = 0.0
    for count in counts.values():
        if count > 0:
            p = count / total
            entropy -= p * math.log(p)
    return entropy


def compute_stability(answers: list[str | None]) -> float:
    """
    Compute stability score from a list of answers.

    Stability = 1 - normalized_entropy.
    High stability (near 1) means consistent answers.
    Low stability (near 0) means high disagreement.

    Args:
        answers: List of answer strings (can include None for parse failures).

    Returns:
        Stability score in [0, 1].
    """
    # Count normalized answers, excluding None
    answer_counts: dict[str, int] = defaultdict(int)
    valid_count = 0

    for ans in answers:
        if ans is not None:
            normalized = normalize_answer(ans)
            if normalized:
                answer_counts[normalized] += 1
                valid_count += 1

    if valid_count == 0:
        return 0.0

    H = compute_entropy(answer_counts)
    H_max = math.log(valid_count) if valid_count > 1 else 1.0

    return 1.0 - (H / H_max) if H_max > 0 else 1.0


def compute_stability_batch(
    answers_batch: list[list[str | None]],
) -> list[float]:
    """
    Compute stability scores for a batch of questions.

    Args:
        answers_batch: List of answer lists, one per question.
            Shape: [n_questions][n_rollouts]

    Returns:
        List of stability scores, one per question.
    """
    return [compute_stability(answers) for answers in answers_batch]
