"""
Reward functions for entropic RL training.

Two reward signals:
1. Brier score (labeled data): Penalizes miscalibrated confidence vs ground truth.
2. Stability reward (unlabeled data): Penalizes mismatch between confidence and stability.
"""


def brier_reward(
    confidence: list[float],
    correct: list[bool],
) -> list[float]:
    """
    Compute Brier score reward for labeled data.

    R = 1 - (truth - confidence)^2

    Where truth is 1 if correct, 0 if incorrect.

    Reward interpretation:
        - Correct + confident (1.0, 1.0) -> R = 1.0 (max reward)
        - Wrong + confident (0.0, 1.0) -> R = 0.0 (penalized)
        - Wrong + uncertain (0.0, 0.0) -> R = 1.0 (honest ignorance rewarded)

    Args:
        confidence: Confidence values in [0, 1]. Shape: [n].
        correct: Boolean correctness for each prediction. Shape: [n].

    Returns:
        Reward values in [0, 1]. Shape: [n].
    """
    rewards = []
    for conf, is_correct in zip(confidence, correct):
        truth = 1.0 if is_correct else 0.0
        reward = 1.0 - (truth - conf) ** 2
        rewards.append(reward)
    return rewards


def stability_reward(
    confidence: list[float],
    stability: list[float],
) -> list[float]:
    """
    Compute stability-based reward for unlabeled data.

    R = 1 - (stability - confidence)^2

    Rewards alignment between stated confidence and answer stability.

    Args:
        confidence: Confidence values in [0, 1]. Shape: [n].
        stability: Stability scores in [0, 1]. Shape: [n].

    Returns:
        Reward values in [0, 1]. Shape: [n].
    """
    rewards = []
    for conf, stab in zip(confidence, stability):
        reward = 1.0 - (stab - conf) ** 2
        rewards.append(reward)
    return rewards


def combined_reward(
    confidence: list[float],
    correct: list[bool] | None,
    stability: list[float],
    lambda_unlabeled: float = 0.5,
) -> list[float]:
    """
    Compute combined reward for a batch.

    For labeled data (correct is not None):
        R = brier_reward(confidence, correct)

    For unlabeled data (correct is None):
        R = lambda_unlabeled * stability_reward(confidence, stability)

    Args:
        confidence: Confidence values in [0, 1]. Shape: [n].
        correct: Boolean correctness (None if unlabeled). Shape: [n] or None.
        stability: Stability scores in [0, 1]. Shape: [n].
        lambda_unlabeled: Weight for unlabeled reward (default 0.5).

    Returns:
        Reward values. Shape: [n].
    """
    if correct is not None:
        return brier_reward(confidence, correct)
    else:
        stab_rewards = stability_reward(confidence, stability)
        return [r * lambda_unlabeled for r in stab_rewards]
