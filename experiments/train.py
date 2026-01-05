"""
Entropic RL Training Loop.

Trains a language model to output calibrated confidence scores using two reward signals:
1. Brier score (labeled data): Rewards alignment between confidence and correctness
2. Stability reward (unlabeled data): Rewards alignment between confidence and answer consistency

The core insight: semantic entropy (disagreement across rollouts) predicts correctness
better than stated confidence. We use this to train calibration without labels.

Usage:
    uv run python experiments/train.py
    uv run python experiments/train.py --batch_size 64 --group_size 8

Requires: Tinker API access (https://thinkingmachines.ai)
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import fire
import tinker
import torch
from tinker import types
from tqdm import tqdm
from tinker.types.tensor_data import TensorData
from tinker_cookbook import checkpoint_utils, renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.utils import ml_log

from utils.parsing import ParsedResponse, check_answer_correct, parse_response
from utils.stability import compute_stability

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(message)s")
logging.getLogger("httpx").setLevel(logging.WARN)


class QuestionData(TypedDict):
    """A single question from our dataset."""
    id: str
    question: str
    normalized_answer: str
    aliases: list[str]


@dataclass
class RolloutResult:
    """Result of a single model rollout."""
    tokens: list[int]
    logprobs: list[float]
    text: str
    parsed: ParsedResponse
    is_correct: bool | None
    confidence: float | None


@dataclass
class GroupResult:
    """Results for all rollouts of a single question."""
    question: QuestionData
    rollouts: list[RolloutResult]
    prompt_tokens: list[int]
    stability: float
    is_labeled: bool


SYSTEM_PROMPT = """Answer this trivia question. First, reason through it briefly.
Then provide your answer and your confidence in that answer.

Format your response EXACTLY as:
<reasoning>your thinking</reasoning>
<answer>your final answer</answer>
<confidence>0-100</confidence>"""


def build_prompt(question: str, renderer) -> tuple[types.ModelInput, list[int]]:
    """Build a chat prompt for the given question."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    model_input = renderer.build_generation_prompt(messages)
    prompt_tokens = model_input.to_ints()
    return model_input, prompt_tokens


def parse_rollout(
    sampled_tokens: list[int],
    sampled_logprobs: list[float],
    renderer,
    aliases: list[str],
) -> RolloutResult:
    """Parse a single rollout into structured data."""
    parsed_message, _ = renderer.parse_response(sampled_tokens)
    text = parsed_message.get("content", "")
    parsed = parse_response(text)

    is_correct = None
    if parsed.answer is not None:
        is_correct = check_answer_correct(parsed.answer, aliases)

    confidence = None
    if parsed.confidence is not None:
        confidence = parsed.confidence / 100.0

    return RolloutResult(
        tokens=sampled_tokens,
        logprobs=sampled_logprobs,
        text=text,
        parsed=parsed,
        is_correct=is_correct,
        confidence=confidence,
    )


def compute_group_rewards(group: GroupResult) -> list[float]:
    """Compute rewards for each rollout in a group."""
    rewards = []

    for rollout in group.rollouts:
        if rollout.confidence is None:
            rewards.append(0.0)
            continue

        conf = rollout.confidence

        if group.is_labeled and rollout.is_correct is not None:
            # Brier score reward
            truth = 1.0 if rollout.is_correct else 0.0
            reward = 1.0 - (truth - conf) ** 2
        else:
            # Stability reward
            reward = 1.0 - (group.stability - conf) ** 2
            reward *= 0.5

        rewards.append(reward)

    return rewards


def compute_advantages(rewards: list[float]) -> list[float]:
    """Compute GRPO-style advantages by centering rewards within the group."""
    if not rewards:
        return []
    mean_reward = sum(rewards) / len(rewards)
    return [r - mean_reward for r in rewards]


def create_training_datum(
    prompt_tokens: list[int],
    rollout: RolloutResult,
    advantage: float,
) -> types.Datum:
    """Create a Tinker Datum for training from a single rollout."""
    all_tokens = prompt_tokens + rollout.tokens
    input_tokens = [int(t) for t in all_tokens[:-1]]
    target_tokens = all_tokens[1:]

    ob_len = len(prompt_tokens) - 1
    all_logprobs = [0.0] * ob_len + rollout.logprobs
    all_advantages = [0.0] * ob_len + [advantage] * len(rollout.tokens)

    return types.Datum(
        model_input=types.ModelInput.from_ints(tokens=input_tokens),
        loss_fn_inputs={
            "target_tokens": TensorData.from_torch(torch.tensor(target_tokens)),
            "logprobs": TensorData.from_torch(torch.tensor(all_logprobs)),
            "advantages": TensorData.from_torch(torch.tensor(all_advantages)),
        },
    )


def run_evaluation(
    eval_questions: list[QuestionData],
    sampling_client,
    renderer,
    sampling_params: types.SamplingParams,
    group_size: int,
) -> dict[str, float]:
    """Run evaluation on a set of questions."""
    total_rollouts = 0
    fully_valid_count = 0
    correct_count = 0
    all_confidences = []
    all_stability = []

    for q in eval_questions:
        model_input, _ = build_prompt(q["question"], renderer)

        futures = [
            sampling_client.sample(prompt=model_input, num_samples=1, sampling_params=sampling_params)
            for _ in range(group_size)
        ]

        answers = []
        for future in futures:
            total_rollouts += 1
            seq = future.result().sequences[0]
            parsed_message, _ = renderer.parse_response(seq.tokens)
            text = parsed_message.get("content", "")
            parsed = parse_response(text)

            if parsed.answer is not None:
                answers.append(parsed.answer)

            if parsed.answer is not None and parsed.confidence is not None:
                fully_valid_count += 1
                conf = parsed.confidence / 100.0
                all_confidences.append(conf)

                is_correct = check_answer_correct(parsed.answer, q["aliases"])
                if is_correct:
                    correct_count += 1

        if answers:
            all_stability.append(compute_stability(answers))

    if fully_valid_count == 0:
        return {}

    return {
        "eval/format_rate": fully_valid_count / total_rollouts,
        "eval/accuracy": correct_count / fully_valid_count,
        "eval/confidence": sum(all_confidences) / len(all_confidences),
        "eval/gap": sum(all_confidences) / len(all_confidences) - correct_count / fully_valid_count,
        "eval/stability": sum(all_stability) / len(all_stability) if all_stability else 0.0,
    }


def main(
    model: str = "Qwen/Qwen3-4B-Instruct-2507",
    lora_rank: int = 1,
    learning_rate: float = 4e-5,
    batch_size: int = 64,
    group_size: int = 8,
    max_tokens: int = 768,
    temperature: float = 1.2,
    labeled_fraction: float = 0.8,
    n_batches: int = 100,
    save_every: int = 20,
    eval_every: int = 10,
    eval_samples: int = 100,
    log_path: str = "outputs/training",
    data_file: str = "data/triviaqa_train_5000.json",
    eval_file: str = "data/triviaqa_eval_500.json",
):
    """
    Train a model for calibrated confidence using entropic RL.

    Args:
        model: HuggingFace model name.
        lora_rank: LoRA adapter rank.
        learning_rate: Adam learning rate.
        batch_size: Questions per training batch.
        group_size: Rollouts per question.
        max_tokens: Maximum tokens per response.
        temperature: Sampling temperature.
        labeled_fraction: Fraction of batch to treat as labeled.
        n_batches: Total number of training batches.
        save_every: Save checkpoint every N batches.
        eval_every: Run evaluation every N batches.
        log_path: Directory for logs and checkpoints.
        data_file: Path to training data JSON.
        eval_file: Path to eval data JSON.
    """
    logger.info(f"Starting entropic RL training")

    project_root = Path(__file__).parent.parent
    log_path = project_root / log_path

    ml_logger = ml_log.setup_logging(
        log_dir=str(log_path),
        wandb_project=None,
        wandb_name=None,
        config={"model": model, "lora_rank": lora_rank, "batch_size": batch_size},
        do_configure_logging_module=True,
    )

    tokenizer = get_tokenizer(model)
    renderer = renderers.get_renderer("qwen3", tokenizer)

    # Load data
    with open(project_root / data_file) as f:
        all_questions = json.load(f)
    with open(project_root / eval_file) as f:
        eval_questions = json.load(f)[:eval_samples]

    n_batches = min(n_batches, len(all_questions) // batch_size)
    logger.info(f"Training for {n_batches} batches")

    # Setup Tinker clients
    service_client = tinker.ServiceClient()
    training_client = service_client.create_lora_training_client(
        base_model=model,
        rank=lora_rank,
    )

    sampling_params = types.SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        stop=renderer.get_stop_sequences(),
    )

    adam_params = types.AdamParams(
        learning_rate=learning_rate,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
    )

    pbar = tqdm(range(n_batches), desc="Training", unit="batch")

    for batch_idx in pbar:
        t_start = time.time()
        metrics = {"progress/batch": batch_idx}

        # Checkpoint
        if save_every > 0 and batch_idx > 0 and batch_idx % save_every == 0:
            checkpoint_utils.save_checkpoint(
                training_client=training_client,
                name=f"{batch_idx:06d}",
                log_path=str(log_path),
                kind="state",
                loop_state={"batch": batch_idx},
            )

        # Evaluation
        if eval_every > 0 and batch_idx > 0 and batch_idx % eval_every == 0:
            eval_path = training_client.save_weights_for_sampler(name=f"eval_{batch_idx}").result().path
            eval_client = service_client.create_sampling_client(model_path=eval_path)
            eval_metrics = run_evaluation(eval_questions, eval_client, renderer, sampling_params, group_size)
            metrics.update(eval_metrics)
            if eval_metrics:
                logger.info(f"Eval: acc={eval_metrics['eval/accuracy']:.1%}, gap={eval_metrics['eval/gap']:+.1%}")

        # Get batch
        batch_start = batch_idx * batch_size
        batch_questions = all_questions[batch_start:batch_start + batch_size]
        n_labeled = int(len(batch_questions) * labeled_fraction)

        # Sample from current policy
        sampling_path = training_client.save_weights_for_sampler(name=f"{batch_idx:06d}").result().path
        sampling_client = service_client.create_sampling_client(model_path=sampling_path)

        # Generate rollouts
        batch_futures = []
        batch_prompts = []
        for q in batch_questions:
            model_input, prompt_tokens = build_prompt(q["question"], renderer)
            batch_prompts.append((prompt_tokens, model_input))
            batch_futures.append([
                sampling_client.sample(prompt=model_input, num_samples=1, sampling_params=sampling_params)
                for _ in range(group_size)
            ])

        # Process rollouts
        training_datums = []
        batch_rewards = []

        for q_idx, (q, (prompt_tokens, _), futures) in enumerate(zip(batch_questions, batch_prompts, batch_futures)):
            is_labeled = q_idx < n_labeled

            rollouts = [
                parse_rollout(f.result().sequences[0].tokens, f.result().sequences[0].logprobs, renderer, q["aliases"])
                for f in futures
            ]

            answers = [r.parsed.answer for r in rollouts]
            stability = compute_stability(answers)

            group = GroupResult(
                question=q,
                rollouts=rollouts,
                prompt_tokens=prompt_tokens,
                stability=stability,
                is_labeled=is_labeled,
            )

            rewards = compute_group_rewards(group)
            advantages = compute_advantages(rewards)

            if all(adv == 0.0 for adv in advantages):
                continue

            batch_rewards.extend(rewards)

            for rollout, advantage in zip(rollouts, advantages):
                if rollout.confidence is not None:
                    training_datums.append(create_training_datum(prompt_tokens, rollout, advantage))

        if not training_datums:
            continue

        # Training step
        training_client.forward_backward(training_datums, loss_fn="importance_sampling").result()
        training_client.optim_step(adam_params).result()

        metrics["time/batch_seconds"] = time.time() - t_start
        if batch_rewards:
            metrics["reward/mean"] = sum(batch_rewards) / len(batch_rewards)

        ml_logger.log_metrics(metrics, step=batch_idx)
        pbar.set_postfix({"reward": f"{metrics.get('reward/mean', 0):.2f}"})

    # Save final
    checkpoint_utils.save_checkpoint(
        training_client=training_client,
        name="final",
        log_path=str(log_path),
        kind="both",
        loop_state={"batch": n_batches},
    )

    ml_logger.close()
    logger.info("Training completed!")


if __name__ == "__main__":
    fire.Fire(main)
