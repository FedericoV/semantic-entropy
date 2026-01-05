"""
Evaluate baseline (untrained) model for comparison with trained model.

Usage:
    uv run python experiments/eval_baseline.py
    uv run python experiments/eval_baseline.py --n_samples 50

Requires: Tinker API access (https://thinkingmachines.ai)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import fire
import tinker
from tinker import types
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from utils.parsing import check_answer_correct, parse_response
from utils.stability import compute_stability

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(message)s")
logging.getLogger("httpx").setLevel(logging.WARN)

SYSTEM_PROMPT = """Answer this trivia question. First, reason through it briefly.
Then provide your answer and your confidence in that answer.

Format your response EXACTLY as:
<reasoning>your thinking</reasoning>
<answer>your final answer</answer>
<confidence>0-100</confidence>"""


def main(
    model: str = "Qwen/Qwen3-4B-Instruct-2507",
    n_samples: int = 100,
    group_size: int = 8,
    max_tokens: int = 768,
    temperature: float = 1.2,
    eval_file: str = "data/triviaqa_eval_500.json",
    log_file: str = "outputs/baseline_metrics.json",
):
    """
    Evaluate baseline model (no LoRA training) on eval set.

    Args:
        model: HuggingFace model name.
        n_samples: Number of questions to evaluate.
        group_size: Rollouts per question.
        max_tokens: Max tokens per response.
        temperature: Sampling temperature.
        eval_file: Path to eval data JSON.
        log_file: Path to save metrics.
    """
    # Setup
    tokenizer = get_tokenizer(model)
    renderer = renderers.get_renderer("qwen3", tokenizer)

    # Load eval data
    project_root = Path(__file__).parent.parent
    eval_path = project_root / eval_file
    with open(eval_path) as f:
        eval_questions = json.load(f)[:n_samples]

    logger.info(f"Evaluating {len(eval_questions)} questions with {group_size} rollouts each")
    logger.info(f"Model: {model} (baseline, no LoRA)")

    # Create sampling client for base model (no LoRA)
    service_client = tinker.ServiceClient()
    sampling_client = service_client.create_sampling_client(base_model=model)

    sampling_params = types.SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        stop=renderer.get_stop_sequences(),
    )

    # Run evaluation
    total_rollouts = 0
    fully_valid_count = 0
    correct_count = 0
    all_confidences = []
    all_briers = []
    all_stability = []

    for i, q in enumerate(eval_questions):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q["question"]},
        ]
        model_input = renderer.build_generation_prompt(messages)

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
                all_briers.append((conf - float(is_correct)) ** 2)
                if is_correct:
                    correct_count += 1

        if answers:
            all_stability.append(compute_stability(answers))

        if (i + 1) % 10 == 0:
            logger.info(f"Progress: {i + 1}/{len(eval_questions)}")

    if fully_valid_count == 0:
        logger.error("No valid results!")
        return

    format_rate = fully_valid_count / total_rollouts
    accuracy = correct_count / fully_valid_count
    effective_accuracy = correct_count / total_rollouts
    confidence = sum(all_confidences) / len(all_confidences)
    stability = sum(all_stability) / len(all_stability) if all_stability else 0.0
    gap = confidence - accuracy
    brier = sum(all_briers) / len(all_briers) if all_briers else 0.0

    metrics = {
        "format_rate": format_rate,
        "accuracy": accuracy,
        "effective_accuracy": effective_accuracy,
        "confidence": confidence,
        "gap": gap,
        "brier": brier,
        "stability": stability,
        "n_valid": fully_valid_count,
        "n_total": total_rollouts,
    }

    output_path = project_root / log_file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n" + "=" * 50)
    print("BASELINE EVALUATION RESULTS")
    print("=" * 50)
    print(f"Model: {model}")
    print(f"Questions: {n_samples}")
    print(f"Rollouts per question: {group_size}")
    print(f"Temperature: {temperature}")
    print("-" * 50)
    print(f"Format Rate:         {format_rate:.1%} ({fully_valid_count}/{total_rollouts})")
    print(f"Accuracy:            {accuracy:.1%} (of valid)")
    print(f"Effective Accuracy:  {effective_accuracy:.1%} (of all)")
    print(f"Confidence:          {confidence:.1%}")
    print(f"Gap:                 {gap:+.1%}")
    print(f"Brier:               {brier:.4f}")
    print(f"Stability:           {stability:.2f}")
    print("=" * 50)


if __name__ == "__main__":
    fire.Fire(main)
