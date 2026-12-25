"""
Prepare TriviaQA data for training and evaluation.

Downloads from HuggingFace and creates train/eval JSON files.

Usage:
    uv run python data/prepare_triviaqa.py
    uv run python data/prepare_triviaqa.py --n_train 5000 --n_eval 500
"""

import json
from pathlib import Path

import fire
from datasets import load_dataset


def main(
    n_train: int = 5000,
    n_eval: int = 500,
    output_dir: str = None,
    seed: int = 42,
):
    """
    Prepare TriviaQA data splits.

    Args:
        n_train: Number of training questions.
        n_eval: Number of evaluation questions.
        output_dir: Output directory for JSON files.
        seed: Random seed for shuffling.
    """
    if output_dir is None:
        output_dir = Path(__file__).parent

    print(f"Loading TriviaQA dataset...", flush=True)
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext")

    # Shuffle and select
    train_ds = ds["train"].shuffle(seed=seed).select(range(n_train))
    eval_ds = ds["validation"].shuffle(seed=seed).select(range(n_eval))

    print(f"Selected {len(train_ds)} train, {len(eval_ds)} eval questions", flush=True)

    def convert(example, idx):
        """Convert HuggingFace format to our format."""
        return {
            "id": example["question_id"],
            "question": example["question"],
            "normalized_answer": example["answer"]["normalized_value"],
            "aliases": example["answer"]["normalized_aliases"],
        }

    train_data = [convert(ex, i) for i, ex in enumerate(train_ds)]
    eval_data = [convert(ex, i) for i, ex in enumerate(eval_ds)]

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    train_file = output_path / f"triviaqa_train_{n_train}.json"
    eval_file = output_path / f"triviaqa_eval_{n_eval}.json"

    with open(train_file, "w") as f:
        json.dump(train_data, f, indent=2)
    print(f"Saved {len(train_data)} train questions to {train_file}", flush=True)

    with open(eval_file, "w") as f:
        json.dump(eval_data, f, indent=2)
    print(f"Saved {len(eval_data)} eval questions to {eval_file}", flush=True)


if __name__ == "__main__":
    fire.Fire(main)
