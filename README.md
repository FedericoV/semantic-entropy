# Entropic RL: Calibrating LLM Confidence with Semantic Entropy

Training language models to express calibrated confidence using entropy-based rewards.

**Blog post:** [Entropic RL: Calibrating LLM Confidence with Semantic Entropy](https://federicov.github.io/uncertainty-calibration-pt1.html#uncertainty-calibration-pt1)

## Key Findings

### Stability predicts correctness better than stated confidence

| Metric | Correlation with Accuracy |
|--------|---------------------------|
| Stability (semantic entropy) | r = 0.48 |
| Stated Confidence | r = 0.12 |

Stability is 4x more predictive of correctness than the model's own confidence estimates.

### Training improves calibration significantly

| Condition | Accuracy | Confidence | Calibration Gap |
|-----------|----------|------------|-----------------|
| 100% Brier (labeled) | 44.9% | 50.1% | **+5.2%** |
| 50/50 Mixed | 42.3% | 55.3% | +13.0% |
| 100% Stability (unlabeled) | 40.6% | 62.5% | +21.9% |

With abundant labeled data, pure Brier score supervision achieves near-perfect calibration (+5.2% gap).

### Stability prevents collapse under data scarcity

| Run | Data | Epochs | Accuracy | Calibration Gap |
|-----|------|--------|----------|-----------------|
| A (baseline) | 1,600 | 1 | 49.7% | +30.0% |
| B (overfit) | 1,600 | 2 | 31.5% | +5.7% |
| C (with stability) | 1,600 | 2 | **43.6%** | +11.4% |

Training longer on limited labeled data causes catastrophic collapse (Run B loses 18% accuracy). Adding stability reward prevents this collapse while improving calibration.

### RL training outperforms prompting

| Approach | Calibration Gap | Reduction |
|----------|-----------------|-----------|
| Untrained baseline | +48.5% | — |
| Aggressive prompting | +35.1% | 27% |
| RL training | **+11.7%** | **76%** |

Prompting helps but is not sufficient. RL training achieves 3x better calibration.

## Setup

### Requirements

- Python 3.11+
- [uv](https://github.com/astral-sh/uv) for dependency management
- [Tinker API](https://thinkingmachines.ai) access for training (optional for figure generation)

### Installation

```bash
# Clone the repository
git clone https://github.com/FedericoV/semantic-entropy

# Install dependencies
uv sync
```

### Prepare data

```bash
# Download and prepare TriviaQA splits
uv run python data/prepare_triviaqa.py
```

This creates:
- `data/triviaqa_train_5000.json` — 5000 training questions
- `data/triviaqa_eval_500.json` — 500 evaluation questions

## Usage

### Generate figures

```bash
cd figures
uv run python generate_all.py
```

Outputs are saved to `figures/outputs/`.

### Run evaluation baselines (requires Tinker API)

```bash
export TINKER_API_KEY="your-key-here"

# Evaluate untrained model
uv run python experiments/eval_baseline.py

# Evaluate with aggressive calibration prompting
uv run python experiments/eval_prompting.py
```

### Run training (requires Tinker API)

```bash
export TINKER_API_KEY="your-key-here"

# Full training run
uv run python experiments/train.py

# With custom settings
uv run python experiments/train.py \
    --batch_size 64 \
    --group_size 8 \
    --labeled_fraction 0.8 \
    --n_batches 50
```

## File Structure

```
semantic-entropy/
├── README.md
├── pyproject.toml
├── utils/
│   ├── parsing.py          # Response parsing (answer, confidence extraction)
│   ├── stability.py        # Stability (semantic entropy) computation
│   └── rewards.py          # Brier and stability reward functions
├── experiments/
│   ├── train.py            # Main RL training loop
│   ├── eval_baseline.py    # Evaluate untrained model
│   └── eval_prompting.py   # Evaluate with aggressive prompting
├── figures/
│   ├── style.py            # Shared plot styling
│   ├── generate_all.py     # Generate all figures
│   ├── fig1_*.py           # Individual figure scripts
│   └── outputs/            # Generated PNG/SVG files
├── data/
│   ├── prepare_triviaqa.py # Data preparation script
│   └── *.json              # Prepared data files
└── samples/
    └── traces_qualitative.json  # Example reasoning traces
```

## Core Concepts

### Stability (Semantic Entropy)

Stability measures answer consistency across multiple samples:

$$\text{Stability} = 1 - \frac{H}{H_{\max}}$$

where $H$ is the entropy of the answer distribution across rollouts. High stability (near 1) means consistent answers; low stability (near 0) means high disagreement.

### Brier Score Reward

For labeled data, we use the Brier score reward:

$$R_{\text{labeled}} = 1 - (y - c)^2$$

where $y \in \{0, 1\}$ is correctness and $c \in [0, 1]$ is stated confidence.

### Stability Reward

For unlabeled data, we use stability as a proxy for correctness:

$$R_{\text{unlabeled}} = 1 - (s - c)^2$$

where $s$ is the stability score computed across rollouts.

## Citation

If you use this code, please cite:

```bibtex
@misc{entropic-rl,
  author = {Vaggi, Federico},
  title = {Entropic RL: Calibrating LLM Confidence with Semantic Entropy},
  year = {2025},
  url = {https://github.com/FedericoV/semantic-entropy}
}
```

## License

Apache License 2.0

## Acknowledgments

Built with [Tinker](https://thinkingmachines.ai) for RL training.
