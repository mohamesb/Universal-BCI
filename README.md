# Universal BCI: Cross-Subject Transfer Learning for Neural Interfaces

A benchmark comparing three approaches to cross-subject EEG motor imagery classification,
demonstrating that **domain adaptation matters more than architecture complexity** for
building universal brain-computer interfaces.

## What This Does

Uses the BCI Competition IV Dataset 2a (9 subjects, 4-class motor imagery, 22 EEG channels)
to benchmark three models under Leave-One-Subject-Out (LOSO) evaluation:

| Model | What It Is | Why It Matters |
|-------|-----------|----------------|
| **EEGNet** | Compact CNN baseline | Industry-standard BCI baseline (~2.6K params) |
| **EEG Transformer** | Convolutional Transformer | Tests whether attention helps cross-subject transfer |
| **DANN-Transformer** | Transformer + Domain-Adversarial Training | Forces subject-invariant features via gradient reversal |

The key insight: a Transformer alone doesn't solve cross-subject generalization.
You need explicit domain adaptation (DANN) to close the gap.

## Quick Start

```bash
# 1. Install dependencies (Python 3.9+)
pip install -r requirements.txt

# 2. Run the full benchmark (~30-60 min on MacBook Pro CPU)
python benchmark.py

# 3. Results saved to results/ directory
```

The dataset (~600MB) downloads automatically on first run via MOABB. No registration needed.

## Project Structure

```
universal-bci/
├── README.md
├── requirements.txt
├── config.py          # All hyperparameters in one place
├── data_loader.py     # MOABB data loading + preprocessing
├── models.py          # EEGNet, Transformer, DANN w/ gradient reversal
├── train.py           # Training loops (standard + adversarial)
├── benchmark.py       # Main entry point — runs full LOSO benchmark
└── results/           # Auto-generated plots and metrics
```

## Expected Results (4-class MI, chance = 25%)

| Model              | Mean LOSO Accuracy | Notes                          |
|--------------------|-------------------|--------------------------------|
| EEGNet (baseline)  | ~45-55%           | Strong baseline, fast          |
| Transformer        | ~43-53%           | Attention alone doesn't help   |
| DANN-Transformer   | ~50-60%           | Domain adaptation closes gap   |

Per-subject variance is high (30-85%) — this IS the problem universal BCIs need to solve.

## Key Technical Decisions

- **Dataset**: BCI-IV 2a via MOABB — the gold standard for MI benchmarks
- **Preprocessing**: 4-38 Hz bandpass, resample to 128 Hz, trial-level z-score
- **Evaluation**: Leave-One-Subject-Out (no data leakage between subjects)
- **DANN**: Gradient reversal with λ-scheduling (0→1 over training)
- **Hardware**: Designed for CPU (MacBook Pro). GPU optional but not needed.
