#!/usr/bin/env python3
"""
benchmark.py — Cross-Subject Transfer Learning Benchmark

Runs Leave-One-Subject-Out (LOSO) evaluation on BCI Competition IV 2a
for three models:
    1. EEGNet (compact CNN baseline)
    2. EEG Transformer (conv + attention)
    3. DANN-Transformer (Transformer + domain adversarial training)

Usage:
    python benchmark.py              # Full benchmark (all 9 subjects)
    python benchmark.py --quick      # Quick test (3 subjects, fewer epochs)

Output:
    results/benchmark_results.png    # Per-subject accuracy comparison
    results/accuracy_table.txt       # Detailed accuracy table
    results/confusion_matrix.png     # Confusion matrices
    results/training_curves.png      # Training dynamics
    Console output with summary statistics
"""

import argparse
import json
import time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import confusion_matrix

from config import CFG
from data_loader import load_bci_iv_2a, build_loso_split, build_dann_split, get_dataloaders
from models import build_model, count_parameters
from train import train_standard, train_dann, evaluate_with_predictions


def run_benchmark(subjects, model_names, subject_ids, n_epochs):
    """
    Run LOSO benchmark for all models × all test subjects.

    Returns:
        results: dict[model_name] → {
            'accuracies': list of per-subject accuracies,
            'predictions': list of (preds, labels) per subject,
            'histories': list of training histories,
            'times': list of training times (seconds),
        }
    """
    results = {name: {
        'accuracies': [], 'predictions': [], 'histories': [], 'times': [],
    } for name in model_names}

    n_total = len(model_names) * len(subject_ids)
    run_count = 0

    for model_name in model_names:
        print(f"\n{'='*65}")
        print(f"  MODEL: {model_name.upper()}")
        print(f"{'='*65}")

        for test_subj in subject_ids:
            run_count += 1
            print(f"\n  [{run_count}/{n_total}] Testing on Subject {test_subj} "
                  f"(training on {len(subject_ids)-1} others)...")

            # Build model
            n_train_subjects = len(subject_ids) - 1
            if model_name == "dann":
                # DANN needs n_domains = n_source_subjects + 1 (target)
                model = build_model(model_name, n_domains=n_train_subjects + 1)
            else:
                model = build_model(model_name)

            start_time = time.time()

            if model_name == "dann":
                # DANN training: adversarial with target domain alignment
                src_X, src_y, src_domains, tgt_X, test_X, test_y = \
                    build_dann_split(subjects, test_subj)

                best_acc, history = train_dann(
                    model, src_X, src_y, src_domains,
                    tgt_X, test_X, test_y, n_epochs=n_epochs,
                )
                # Get final predictions
                from torch.utils.data import DataLoader, TensorDataset
                test_ds = TensorDataset(
                    torch.tensor(test_X, dtype=torch.float32),
                    torch.tensor(test_y, dtype=torch.long),
                )
                test_loader = DataLoader(test_ds, batch_size=CFG.batch_size, shuffle=False)
                _, preds, labels = evaluate_with_predictions(model, test_loader)
            else:
                # Standard training
                train_X, train_y, train_domains, test_X, test_y = \
                    build_loso_split(subjects, test_subj)
                train_loader, test_loader = get_dataloaders(
                    train_X, train_y, test_X, test_y
                )
                best_acc, history = train_standard(
                    model, train_loader, test_loader, n_epochs=n_epochs,
                )
                _, preds, labels = evaluate_with_predictions(model, test_loader)

            elapsed = time.time() - start_time

            results[model_name]['accuracies'].append(best_acc)
            results[model_name]['predictions'].append((preds, labels))
            results[model_name]['histories'].append(history)
            results[model_name]['times'].append(elapsed)

            print(f"    → Accuracy: {best_acc:.1%}  ({elapsed:.0f}s)")

        # Summary for this model
        accs = results[model_name]['accuracies']
        print(f"\n  {model_name.upper()} SUMMARY:")
        print(f"    Mean: {np.mean(accs):.1%} ± {np.std(accs):.1%}")
        print(f"    Range: [{np.min(accs):.1%}, {np.max(accs):.1%}]")
        print(f"    Total time: {sum(results[model_name]['times']):.0f}s")

    return results


def print_results_table(results, subject_ids):
    """Print a formatted results table and save to file."""
    lines = []
    header = f"{'Subject':>10}"
    for name in results:
        header += f"  {name:>15}"
    lines.append("=" * len(header))
    lines.append("CROSS-SUBJECT TRANSFER LEARNING BENCHMARK")
    lines.append("BCI Competition IV Dataset 2a | 4-class Motor Imagery")
    lines.append(f"Evaluation: Leave-One-Subject-Out (LOSO) | Chance: 25.0%")
    lines.append("=" * len(header))
    lines.append(header)
    lines.append("-" * len(header))

    for i, subj_id in enumerate(subject_ids):
        row = f"{'S'+str(subj_id):>10}"
        for name in results:
            acc = results[name]['accuracies'][i]
            row += f"  {acc:>14.1%}"
        lines.append(row)

    lines.append("-" * len(header))

    # Summary statistics
    row_mean = f"{'Mean':>10}"
    row_std = f"{'Std':>10}"
    row_gain = f"{'vs Chance':>10}"
    for name in results:
        accs = results[name]['accuracies']
        row_mean += f"  {np.mean(accs):>14.1%}"
        row_std += f"  {np.std(accs):>14.1%}"
        row_gain += f"  {'+':>1}{np.mean(accs)-0.25:>12.1%}"
    lines.append(row_mean)
    lines.append(row_std)
    lines.append(row_gain)
    lines.append("=" * len(header))

    # Model sizes
    lines.append("\nModel Parameters:")
    for name in results:
        model = build_model(name, n_domains=len(subject_ids))
        lines.append(f"  {name}: {count_parameters(model):,}")

    table = "\n".join(lines)
    print(f"\n{table}")

    # Save
    with open(CFG.results_dir / "accuracy_table.txt", "w") as f:
        f.write(table)

    return table


def plot_results(results, subject_ids):
    """Generate all benchmark visualizations."""
    model_names = list(results.keys())
    colors = {'eegnet': '#4A90D9', 'transformer': '#E8913A', 'dann': '#50B86C'}

    # ── 1. Per-subject accuracy comparison ───────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={'width_ratios': [2, 1]})

    # Bar chart: per-subject
    ax = axes[0]
    x = np.arange(len(subject_ids))
    width = 0.25
    for i, name in enumerate(model_names):
        accs = results[name]['accuracies']
        bars = ax.bar(x + i * width, accs, width, label=name.upper(),
                      color=colors.get(name, f'C{i}'), alpha=0.85, edgecolor='white')

    ax.axhline(y=0.25, color='gray', linestyle='--', linewidth=1, label='Chance (25%)')
    ax.set_xlabel('Test Subject', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title('Per-Subject LOSO Accuracy', fontsize=13, fontweight='bold')
    ax.set_xticks(x + width)
    ax.set_xticklabels([f'S{s}' for s in subject_ids])
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3)

    # Box plot: summary
    ax = axes[1]
    data_for_box = [results[name]['accuracies'] for name in model_names]
    bp = ax.boxplot(data_for_box, labels=[n.upper() for n in model_names],
                    patch_artist=True, widths=0.5)
    for patch, name in zip(bp['boxes'], model_names):
        patch.set_facecolor(colors.get(name, 'gray'))
        patch.set_alpha(0.7)
    ax.axhline(y=0.25, color='gray', linestyle='--', linewidth=1)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title('Distribution', fontsize=13, fontweight='bold')
    ax.set_ylim(0, 1.0)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    fig.savefig(CFG.results_dir / "benchmark_results.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved: {CFG.results_dir / 'benchmark_results.png'}")

    # ── 2. Confusion matrices ────────────────────────────────
    class_names = ['Left\nHand', 'Right\nHand', 'Feet', 'Tongue']
    fig, axes = plt.subplots(1, len(model_names), figsize=(5 * len(model_names), 4))
    if len(model_names) == 1:
        axes = [axes]

    for ax, name in zip(axes, model_names):
        all_preds = np.concatenate([p[0] for p in results[name]['predictions']])
        all_labels = np.concatenate([p[1] for p in results[name]['predictions']])
        cm = confusion_matrix(all_labels, all_preds, normalize='true')

        sns.heatmap(cm, annot=True, fmt='.2f', cmap='Blues', ax=ax,
                    xticklabels=class_names, yticklabels=class_names,
                    vmin=0, vmax=1, cbar=False)
        acc = np.mean(results[name]['accuracies'])
        ax.set_title(f'{name.upper()} ({acc:.1%})', fontsize=12, fontweight='bold')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')

    plt.tight_layout()
    fig.savefig(CFG.results_dir / "confusion_matrices.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {CFG.results_dir / 'confusion_matrices.png'}")

    # ── 3. Training curves (first subject) ───────────────────
    fig, axes = plt.subplots(1, len(model_names), figsize=(5 * len(model_names), 4))
    if len(model_names) == 1:
        axes = [axes]

    for ax, name in zip(axes, model_names):
        history = results[name]['histories'][0]  # first fold
        epochs = range(1, len(history['train_loss']) + 1)

        ax.plot(epochs, history['train_acc'], label='Train Acc',
                color=colors.get(name, 'C0'), alpha=0.7)
        ax.plot(epochs, history['test_acc'], label='Test Acc',
                color=colors.get(name, 'C0'), linewidth=2)

        if 'lambda' in history:
            ax2 = ax.twinx()
            ax2.plot(epochs, history['lambda'], '--', color='gray',
                     alpha=0.5, label='λ (GRL)')
            ax2.set_ylabel('λ', color='gray')
            ax2.set_ylim(0, 1.1)

        ax.set_xlabel('Epoch')
        ax.set_ylabel('Accuracy')
        ax.set_title(f'{name.upper()} Training (S{subject_ids[0]} held out)',
                     fontsize=11, fontweight='bold')
        ax.set_ylim(0, 1.0)
        ax.axhline(y=0.25, color='gray', linestyle=':', alpha=0.5)
        ax.legend(fontsize=9, loc='lower right')
        ax.grid(alpha=0.2)

    plt.tight_layout()
    fig.savefig(CFG.results_dir / "training_curves.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {CFG.results_dir / 'training_curves.png'}")


def main():
    parser = argparse.ArgumentParser(
        description="Cross-Subject Transfer Learning Benchmark for BCI"
    )
    parser.add_argument("--quick", action="store_true",
                        help="Quick test: 3 subjects, 30 epochs")
    parser.add_argument("--models", nargs="+",
                        default=["eegnet", "transformer", "dann"],
                        choices=["eegnet", "transformer", "dann"],
                        help="Models to benchmark")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override number of training epochs")
    parser.add_argument("--subjects", nargs="+", type=int, default=None,
                        help="Specific subjects to test on (e.g., --subjects 1 3 7)")
    args = parser.parse_args()

    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  UNIVERSAL BCI: Cross-Subject Transfer Learning Benchmark  ║")
    print("║  Dataset: BCI Competition IV 2a (9 subj, 4-class MI)       ║")
    print("║  Method:  LOSO evaluation                                  ║")
    print("╚══════════════════════════════════════════════════════════════╝\n")

    # Configure run
    if args.quick:
        subject_ids_to_test = [1, 2, 3]
        n_epochs = 30
        print("⚡ QUICK MODE: 3 subjects, 30 epochs\n")
    else:
        n_epochs = args.epochs or CFG.n_epochs
        subject_ids_to_test = args.subjects

    # Load dataset (downloads on first run)
    subjects, class_names = load_bci_iv_2a()

    if subject_ids_to_test is None:
        subject_ids_to_test = sorted(subjects.keys())

    print(f"\nConfig: {n_epochs} epochs, batch_size={CFG.batch_size}, "
          f"lr={CFG.learning_rate}, device={CFG.device}")
    print(f"Testing subjects: {subject_ids_to_test}")
    print(f"Models: {args.models}\n")

    # Run benchmark
    start = time.time()
    results = run_benchmark(subjects, args.models, subject_ids_to_test, n_epochs)
    total_time = time.time() - start

    # Print results
    print_results_table(results, subject_ids_to_test)

    # Generate plots
    print("\nGenerating visualizations...")
    plot_results(results, subject_ids_to_test)

    # Save raw results as JSON
    json_results = {}
    for name in results:
        json_results[name] = {
            'accuracies': [float(a) for a in results[name]['accuracies']],
            'mean': float(np.mean(results[name]['accuracies'])),
            'std': float(np.std(results[name]['accuracies'])),
            'times': results[name]['times'],
        }
    with open(CFG.results_dir / "results.json", "w") as f:
        json.dump(json_results, f, indent=2)

    print(f"\nTotal benchmark time: {total_time/60:.1f} minutes")
    print(f"\nAll results saved to {CFG.results_dir}/")
    print("  • benchmark_results.png  — per-subject accuracy chart")
    print("  • confusion_matrices.png — confusion matrices")
    print("  • training_curves.png    — training dynamics")
    print("  • accuracy_table.txt     — detailed accuracy table")
    print("  • results.json           — raw numeric results")


if __name__ == "__main__":
    main()
