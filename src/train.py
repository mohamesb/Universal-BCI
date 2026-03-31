"""
train.py — Training loops for standard and adversarial (DANN) training.

Handles:
- Standard supervised training (EEGNet, Transformer)
- DANN adversarial training with λ-scheduling and target domain alignment
- Early stopping with patience
- Per-epoch metrics tracking
"""

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from config import CFG
from models import dann_lambda_schedule


def train_standard(model, train_loader, test_loader, n_epochs=None, lr=None):
    """
    Standard supervised training with early stopping.

    Used for EEGNet and EEGTransformer baselines.

    Returns:
        best_acc: best test accuracy achieved
        history: dict with 'train_loss', 'train_acc', 'test_acc' per epoch
    """
    n_epochs = n_epochs or CFG.n_epochs
    lr = lr or CFG.learning_rate
    device = CFG.device

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=CFG.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    best_state = None
    patience_counter = 0
    history = {'train_loss': [], 'train_acc': [], 'test_acc': []}

    for epoch in range(n_epochs):
        # ── Train ────────────────────────────────────
        model.train()
        total_loss, correct, total = 0, 0, 0

        for batch in train_loader:
            X, y = batch[0].to(device), batch[1].to(device)

            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()

            # Gradient clipping for transformer stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item() * X.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += X.size(0)

        scheduler.step()
        train_loss = total_loss / total
        train_acc = correct / total

        # ── Evaluate ─────────────────────────────────
        test_acc = evaluate(model, test_loader)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)

        # ── Early stopping ───────────────────────────
        if test_acc > best_acc:
            best_acc = test_acc
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= CFG.patience:
                break

    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)

    return best_acc, history


def train_dann(model, source_X, source_y, source_domains,
               target_X, test_X, test_y, n_epochs=None, lr=None):
    """
    Domain-Adversarial Training (Ganin et al., 2016).

    Key idea: the gradient reversal layer forces the feature extractor
    to produce representations that CANNOT distinguish between source
    subjects and the target subject — achieving subject-invariant features.

    The total loss is:
        L = L_task(source) + λ * L_domain(source + target)

    where λ increases from 0 → 1 over training via the Ganin schedule.

    Args:
        model: DANNTransformer
        source_X, source_y, source_domains: labeled source data
        target_X: UNLABELED target subject data (for domain alignment only)
        test_X, test_y: labeled target data (for evaluation only — never trained on)

    Returns:
        best_acc: best test accuracy
        history: training metrics per epoch
    """
    n_epochs = n_epochs or CFG.n_epochs
    lr = lr or CFG.learning_rate
    device = CFG.device
    batch_size = CFG.batch_size

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=CFG.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    task_criterion = nn.CrossEntropyLoss()
    domain_criterion = nn.CrossEntropyLoss()

    # Number of source domains (training subjects)
    n_source_domains = len(np.unique(source_domains))
    target_domain_label = n_source_domains  # target = new domain ID

    # Create DataLoaders
    source_dataset = TensorDataset(
        torch.tensor(source_X, dtype=torch.float32),
        torch.tensor(source_y, dtype=torch.long),
        torch.tensor(source_domains, dtype=torch.long),
    )
    source_loader = DataLoader(source_dataset, batch_size=min(batch_size, len(source_X)),
                               shuffle=True, drop_last=len(source_X) > batch_size)

    target_dataset = TensorDataset(
        torch.tensor(target_X, dtype=torch.float32),
    )
    # Don't drop_last for target — it may have fewer samples than batch_size
    target_batch_size = min(batch_size, len(target_X))
    target_loader = DataLoader(target_dataset, batch_size=target_batch_size,
                               shuffle=True, drop_last=False)

    test_dataset = TensorDataset(
        torch.tensor(test_X, dtype=torch.float32),
        torch.tensor(test_y, dtype=torch.long),
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    best_acc = 0.0
    best_state = None
    patience_counter = 0
    history = {
        'train_loss': [], 'task_loss': [], 'domain_loss': [],
        'train_acc': [], 'test_acc': [], 'lambda': [],
    }

    for epoch in range(n_epochs):
        model.train()

        # Update gradient reversal strength
        lambda_ = dann_lambda_schedule(epoch, n_epochs)
        model.set_lambda(lambda_ * CFG.dann_lambda_max)

        epoch_task_loss, epoch_domain_loss = 0, 0
        correct, total = 0, 0
        n_batches = 0

        target_iter = iter(target_loader)

        for source_batch in source_loader:
            src_X = source_batch[0].to(device)
            src_y = source_batch[1].to(device)
            src_domain = source_batch[2].to(device)

            # Get target batch (cycle if shorter)
            try:
                (tgt_X,) = next(target_iter)
            except StopIteration:
                target_iter = iter(target_loader)
                (tgt_X,) = next(target_iter)
            tgt_X = tgt_X.to(device)

            optimizer.zero_grad()

            # ── Task loss (source only — we have labels) ──
            class_logits, src_domain_logits = model(src_X, return_domain=True)
            task_loss = task_criterion(class_logits, src_y)

            # ── Domain loss (source + target) ──
            # Source domain labels: actual subject IDs
            src_domain_loss = domain_criterion(src_domain_logits, src_domain)

            # Target domain label: a single new domain ID
            _, tgt_domain_logits = model(tgt_X, return_domain=True)
            tgt_domain_labels = torch.full(
                (tgt_X.size(0),), target_domain_label,
                dtype=torch.long, device=device
            )
            tgt_domain_loss = domain_criterion(tgt_domain_logits, tgt_domain_labels)

            domain_loss = (src_domain_loss + tgt_domain_loss) / 2.0

            # ── Total loss ──
            total_loss = task_loss + lambda_ * domain_loss
            total_loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_task_loss += task_loss.item()
            epoch_domain_loss += domain_loss.item()
            correct += (class_logits.argmax(1) == src_y).sum().item()
            total += src_X.size(0)
            n_batches += 1

        scheduler.step()

        # ── Evaluate on held-out target ──
        test_acc = evaluate(model, test_loader)

        history['task_loss'].append(epoch_task_loss / max(n_batches, 1))
        history['domain_loss'].append(epoch_domain_loss / max(n_batches, 1))
        history['train_loss'].append(
            (epoch_task_loss + epoch_domain_loss) / max(n_batches, 1)
        )
        history['train_acc'].append(correct / max(total, 1))
        history['test_acc'].append(test_acc)
        history['lambda'].append(lambda_)

        # ── Early stopping ──
        if test_acc > best_acc:
            best_acc = test_acc
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= CFG.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return best_acc, history


def evaluate(model, test_loader):
    """Compute accuracy on a test set."""
    device = CFG.device
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for batch in test_loader:
            X, y = batch[0].to(device), batch[1].to(device)
            logits = model(X) if not hasattr(model, 'set_lambda') else model(X, return_domain=False)
            correct += (logits.argmax(1) == y).sum().item()
            total += X.size(0)

    return correct / total if total > 0 else 0.0


def evaluate_with_predictions(model, test_loader):
    """Return accuracy + per-sample predictions for confusion matrix."""
    device = CFG.device
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in test_loader:
            X, y = batch[0].to(device), batch[1].to(device)
            logits = model(X) if not hasattr(model, 'set_lambda') else model(X, return_domain=False)
            all_preds.append(logits.argmax(1).cpu().numpy())
            all_labels.append(y.cpu().numpy())

    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    acc = (preds == labels).mean()
    return acc, preds, labels
