"""
data_loader.py — Load BCI Competition IV 2a via MOABB.

Downloads automatically on first run (~600MB). Cached in ~/mne_data/.
Returns trial-level numpy arrays ready for PyTorch.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from config import CFG


def load_bci_iv_2a():
    """
    Load all 9 subjects from BCI Competition IV Dataset 2a.

    Returns:
        subjects: dict mapping subject_id (1-9) to {
            'X': np.array (n_trials, n_channels, n_timepoints),
            'y': np.array (n_trials,) with labels 0-3
        }
    """
    # Import here so the rest of the project doesn't need MOABB installed to parse
    from moabb.datasets import BNCI2014_001
    from moabb.paradigms import MotorImagery

    print("Loading BCI Competition IV Dataset 2a via MOABB...")
    print("(First run downloads ~600MB — subsequent runs use cache)\n")

    dataset = BNCI2014_001()
    paradigm = MotorImagery(
        n_classes=CFG.n_classes,
        fmin=CFG.freq_min,
        fmax=CFG.freq_max,
        resample=CFG.resample_freq,
        tmin=CFG.tmin,
        tmax=CFG.tmax,
    )

    # get_data returns X (n_trials, n_channels, n_timepoints), y (labels), meta (subject info)
    X, y, metadata = paradigm.get_data(dataset=dataset)

    # Encode string labels to integers
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    class_names = le.classes_
    print(f"Classes: {list(class_names)}")

    # Split by subject
    subjects = {}
    for subj_id in sorted(metadata['subject'].unique()):
        mask = metadata['subject'] == subj_id
        X_subj = X[mask]
        y_subj = y_encoded[mask]

        # Per-trial z-score normalization (channel-wise)
        n_trials, n_ch, n_t = X_subj.shape
        for i in range(n_trials):
            for c in range(n_ch):
                ch_data = X_subj[i, c, :]
                std = ch_data.std()
                if std > 0:
                    X_subj[i, c, :] = (ch_data - ch_data.mean()) / std

        subjects[subj_id] = {'X': X_subj.astype(np.float32), 'y': y_subj}
        print(f"  Subject {subj_id}: {X_subj.shape[0]} trials, "
              f"shape {X_subj.shape[1:]} (channels × timepoints)")

    print(f"\nTotal: {sum(s['X'].shape[0] for s in subjects.values())} trials "
          f"across {len(subjects)} subjects")
    return subjects, class_names


class EEGDataset(Dataset):
    """PyTorch Dataset wrapping EEG trial arrays."""

    def __init__(self, X, y, subject_labels=None):
        """
        Args:
            X: (n_trials, n_channels, n_timepoints) float32
            y: (n_trials,) int64 class labels
            subject_labels: (n_trials,) int64 domain labels for DANN (optional)
        """
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.subject_labels = (
            torch.tensor(subject_labels, dtype=torch.long)
            if subject_labels is not None
            else None
        )

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        if self.subject_labels is not None:
            return self.X[idx], self.y[idx], self.subject_labels[idx]
        return self.X[idx], self.y[idx]


def build_loso_split(subjects, test_subject_id):
    """
    Build Leave-One-Subject-Out train/test split.

    Args:
        subjects: dict from load_bci_iv_2a()
        test_subject_id: subject to hold out

    Returns:
        train_X, train_y, train_domains: training arrays with domain labels
        test_X, test_y: test arrays for the held-out subject
    """
    train_Xs, train_ys, train_domains = [], [], []

    domain_idx = 0
    for subj_id, data in sorted(subjects.items()):
        if subj_id == test_subject_id:
            test_X = data['X']
            test_y = data['y']
        else:
            train_Xs.append(data['X'])
            train_ys.append(data['y'])
            train_domains.append(
                np.full(len(data['y']), domain_idx, dtype=np.int64)
            )
            domain_idx += 1

    train_X = np.concatenate(train_Xs)
    train_y = np.concatenate(train_ys)
    train_domain = np.concatenate(train_domains)

    return train_X, train_y, train_domain, test_X, test_y


def build_dann_split(subjects, test_subject_id):
    """
    Build DANN-specific split: source (labeled) + target (unlabeled, for domain adaptation).

    The target subject's data is included WITHOUT labels during training
    for the domain discriminator, simulating minimal-calibration transfer.

    Returns:
        source_X, source_y, source_domains: labeled training data
        target_X: unlabeled target data (for domain disc only)
        test_X, test_y: same target data WITH labels (for evaluation only)
    """
    source_Xs, source_ys, source_domains = [], [], []
    domain_idx = 0

    for subj_id, data in sorted(subjects.items()):
        if subj_id == test_subject_id:
            target_X = data['X']
            test_X = data['X']
            test_y = data['y']
        else:
            source_Xs.append(data['X'])
            source_ys.append(data['y'])
            source_domains.append(
                np.full(len(data['y']), domain_idx, dtype=np.int64)
            )
            domain_idx += 1

    source_X = np.concatenate(source_Xs)
    source_y = np.concatenate(source_ys)
    source_domain = np.concatenate(source_domains)

    return source_X, source_y, source_domain, target_X, test_X, test_y


def get_dataloaders(train_X, train_y, test_X, test_y,
                    train_domains=None, batch_size=None):
    """Create PyTorch DataLoaders from numpy arrays."""
    bs = batch_size or CFG.batch_size

    train_ds = EEGDataset(train_X, train_y, train_domains)
    test_ds = EEGDataset(test_X, test_y)

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, drop_last=True)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False)

    return train_loader, test_loader
