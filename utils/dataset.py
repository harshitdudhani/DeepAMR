"""
Dataset utilities for RadioML 2016.10a
Handles loading, preprocessing, augmentation, and DataLoader creation.
"""

import os
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split


# ─── Modulation type labels ───────────────────────────────────────────────────
MODULATION_CLASSES = [
    '8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK',
    'GFSK', 'PAM4', 'QAM16', 'QAM64', 'QPSK', 'WBFM'
]
NUM_CLASSES = len(MODULATION_CLASSES)


def load_radioml_dataset(data_path: str):
    """
    Load the RadioML 2016.10a dataset from pickle file.
    
    Args:
        data_path: Path to RML2016.10a_dict.pkl
        
    Returns:
        X: np.ndarray of shape (N, 2, 128) — I/Q samples
        y: np.ndarray of shape (N,) — integer labels
        snrs: np.ndarray of shape (N,) — SNR values in dB
        label_map: dict mapping label index to modulation name
    """
    print(f"[DATA] Loading dataset from {data_path}...")
    
    with open(data_path, 'rb') as f:
        u = pickle._Unpickler(f)
        u.encoding = 'latin1'
        data = u.load()
    
    # Build label map
    mods = sorted(list(set(k[0] for k in data.keys())))
    label_map = {i: mod for i, mod in enumerate(mods)}
    mod_to_idx = {mod: i for i, mod in enumerate(mods)}
    
    X_list, y_list, snr_list = [], [], []
    
    for (mod, snr), samples in data.items():
        X_list.append(samples)
        y_list.extend([mod_to_idx[mod]] * samples.shape[0])
        snr_list.extend([snr] * samples.shape[0])
    
    X = np.vstack(X_list).astype(np.float32)  # (N, 2, 128)
    y = np.array(y_list, dtype=np.int64)        # (N,)
    snrs = np.array(snr_list, dtype=np.float32) # (N,)
    
    print(f"[DATA] Loaded {X.shape[0]} samples, {len(mods)} classes")
    print(f"[DATA] Classes: {mods}")
    print(f"[DATA] SNR range: [{snrs.min():.0f}, {snrs.max():.0f}] dB")
    print(f"[DATA] Input shape: {X.shape[1:]}")
    
    return X, y, snrs, label_map


class RadioMLDataset(Dataset):
    """
    PyTorch Dataset for RadioML 2016.10a.
    Supports optional data augmentation for training.
    """
    
    def __init__(self, X, y, snrs=None, augment=False):
        """
        Args:
            X: np.ndarray of shape (N, 2, 128)
            y: np.ndarray of shape (N,)
            snrs: np.ndarray of shape (N,) or None
            augment: bool — whether to apply data augmentation
        """
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()
        self.snrs = torch.from_numpy(snrs).float() if snrs is not None else None
        self.augment = augment
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        x = self.X[idx].clone()  # (2, 128)
        y = self.y[idx]
        
        if self.augment:
            x = self._apply_augmentation(x)
        
        # Add Amplitude and Phase (Multi-Representation Input)
        i_comp = x[0, :]
        q_comp = x[1, :]
        amp = torch.sqrt(i_comp**2 + q_comp**2)
        phase = torch.atan2(q_comp, i_comp)
        
        # Stack to create (4, 128) input
        x = torch.stack([i_comp, q_comp, amp, phase], dim=0)
        
        if self.snrs is not None:
            return x, y, self.snrs[idx]
        return x, y
    
    def _apply_augmentation(self, x):
        """Apply random augmentations to I/Q signal."""
        
        # 1. Gaussian noise injection (p=0.5)
        if torch.rand(1).item() < 0.5:
            noise_std = torch.rand(1).item() * 0.05
            noise = torch.randn_like(x) * noise_std
            x = x + noise
        
        # 2. Random time shift (circular, p=0.3)
        if torch.rand(1).item() < 0.3:
            shift = torch.randint(-10, 11, (1,)).item()
            x = torch.roll(x, shifts=shift, dims=1)
        
        # 3. Random phase rotation (p=0.3)
        if torch.rand(1).item() < 0.3:
            theta = torch.rand(1).item() * 2 * np.pi
            cos_t, sin_t = np.cos(theta), np.sin(theta)
            i_new = x[0] * cos_t - x[1] * sin_t
            q_new = x[0] * sin_t + x[1] * cos_t
            x = torch.stack([i_new, q_new], dim=0)
        
        # 4. Random amplitude scaling (p=0.3)
        if torch.rand(1).item() < 0.3:
            scale = 0.8 + torch.rand(1).item() * 0.4  # [0.8, 1.2]
            x = x * scale
        
        return x


def get_dataloaders(data_path: str, batch_size: int = 256, num_workers: int = 2,
                    train_ratio: float = 0.6, val_ratio: float = 0.2,
                    augment: bool = True, seed: int = 42):
    """
    Create train/val/test DataLoaders from the RadioML dataset.
    
    Args:
        data_path: Path to RML2016.10a_dict.pkl
        batch_size: Batch size for DataLoaders
        num_workers: Number of parallel data loading workers
        train_ratio: Fraction for training
        val_ratio: Fraction for validation (rest goes to test)
        augment: Whether to augment training data
        seed: Random seed for reproducibility
        
    Returns:
        train_loader, val_loader, test_loader, label_map
    """
    X, y, snrs, label_map = load_radioml_dataset(data_path)
    
    # Normalize: zero mean, unit variance per sample
    mean = X.mean(axis=(1, 2), keepdims=True)
    std = X.std(axis=(1, 2), keepdims=True) + 1e-8
    X = (X - mean) / std
    
    # Stratified split: train / (val + test)
    test_ratio = 1.0 - train_ratio - val_ratio
    X_train, X_temp, y_train, y_temp, snr_train, snr_temp = train_test_split(
        X, y, snrs, test_size=(val_ratio + test_ratio),
        stratify=y, random_state=seed
    )
    
    # Split temp into val / test
    val_frac = val_ratio / (val_ratio + test_ratio)
    X_val, X_test, y_val, y_test, snr_val, snr_test = train_test_split(
        X_temp, y_temp, snr_temp, test_size=(1.0 - val_frac),
        stratify=y_temp, random_state=seed
    )
    
    print(f"[DATA] Train: {len(y_train)}, Val: {len(y_val)}, Test: {len(y_test)}")
    
    # Create datasets
    train_dataset = RadioMLDataset(X_train, y_train, snr_train, augment=augment)
    val_dataset = RadioMLDataset(X_val, y_val, snr_val, augment=False)
    test_dataset = RadioMLDataset(X_test, y_test, snr_test, augment=False)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    return train_loader, val_loader, test_loader, label_map
