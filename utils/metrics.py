"""
Evaluation metrics and visualization utilities.
Includes per-SNR accuracy, confusion matrix, model comparison tools.
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from collections import defaultdict

# ─── Style setup ──────────────────────────────────────────────────────────────
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def count_parameters(model):
    """Count total and trainable parameters in a model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def get_model_size_mb(model):
    """Get model size in megabytes."""
    param_size = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.nelement() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / (1024 ** 2)


def measure_inference_time(model, input_shape=(1, 2, 128), device='cpu', num_runs=1000, warmup=100):
    """
    Measure average inference time of a model.
    
    Args:
        model: PyTorch model
        input_shape: Shape of a single input
        device: 'cpu' or 'cuda'
        num_runs: Number of inference runs to average
        warmup: Number of warmup runs
        
    Returns:
        avg_time_ms: Average inference time in milliseconds
    """
    model = model.to(device)
    model.eval()
    x = torch.randn(*input_shape).to(device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
    
    if device == 'cuda':
        torch.cuda.synchronize()
    
    # Benchmark
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            start = time.perf_counter()
            _ = model(x)
            if device == 'cuda':
                torch.cuda.synchronize()
            end = time.perf_counter()
            times.append((end - start) * 1000)  # ms
    
    avg_time = np.mean(times)
    std_time = np.std(times)
    return avg_time, std_time


@torch.no_grad()
def evaluate_model(model, dataloader, device='cuda', return_predictions=False):
    """
    Evaluate model on a dataloader.
    
    Args:
        model: PyTorch model
        dataloader: DataLoader with (x, y, snr) or (x, y)
        device: Device to evaluate on
        return_predictions: Whether to return all predictions
        
    Returns:
        results: dict with 'accuracy', 'per_snr_accuracy', 'y_true', 'y_pred', 'snrs'
    """
    model = model.to(device)
    model.eval()
    
    all_preds = []
    all_labels = []
    all_snrs = []
    
    for batch in dataloader:
        if len(batch) == 3:
            x, y, snr = batch
            all_snrs.extend(snr.numpy().tolist())
        else:
            x, y = batch
        
        x, y = x.to(device), y.to(device)
        logits = model(x)
        preds = logits.argmax(dim=1)
        
        all_preds.extend(preds.cpu().numpy().tolist())
        all_labels.extend(y.cpu().numpy().tolist())
    
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    snrs_arr = np.array(all_snrs) if all_snrs else None
    
    # Overall accuracy
    overall_acc = accuracy_score(y_true, y_pred)
    
    # Per-SNR accuracy
    per_snr_acc = {}
    if snrs_arr is not None:
        unique_snrs = sorted(np.unique(snrs_arr))
        for snr in unique_snrs:
            mask = snrs_arr == snr
            if mask.sum() > 0:
                per_snr_acc[snr] = accuracy_score(y_true[mask], y_pred[mask])
    
    results = {
        'accuracy': overall_acc,
        'per_snr_accuracy': per_snr_acc,
        'y_true': y_true,
        'y_pred': y_pred,
        'snrs': snrs_arr
    }
    
    return results


def plot_confusion_matrix(y_true, y_pred, label_map, title='Confusion Matrix',
                          save_path=None, figsize=(10, 8)):
    """
    Plot a confusion matrix heatmap.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        label_map: Dict mapping index to class name
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
    """
    labels = [label_map[i] for i in sorted(label_map.keys())]
    cm = confusion_matrix(y_true, y_pred, normalize='true')
    
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=labels, yticklabels=labels, ax=ax,
                linewidths=0.5, linecolor='gray')
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[PLOT] Confusion matrix saved to {save_path}")
    plt.close()


def plot_snr_accuracy(per_snr_results: dict, title='Accuracy vs SNR',
                      save_path=None, figsize=(12, 6)):
    """
    Plot accuracy vs SNR for one or more models.
    
    Args:
        per_snr_results: dict of {model_name: {snr: accuracy}}
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p']
    colors = ['#2196F3', '#FF5722', '#4CAF50', '#9C27B0', '#FF9800']
    
    for idx, (name, snr_acc) in enumerate(per_snr_results.items()):
        snrs = sorted(snr_acc.keys())
        accs = [snr_acc[s] for s in snrs]
        
        ax.plot(snrs, accs, marker=markers[idx % len(markers)],
                color=colors[idx % len(colors)], linewidth=2,
                markersize=6, label=name, alpha=0.9)
    
    ax.set_xlabel('SNR (dB)', fontsize=12)
    ax.set_ylabel('Classification Accuracy', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='lower right')
    ax.set_ylim([0, 1.05])
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[PLOT] SNR accuracy plot saved to {save_path}")
    plt.close()


def compare_models(models_info: list, save_path=None):
    """
    Create a comparison table of models.
    
    Args:
        models_info: list of dicts with keys:
            'name', 'model', 'accuracy', 'device'
        save_path: Path to save comparison plot
    """
    print("\n" + "=" * 80)
    print(f"{'Model':<25} {'Params':>10} {'Size (MB)':>10} {'Accuracy':>10} {'Inf. Time (ms)':>15}")
    print("=" * 80)
    
    for info in models_info:
        model = info['model']
        device = info.get('device', 'cpu')
        
        total_params, _ = count_parameters(model)
        size_mb = get_model_size_mb(model)
        accuracy = info.get('accuracy', 0.0)
        
        avg_time, _ = measure_inference_time(model, device=device, num_runs=500)
        
        print(f"{info['name']:<25} {total_params:>10,} {size_mb:>10.3f} {accuracy:>10.4f} {avg_time:>15.3f}")
    
    print("=" * 80 + "\n")


def plot_training_history(history: dict, save_path=None, figsize=(14, 5)):
    """
    Plot training and validation loss/accuracy curves.
    
    Args:
        history: dict with keys 'train_loss', 'val_loss', 'train_acc', 'val_acc'
        save_path: Path to save figure
        figsize: Figure size
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss plot
    ax1.plot(epochs, history['train_loss'], 'b-', linewidth=2, label='Train Loss')
    ax1.plot(epochs, history['val_loss'], 'r-', linewidth=2, label='Val Loss')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training & Validation Loss', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Accuracy plot
    ax2.plot(epochs, history['train_acc'], 'b-', linewidth=2, label='Train Acc')
    ax2.plot(epochs, history['val_acc'], 'r-', linewidth=2, label='Val Acc')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('Training & Validation Accuracy', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[PLOT] Training history saved to {save_path}")
    plt.close()
