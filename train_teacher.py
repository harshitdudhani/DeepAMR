"""
Phase 1: Train the Teacher Model (AMC-ResNet-Attention)
Trains a heavy baseline model on RadioML 2016.10a dataset.

Improvements v2:
    - Mixup augmentation for better generalization
    - Focal Loss to focus on hard-to-classify samples
    - Warmup + ReduceLROnPlateau for adaptive learning rate
    - Longer training with more patience

Usage:
    python train_teacher.py

Requirements:
    - RadioML 2016.10a dataset in data/RML2016.10a_dict.pkl
    - CUDA-capable GPU (RTX 3050 6GB is sufficient)
"""

import os
import sys
import json
import argparse
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.teacher import get_teacher_model
from utils.dataset import get_dataloaders
from utils.metrics import evaluate_model, plot_confusion_matrix, plot_snr_accuracy, plot_training_history


def parse_args():
    parser = argparse.ArgumentParser(description='Train Teacher Model for AMC')
    parser.add_argument('--data_path', type=str, default='data/RML2016.10a_dict.pkl',
                        help='Path to RadioML 2016.10a dataset')
    parser.add_argument('--epochs', type=int, default=200,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Training batch size')
    parser.add_argument('--lr', type=float, default=5e-4,
                        help='Initial learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='AdamW weight decay')
    parser.add_argument('--patience', type=int, default=30,
                        help='Early stopping patience')
    parser.add_argument('--save_dir', type=str, default='results/teacher',
                        help='Directory to save checkpoints and plots')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--num_workers', type=int, default=2,
                        help='DataLoader workers')
    parser.add_argument('--label_smoothing', type=float, default=0.1,
                        help='Label smoothing factor')
    parser.add_argument('--mixup_alpha', type=float, default=0.4,
                        help='Mixup interpolation alpha (0 = disabled)')
    parser.add_argument('--focal_gamma', type=float, default=2.0,
                        help='Focal loss gamma (0 = standard CE)')
    parser.add_argument('--warmup_epochs', type=int, default=5,
                        help='Number of warmup epochs')
    return parser.parse_args()


def set_seed(seed):
    """Set random seed for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class FocalLoss(nn.Module):
    """
    Focal Loss: down-weights easy examples, focuses on hard ones.
    FL(p) = -alpha * (1 - p)^gamma * log(p)
    
    When gamma=0, this is equivalent to standard CrossEntropy.
    When gamma>0, easy examples (high p) get very low loss.
    """
    
    def __init__(self, gamma=2.0, label_smoothing=0.1, num_classes=11):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.num_classes = num_classes
    
    def forward(self, logits, targets):
        # Apply label smoothing manually
        with torch.no_grad():
            smooth_targets = torch.zeros_like(logits)
            smooth_targets.fill_(self.label_smoothing / (self.num_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)
        
        # Compute log probabilities
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        
        # Focal weight: (1 - p)^gamma
        focal_weight = (1.0 - probs) ** self.gamma
        
        # Focal loss with label smoothing
        loss = -focal_weight * smooth_targets * log_probs
        return loss.sum(dim=-1).mean()


def mixup_data(x, y, alpha=0.4):
    """
    Apply Mixup augmentation: blend two random samples.
    
    Args:
        x: Input batch (B, C, T)
        y: Labels (B,)
        alpha: Beta distribution parameter (higher = more mixing)
    
    Returns:
        mixed_x: Blended inputs
        y_a, y_b: Original labels of the two samples
        lam: Mixing coefficient
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Compute loss for mixup: weighted combination of losses for both labels."""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def train_one_epoch(model, train_loader, criterion, optimizer, device, mixup_alpha=0.4, min_snr=None):
    """Train for one epoch with Mixup augmentation."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc='Training', leave=False)
    for batch in pbar:
        if len(batch) == 3:
            x, y, snrs = batch
        else:
            x, y = batch
            snrs = None
            
        if min_snr is not None and snrs is not None:
            mask = snrs >= min_snr
            if mask.sum() == 0:
                continue
            x, y = x[mask], y[mask]
        
        x, y = x.to(device), y.to(device)
        
        # Apply Mixup
        if mixup_alpha > 0:
            mixed_x, y_a, y_b, lam = mixup_data(x, y, mixup_alpha)
            logits = model(mixed_x)
            loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
        else:
            logits = model(x)
            loss = criterion(logits, y)
        
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        
        optimizer.step()
        
        running_loss += loss.item() * x.size(0)
        # For accuracy tracking, use original (non-mixed) predictions
        with torch.no_grad():
            orig_logits = model(x)
            _, predicted = orig_logits.max(1)
        total += y.size(0)
        correct += predicted.eq(y).sum().item()
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{correct/total:.4f}'})
    
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def validate(model, val_loader, criterion, device):
    """Validate the model."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for batch in val_loader:
        if len(batch) == 3:
            x, y, _ = batch
        else:
            x, y = batch
        
        x, y = x.to(device), y.to(device)
        
        logits = model(x)
        loss = criterion(logits, y)
        
        running_loss += loss.item() * x.size(0)
        _, predicted = logits.max(1)
        total += y.size(0)
        correct += predicted.eq(y).sum().item()
    
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def main():
    args = parse_args()
    set_seed(args.seed)
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"  PHASE 1: Training Teacher Model (AMC-ResNet-Attention)")
    print(f"{'='*60}")
    print(f"  Device: {device}")
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  Learning Rate: {args.lr}")
    print(f"{'='*60}\n")
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Load data
    train_loader, val_loader, test_loader, label_map = get_dataloaders(
        data_path=args.data_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        augment=True,
        seed=args.seed
    )
    
    # Create model
    model = get_teacher_model(num_classes=11, device=device)
    
    # Loss, optimizer, scheduler
    # Focal Loss (replaces standard CrossEntropy)
    if args.focal_gamma > 0:
        criterion = FocalLoss(gamma=args.focal_gamma, label_smoothing=args.label_smoothing)
        print(f"  [LOSS] Using Focal Loss (gamma={args.focal_gamma})")
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
        print(f"  [LOSS] Using standard CrossEntropy")
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # ReduceLROnPlateau: drops LR when val accuracy plateaus
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=8, 
                                  min_lr=1e-6, verbose=True)
    
    print(f"  [MIXUP] alpha={args.mixup_alpha}")
    print(f"  [WARMUP] {args.warmup_epochs} epochs")
    
    # Training history
    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': []
    }
    
    # Early stopping
    best_val_acc = 0.0
    patience_counter = 0
    best_epoch = 0
    
    print("\n[TRAIN] Starting training...\n")
    start_time = time.time()
    
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        
        # Warmup: linearly increase LR for the first few epochs
        if epoch <= args.warmup_epochs:
            warmup_lr = args.lr * (epoch / args.warmup_epochs)
            for param_group in optimizer.param_groups:
                param_group['lr'] = warmup_lr
                
        # Curriculum Learning: First 50 epochs on SNR >= 0
        current_min_snr = 0.0 if epoch <= 50 else None
        
        # Train with Mixup
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            mixup_alpha=args.mixup_alpha, min_snr=current_min_snr
        )
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # Update scheduler (after warmup)
        if epoch > args.warmup_epochs:
            scheduler.step(val_acc)
        
        # Record history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        epoch_time = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"Epoch [{epoch:3d}/{args.epochs}] "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
              f"LR: {current_lr:.6f} | Time: {epoch_time:.1f}s")
        
        # Check for improvement
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0
            
            # Save best model
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
                'label_map': label_map,
                'args': vars(args)
            }
            torch.save(checkpoint, os.path.join(args.save_dir, 'teacher_best.pth'))
            print(f"  * New best model saved! (Val Acc: {val_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\n[EARLY STOP] No improvement for {args.patience} epochs. Stopping.")
                break
    
    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"  Training Complete!")
    print(f"  Best Epoch: {best_epoch}")
    print(f"  Best Val Accuracy: {best_val_acc:.4f}")
    print(f"  Total Time: {total_time/60:.1f} minutes")
    print(f"{'='*60}\n")
    
    # ─── Evaluation on Test Set ──────────────────────────────────────────────
    print("[EVAL] Loading best model for evaluation...")
    checkpoint = torch.load(os.path.join(args.save_dir, 'teacher_best.pth'), map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    results = evaluate_model(model, test_loader, device=device)
    
    print(f"\n[TEST] Overall Test Accuracy: {results['accuracy']:.4f}")
    print(f"[TEST] Per-SNR Accuracy:")
    for snr, acc in sorted(results['per_snr_accuracy'].items()):
        print(f"  SNR {snr:+5.0f} dB: {acc:.4f}")
    
    # ─── Save Plots ──────────────────────────────────────────────────────────
    # Training history
    plot_training_history(history, save_path=os.path.join(args.save_dir, 'training_history.png'))
    
    # Confusion matrix (all SNR)
    plot_confusion_matrix(
        results['y_true'], results['y_pred'], label_map,
        title='Teacher Model — Confusion Matrix (All SNR)',
        save_path=os.path.join(args.save_dir, 'confusion_matrix_all.png')
    )
    
    # Confusion matrix (high SNR only: >= 10 dB)
    if results['snrs'] is not None:
        high_snr_mask = results['snrs'] >= 10
        if high_snr_mask.sum() > 0:
            plot_confusion_matrix(
                results['y_true'][high_snr_mask],
                results['y_pred'][high_snr_mask],
                label_map,
                title='Teacher Model — Confusion Matrix (SNR ≥ 10 dB)',
                save_path=os.path.join(args.save_dir, 'confusion_matrix_high_snr.png')
            )
    
    # SNR accuracy plot
    plot_snr_accuracy(
        {'Teacher (AMC-ResNet-Attention)': results['per_snr_accuracy']},
        title='Teacher Model — Accuracy vs SNR',
        save_path=os.path.join(args.save_dir, 'snr_accuracy.png')
    )
    
    # Save results to JSON
    results_json = {
        'test_accuracy': float(results['accuracy']),
        'best_val_accuracy': float(best_val_acc),
        'best_epoch': best_epoch,
        'total_training_time_minutes': total_time / 60,
        'per_snr_accuracy': {str(k): float(v) for k, v in results['per_snr_accuracy'].items()},
        'total_parameters': sum(p.numel() for p in model.parameters()),
        'args': vars(args)
    }
    with open(os.path.join(args.save_dir, 'results.json'), 'w') as f:
        json.dump(results_json, f, indent=2)
    
    print(f"\n[DONE] All results saved to {args.save_dir}/")
    print(f"  - teacher_best.pth (model checkpoint)")
    print(f"  - training_history.png")
    print(f"  - confusion_matrix_all.png")
    print(f"  - confusion_matrix_high_snr.png")
    print(f"  - snr_accuracy.png")
    print(f"  - results.json")


if __name__ == '__main__':
    main()
