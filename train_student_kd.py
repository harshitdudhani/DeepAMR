"""
Phase 2A: Train Student Model via Knowledge Distillation
Transfers knowledge from the trained Teacher to a lightweight Student model.

The student learns from:
    1. Hard labels (ground truth) — Focal Loss
    2. Soft labels (teacher's softened predictions) — KL Divergence loss

Combined loss: L = α * Focal(student, y_true) + (1-α) * T² * KL(student_soft, teacher_soft)

Improvements v2:
    - Mixup augmentation for better generalization
    - Focal Loss for hard example mining
    - Warmup + ReduceLROnPlateau for adaptive learning
    - Longer training with more patience

Usage:
    python train_student_kd.py

Requirements:
    - Trained teacher model in results/teacher/teacher_best.pth
    - RadioML 2016.10a dataset in data/RML2016.10a_dict.pkl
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

from models.teacher import TeacherNet
from models.student import get_student_model
from utils.dataset import get_dataloaders
from utils.metrics import (evaluate_model, plot_confusion_matrix, plot_snr_accuracy,
                           plot_training_history, count_parameters, get_model_size_mb)


class FocalLoss(nn.Module):
    """
    Focal Loss: down-weights easy examples, focuses on hard ones.
    FL(p) = -(1 - p)^gamma * log(p)
    """
    
    def __init__(self, gamma=2.0, num_classes=11):
        super().__init__()
        self.gamma = gamma
        self.num_classes = num_classes
    
    def forward(self, logits, targets):
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        
        # One-hot encode targets
        with torch.no_grad():
            one_hot = torch.zeros_like(logits)
            one_hot.scatter_(1, targets.unsqueeze(1), 1.0)
        
        focal_weight = (1.0 - probs) ** self.gamma
        loss = -focal_weight * one_hot * log_probs
        return loss.sum(dim=-1).mean()


class KnowledgeDistillationLoss(nn.Module):
    """
    Combined loss for Knowledge Distillation with Focal Loss.
    
    L_total = α * Focal(student_logits, y_true) + (1-α) * T² * KL(student_soft, teacher_soft)
    
    Args:
        temperature: Softmax temperature for softening probabilities (default: 4.0)
        alpha: Weight for hard label loss (default: 0.3)
        focal_gamma: Focal loss gamma (default: 2.0)
    """
    
    def __init__(self, temperature=4.0, alpha=0.3, focal_gamma=2.0):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.focal_loss = FocalLoss(gamma=focal_gamma)
        self.kl_loss = nn.KLDivLoss(reduction='batchmean')
    
    def forward(self, student_logits, teacher_logits, labels):
        """
        Args:
            student_logits: Raw logits from student model (B, C)
            teacher_logits: Raw logits from teacher model (B, C)
            labels: Ground truth labels (B,)
        Returns:
            total_loss: Combined distillation loss
            ce_loss_val: Hard label loss component
            kd_loss_val: Soft label (distillation) loss component
        """
        # 1. Hard label loss (Focal Loss instead of standard CE)
        focal_loss_val = self.focal_loss(student_logits, labels)
        
        # 2. Soft label loss (KL Divergence with temperature scaling)
        student_soft = F.log_softmax(student_logits / self.temperature, dim=-1)
        teacher_soft = F.softmax(teacher_logits / self.temperature, dim=-1)
        kd_loss_val = self.kl_loss(student_soft, teacher_soft) * (self.temperature ** 2)
        
        # Combined loss
        total_loss = self.alpha * focal_loss_val + (1 - self.alpha) * kd_loss_val
        
        return total_loss, focal_loss_val.item(), kd_loss_val.item()


def mixup_data(x, y, alpha=0.4):
    """
    Apply Mixup augmentation: blend two random samples.
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam, index


def parse_args():
    parser = argparse.ArgumentParser(description='Train Student Model via Knowledge Distillation')
    parser.add_argument('--data_path', type=str, default='data/RML2016.10a_dict.pkl',
                        help='Path to RadioML 2016.10a dataset')
    parser.add_argument('--teacher_path', type=str, default='results/teacher/teacher_best.pth',
                        help='Path to trained teacher checkpoint')
    parser.add_argument('--epochs', type=int, default=150,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Training batch size')
    parser.add_argument('--lr', type=float, default=5e-4,
                        help='Initial learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='AdamW weight decay')
    parser.add_argument('--temperature', type=float, default=4.0,
                        help='KD temperature')
    parser.add_argument('--alpha', type=float, default=0.3,
                        help='Weight for hard label loss (1-alpha for soft)')
    parser.add_argument('--patience', type=int, default=25,
                        help='Early stopping patience')
    parser.add_argument('--save_dir', type=str, default='results/student',
                        help='Directory to save checkpoints and plots')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--num_workers', type=int, default=2,
                        help='DataLoader workers')
    parser.add_argument('--mixup_alpha', type=float, default=0.3,
                        help='Mixup interpolation alpha (0 = disabled)')
    parser.add_argument('--focal_gamma', type=float, default=2.0,
                        help='Focal loss gamma (0 = standard CE)')
    parser.add_argument('--warmup_epochs', type=int, default=5,
                        help='Number of warmup epochs')
    return parser.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch_kd(student, teacher, train_loader, criterion, optimizer, device, mixup_alpha=0.3):
    """Train student for one epoch using knowledge distillation with Mixup."""
    student.train()
    teacher.eval()  # Teacher is always in eval mode
    
    running_loss = 0.0
    running_ce = 0.0
    running_kd = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc='KD Training', leave=False)
    for batch in pbar:
        if len(batch) == 3:
            x, y, _ = batch
        else:
            x, y = batch
        
        x, y = x.to(device), y.to(device)
        
        # Apply Mixup
        if mixup_alpha > 0:
            mixed_x, y_a, y_b, lam, index = mixup_data(x, y, mixup_alpha)
            
            # Get teacher predictions on mixed data
            with torch.no_grad():
                teacher_logits = teacher(mixed_x)
            
            # Get student predictions on mixed data
            student_logits = student(mixed_x)
            
            # KD loss for both mixed labels, weighted by lambda
            loss_a, ce_a, kd_a = criterion(student_logits, teacher_logits, y_a)
            loss_b, ce_b, kd_b = criterion(student_logits, teacher_logits, y_b)
            loss = lam * loss_a + (1 - lam) * loss_b
            ce_val = lam * ce_a + (1 - lam) * ce_b
            kd_val = lam * kd_a + (1 - lam) * kd_b
        else:
            # No mixup
            with torch.no_grad():
                teacher_logits = teacher(x)
            student_logits = student(x)
            loss, ce_val, kd_val = criterion(student_logits, teacher_logits, y)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=5.0)
        optimizer.step()
        
        running_loss += loss.item() * x.size(0)
        running_ce += ce_val * x.size(0)
        running_kd += kd_val * x.size(0)
        
        # Track accuracy on original (non-mixed) data
        with torch.no_grad():
            orig_logits = student(x)
            _, predicted = orig_logits.max(1)
        total += y.size(0)
        correct += predicted.eq(y).sum().item()
        
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{correct/total:.4f}',
            'ce': f'{ce_val:.4f}',
            'kd': f'{kd_val:.4f}'
        })
    
    return running_loss/total, correct/total, running_ce/total, running_kd/total


@torch.no_grad()
def validate_kd(student, val_loader, device):
    """Validate student model (standard accuracy, no KD loss)."""
    student.eval()
    correct = 0
    total = 0
    running_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    
    for batch in val_loader:
        if len(batch) == 3:
            x, y, _ = batch
        else:
            x, y = batch
        
        x, y = x.to(device), y.to(device)
        logits = student(x)
        loss = criterion(logits, y)
        
        running_loss += loss.item() * x.size(0)
        _, predicted = logits.max(1)
        total += y.size(0)
        correct += predicted.eq(y).sum().item()
    
    return running_loss / total, correct / total


def main():
    args = parse_args()
    set_seed(args.seed)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"\n{'='*60}")
    print(f"  PHASE 2A: Knowledge Distillation Training")
    print(f"{'='*60}")
    print(f"  Device: {device}")
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  Temperature: {args.temperature}")
    print(f"  Alpha (hard label weight): {args.alpha}")
    print(f"  Epochs: {args.epochs}")
    print(f"{'='*60}\n")
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Load data
    train_loader, val_loader, test_loader, label_map = get_dataloaders(
        data_path=args.data_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        augment=True,
        seed=args.seed
    )
    
    # ─── Load Teacher ────────────────────────────────────────────────────────
    print("[KD] Loading trained teacher model...")
    teacher = TeacherNet(num_classes=11).to(device)
    checkpoint = torch.load(args.teacher_path, map_location=device)
    teacher.load_state_dict(checkpoint['model_state_dict'])
    teacher.eval()
    # Freeze teacher
    for param in teacher.parameters():
        param.requires_grad = False
    
    teacher_params, _ = count_parameters(teacher)
    print(f"[KD] Teacher loaded: {teacher_params:,} params, Val Acc: {checkpoint.get('val_acc', 'N/A')}")
    
    # ─── Create Student ──────────────────────────────────────────────────────
    student = get_student_model(num_classes=11, device=device)
    student_params, _ = count_parameters(student)
    compression = teacher_params / student_params
    print(f"[KD] Compression ratio: {compression:.1f}x ({teacher_params:,} -> {student_params:,})")
    
    # Loss, optimizer, scheduler
    criterion = KnowledgeDistillationLoss(
        temperature=args.temperature, alpha=args.alpha, focal_gamma=args.focal_gamma
    )
    print(f"  [LOSS] Using Focal Loss (gamma={args.focal_gamma}) + KL Divergence")
    
    optimizer = optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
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
    
    print("\n[KD] Starting knowledge distillation training...\n")
    start_time = time.time()
    
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        
        # Warmup: linearly increase LR for the first few epochs
        if epoch <= args.warmup_epochs:
            warmup_lr = args.lr * (epoch / args.warmup_epochs)
            for param_group in optimizer.param_groups:
                param_group['lr'] = warmup_lr
        
        train_loss, train_acc, ce_loss, kd_loss = train_one_epoch_kd(
            student, teacher, train_loader, criterion, optimizer, device,
            mixup_alpha=args.mixup_alpha
        )
        val_loss, val_acc = validate_kd(student, val_loader, device)
        
        # Update scheduler (after warmup)
        if epoch > args.warmup_epochs:
            scheduler.step(val_acc)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        epoch_time = time.time() - epoch_start
        
        print(f"Epoch [{epoch:3d}/{args.epochs}] "
              f"Loss: {train_loss:.4f} (CE:{ce_loss:.4f} KD:{kd_loss:.4f}) | "
              f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | "
              f"Time: {epoch_time:.1f}s")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': student.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
                'label_map': label_map,
                'args': vars(args)
            }
            torch.save(checkpoint, os.path.join(args.save_dir, 'student_kd_best.pth'))
            print(f"  * New best student model! (Val Acc: {val_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\n[EARLY STOP] No improvement for {args.patience} epochs.")
                break
    
    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"  KD Training Complete!")
    print(f"  Best Epoch: {best_epoch}")
    print(f"  Best Val Accuracy: {best_val_acc:.4f}")
    print(f"  Total Time: {total_time/60:.1f} minutes")
    print(f"{'='*60}\n")
    
    # ─── Evaluation ──────────────────────────────────────────────────────────
    print("[EVAL] Loading best student model for evaluation...")
    checkpoint = torch.load(os.path.join(args.save_dir, 'student_kd_best.pth'), map_location=device)
    student.load_state_dict(checkpoint['model_state_dict'])
    
    results = evaluate_model(student, test_loader, device=device)
    
    print(f"\n[TEST] Student Test Accuracy: {results['accuracy']:.4f}")
    print(f"[TEST] Per-SNR Accuracy:")
    for snr, acc in sorted(results['per_snr_accuracy'].items()):
        print(f"  SNR {snr:+5.0f} dB: {acc:.4f}")
    
    # ─── Plots ───────────────────────────────────────────────────────────────
    plot_training_history(history, save_path=os.path.join(args.save_dir, 'kd_training_history.png'))
    
    plot_confusion_matrix(
        results['y_true'], results['y_pred'], label_map,
        title='Student (KD) — Confusion Matrix (All SNR)',
        save_path=os.path.join(args.save_dir, 'kd_confusion_matrix.png')
    )
    
    plot_snr_accuracy(
        {'Student (KD)': results['per_snr_accuracy']},
        title='Student (KD) — Accuracy vs SNR',
        save_path=os.path.join(args.save_dir, 'kd_snr_accuracy.png')
    )
    
    # Save results
    results_json = {
        'test_accuracy': float(results['accuracy']),
        'best_val_accuracy': float(best_val_acc),
        'best_epoch': best_epoch,
        'total_training_time_minutes': total_time / 60,
        'per_snr_accuracy': {str(k): float(v) for k, v in results['per_snr_accuracy'].items()},
        'total_parameters': int(student_params),
        'model_size_mb': float(get_model_size_mb(student)),
        'compression_ratio': float(compression),
        'kd_temperature': args.temperature,
        'kd_alpha': args.alpha,
    }
    with open(os.path.join(args.save_dir, 'kd_results.json'), 'w') as f:
        json.dump(results_json, f, indent=2)
    
    print(f"\n[DONE] All KD results saved to {args.save_dir}/")


if __name__ == '__main__':
    main()
