"""
Phase 2B: Structured Pruning of Student Model
Removes unimportant convolutional filters based on L1-norm magnitude.
Fine-tunes the pruned model to recover accuracy.

Usage:
    python prune_model.py

Requirements:
    - Trained student model in results/student/student_kd_best.pth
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
import torch.nn.utils.prune as prune
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.student import StudentNet
from utils.dataset import get_dataloaders
from utils.metrics import (evaluate_model, plot_confusion_matrix, plot_snr_accuracy,
                           count_parameters, get_model_size_mb, plot_training_history)


def parse_args():
    parser = argparse.ArgumentParser(description='Prune Student Model')
    parser.add_argument('--data_path', type=str, default='data/RML2016.10a_dict.pkl')
    parser.add_argument('--student_path', type=str, default='results/student/student_kd_best.pth')
    parser.add_argument('--prune_ratio', type=float, default=0.4,
                        help='Fraction of filters to prune (0.0 to 1.0)')
    parser.add_argument('--finetune_epochs', type=int, default=30,
                        help='Epochs to fine-tune after pruning')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=5e-4,
                        help='Fine-tuning learning rate (lower than initial)')
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--save_dir', type=str, default='results/student')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=2)
    return parser.parse_args()


def apply_structured_pruning(model, prune_ratio):
    """
    Apply L1-norm structured pruning to all Conv1d layers.
    Removes entire filters (output channels) with the smallest L1 norms.
    
    Args:
        model: PyTorch model
        prune_ratio: Fraction of filters to prune
        
    Returns:
        model: Pruned model
        pruning_stats: Dict with pruning statistics
    """
    print(f"\n[PRUNE] Applying structured pruning (ratio={prune_ratio:.0%})...")
    
    pruned_layers = []
    total_filters_before = 0
    total_filters_pruned = 0
    
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv1d):
            # L1 structured pruning on output channels (dim=0)
            num_filters = module.weight.shape[0]
            num_prune = int(num_filters * prune_ratio)
            
            if num_prune > 0 and num_filters > num_prune:
                prune.ln_structured(module, name='weight', amount=prune_ratio, n=1, dim=0)
                
                total_filters_before += num_filters
                total_filters_pruned += num_prune
                
                pruned_layers.append({
                    'layer': name,
                    'filters_before': num_filters,
                    'filters_pruned': num_prune,
                    'filters_after': num_filters - num_prune
                })
                
                print(f"  {name}: {num_filters} -> {num_filters - num_prune} filters "
                      f"(pruned {num_prune})")
    
    stats = {
        'prune_ratio': prune_ratio,
        'total_filters_before': total_filters_before,
        'total_filters_pruned': total_filters_pruned,
        'layers_pruned': len(pruned_layers),
        'layer_details': pruned_layers
    }
    
    return model, stats


def count_sparsity(model):
    """Count the sparsity (percentage of zero weights) in the model."""
    total = 0
    zeros = 0
    for name, param in model.named_parameters():
        if 'weight' in name:
            total += param.numel()
            zeros += (param == 0).sum().item()
    
    sparsity = zeros / total if total > 0 else 0
    return sparsity, zeros, total


def make_pruning_permanent(model):
    """Remove pruning re-parameterization to make pruning permanent."""
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv1d):
            try:
                prune.remove(module, 'weight')
            except ValueError:
                pass  # No pruning mask on this layer
    return model


def finetune(model, train_loader, val_loader, args, device):
    """Fine-tune the pruned model to recover accuracy."""
    print(f"\n[FINETUNE] Fine-tuning pruned model for {args.finetune_epochs} epochs...")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.finetune_epochs, eta_min=1e-6)
    
    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': []
    }
    
    best_val_acc = 0.0
    patience_counter = 0
    
    for epoch in range(1, args.finetune_epochs + 1):
        # Train
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f'Finetune E{epoch}', leave=False)
        for batch in pbar:
            if len(batch) == 3:
                x, y, _ = batch
            else:
                x, y = batch
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            
            running_loss += loss.item() * x.size(0)
            _, predicted = logits.max(1)
            total += y.size(0)
            correct += predicted.eq(y).sum().item()
        
        train_loss = running_loss / total
        train_acc = correct / total
        
        # Validate
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                if len(batch) == 3:
                    x, y, _ = batch
                else:
                    x, y = batch
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits, y)
                val_loss += loss.item() * x.size(0)
                _, predicted = logits.max(1)
                val_total += y.size(0)
                val_correct += predicted.eq(y).sum().item()
        
        val_loss = val_loss / val_total
        val_acc = val_correct / val_total
        
        scheduler.step()
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        print(f"  Finetune [{epoch:2d}/{args.finetune_epochs}] "
              f"Train: {train_acc:.4f} | Val: {val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
                'epoch': epoch
            }, os.path.join(args.save_dir, 'student_pruned_best.pth'))
            print(f"    * Best pruned model saved! (Val Acc: {val_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"  [EARLY STOP] at epoch {epoch}")
                break
    
    return model, history, best_val_acc


def main():
    args = parse_args()
    
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"\n{'='*60}")
    print(f"  PHASE 2B: Structured Pruning")
    print(f"{'='*60}")
    print(f"  Device: {device}")
    print(f"  Prune Ratio: {args.prune_ratio:.0%}")
    print(f"  Fine-tune Epochs: {args.finetune_epochs}")
    print(f"{'='*60}\n")
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Load data
    train_loader, val_loader, test_loader, label_map = get_dataloaders(
        data_path=args.data_path, batch_size=args.batch_size,
        num_workers=args.num_workers, augment=True, seed=args.seed
    )
    
    # Load student model
    print("[PRUNE] Loading student model...")
    student = StudentNet(num_classes=11).to(device)
    ckpt = torch.load(args.student_path, map_location=device)
    student.load_state_dict(ckpt['model_state_dict'])
    
    params_before, _ = count_parameters(student)
    size_before = get_model_size_mb(student)
    
    # Evaluate before pruning
    results_before = evaluate_model(student, test_loader, device=device)
    print(f"[PRUNE] Before pruning: Acc={results_before['accuracy']:.4f}, "
          f"Params={params_before:,}, Size={size_before:.3f}MB")
    
    # Apply pruning
    student, pruning_stats = apply_structured_pruning(student, args.prune_ratio)
    
    # Check sparsity
    sparsity, zeros, total_weights = count_sparsity(student)
    print(f"\n[PRUNE] Model sparsity: {sparsity:.1%} ({zeros:,}/{total_weights:,} weights are zero)")
    
    # Evaluate right after pruning (before fine-tuning)
    results_after_prune = evaluate_model(student, test_loader, device=device)
    print(f"[PRUNE] After pruning (no finetune): Acc={results_after_prune['accuracy']:.4f}")
    
    # Fine-tune
    student, ft_history, best_ft_acc = finetune(student, train_loader, val_loader, args, device)
    
    # Load best fine-tuned model (hooks are still applied to 'student' so loading works)
    ckpt = torch.load(os.path.join(args.save_dir, 'student_pruned_best.pth'), map_location=device)
    student.load_state_dict(ckpt['model_state_dict'])
    
    # Make pruning permanent
    student = make_pruning_permanent(student)
    
    # Save the permanent model so downstream scripts can load it without hooks
    torch.save({
        'model_state_dict': student.state_dict(),
        'val_acc': best_ft_acc
    }, os.path.join(args.save_dir, 'student_pruned_best.pth'))
    
    params_after, _ = count_parameters(student)
    size_after = get_model_size_mb(student)
    
    # Final evaluation
    results_final = evaluate_model(student, test_loader, device=device)
    
    print(f"\n{'='*60}")
    print(f"  Pruning Results Summary")
    print(f"{'='*60}")
    print(f"  Before:  Acc={results_before['accuracy']:.4f}, Params={params_before:,}, Size={size_before:.3f}MB")
    print(f"  Pruned:  Acc={results_after_prune['accuracy']:.4f} (no finetune)")
    print(f"  Final:   Acc={results_final['accuracy']:.4f}, Params={params_after:,}, Size={size_after:.3f}MB")
    print(f"  Sparsity: {sparsity:.1%}")
    print(f"{'='*60}\n")
    
    # Plots
    plot_training_history(ft_history, save_path=os.path.join(args.save_dir, 'prune_finetune_history.png'))
    
    plot_confusion_matrix(
        results_final['y_true'], results_final['y_pred'], label_map,
        title=f'Student (Pruned {args.prune_ratio:.0%}) — Confusion Matrix',
        save_path=os.path.join(args.save_dir, 'pruned_confusion_matrix.png')
    )
    
    plot_snr_accuracy(
        {'Student (Pruned)': results_final['per_snr_accuracy']},
        title='Student (Pruned) — Accuracy vs SNR',
        save_path=os.path.join(args.save_dir, 'pruned_snr_accuracy.png')
    )
    
    # Save results
    results_json = {
        'before_pruning': {
            'accuracy': float(results_before['accuracy']),
            'parameters': int(params_before),
            'size_mb': float(size_before)
        },
        'after_pruning_no_finetune': {
            'accuracy': float(results_after_prune['accuracy'])
        },
        'after_pruning_finetuned': {
            'accuracy': float(results_final['accuracy']),
            'parameters': int(params_after),
            'size_mb': float(size_after),
            'best_val_accuracy': float(best_ft_acc)
        },
        'pruning_config': {
            'prune_ratio': args.prune_ratio,
            'finetune_epochs': args.finetune_epochs,
            'sparsity': float(sparsity)
        },
        'per_snr_accuracy': {str(k): float(v) for k, v in results_final['per_snr_accuracy'].items()}
    }
    with open(os.path.join(args.save_dir, 'pruning_results.json'), 'w') as f:
        json.dump(results_json, f, indent=2)
    
    print(f"[DONE] Pruning results saved to {args.save_dir}/")


if __name__ == '__main__':
    main()
