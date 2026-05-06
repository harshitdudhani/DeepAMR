"""
Full Evaluation & Comparison Script
Compares Teacher, Student (KD), Student (Pruned), Student (Quantized) models.
Generates comprehensive comparison plots and tables.

Usage:
    python evaluate.py

Requirements:
    - All trained models in results/ directory
    - RadioML 2016.10a dataset in data/RML2016.10a_dict.pkl
"""

import os
import sys
import json
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.teacher import TeacherNet
from models.student import StudentNet
from utils.dataset import get_dataloaders
from utils.metrics import (evaluate_model, plot_confusion_matrix, plot_snr_accuracy,
                           count_parameters, get_model_size_mb, measure_inference_time)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate and Compare All Models')
    parser.add_argument('--data_path', type=str, default='data/RML2016.10a_dict.pkl')
    parser.add_argument('--teacher_path', type=str, default='results/teacher/teacher_best.pth')
    parser.add_argument('--student_kd_path', type=str, default='results/student/student_kd_best.pth')
    parser.add_argument('--student_pruned_path', type=str, default='results/student/student_pruned_best.pth')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--save_dir', type=str, default='results')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=2)
    return parser.parse_args()


def load_model_safe(ModelClass, path, device, num_classes=11):
    """Load a model checkpoint safely."""
    model = ModelClass(num_classes=num_classes).to(device)
    if os.path.exists(path):
        ckpt = torch.load(path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        model.eval()
        return model, True
    else:
        print(f"  [SKIP] {path} not found")
        return model, False


def main():
    args = parse_args()
    
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"\n{'='*70}")
    print(f"  COMPREHENSIVE MODEL EVALUATION & COMPARISON")
    print(f"{'='*70}")
    print(f"  Device: {device}\n")
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Load data
    _, _, test_loader, label_map = get_dataloaders(
        data_path=args.data_path, batch_size=args.batch_size,
        num_workers=args.num_workers, augment=False, seed=args.seed
    )
    
    # ─── Load and evaluate all models ────────────────────────────────────────
    models_info = {}
    all_snr_results = {}
    
    # Teacher
    print("[EVAL] Evaluating Teacher (AMC-ResNet-Attention)...")
    teacher, loaded = load_model_safe(TeacherNet, args.teacher_path, device)
    if loaded:
        results = evaluate_model(teacher, test_loader, device=device)
        total_p, _ = count_parameters(teacher)
        size_mb = get_model_size_mb(teacher)
        inf_time, _ = measure_inference_time(teacher, device='cpu', num_runs=300)
        
        models_info['Teacher'] = {
            'accuracy': results['accuracy'],
            'parameters': total_p,
            'size_mb': size_mb,
            'inference_ms': inf_time,
            'results': results
        }
        all_snr_results['Teacher'] = results['per_snr_accuracy']
        print(f"  Accuracy: {results['accuracy']:.4f} | Params: {total_p:,} | Size: {size_mb:.3f}MB")
    
    # Student (KD only)
    print("\n[EVAL] Evaluating Student (KD)...")
    student_kd, loaded = load_model_safe(StudentNet, args.student_kd_path, device)
    if loaded:
        results = evaluate_model(student_kd, test_loader, device=device)
        total_p, _ = count_parameters(student_kd)
        size_mb = get_model_size_mb(student_kd)
        inf_time, _ = measure_inference_time(student_kd, device='cpu', num_runs=300)
        
        models_info['Student (KD)'] = {
            'accuracy': results['accuracy'],
            'parameters': total_p,
            'size_mb': size_mb,
            'inference_ms': inf_time,
            'results': results
        }
        all_snr_results['Student (KD)'] = results['per_snr_accuracy']
        print(f"  Accuracy: {results['accuracy']:.4f} | Params: {total_p:,} | Size: {size_mb:.3f}MB")
    
    # Student (Pruned)
    print("\n[EVAL] Evaluating Student (Pruned)...")
    student_pruned, loaded = load_model_safe(StudentNet, args.student_pruned_path, device)
    if loaded:
        results = evaluate_model(student_pruned, test_loader, device=device)
        total_p, _ = count_parameters(student_pruned)
        size_mb = get_model_size_mb(student_pruned)
        inf_time, _ = measure_inference_time(student_pruned, device='cpu', num_runs=300)
        
        models_info['Student (Pruned)'] = {
            'accuracy': results['accuracy'],
            'parameters': total_p,
            'size_mb': size_mb,
            'inference_ms': inf_time,
            'results': results
        }
        all_snr_results['Student (Pruned)'] = results['per_snr_accuracy']
        print(f"  Accuracy: {results['accuracy']:.4f} | Params: {total_p:,} | Size: {size_mb:.3f}MB")
    
    if len(models_info) == 0:
        print("\n[ERROR] No models found! Train models first.")
        return
    
    # ─── Comparison Table ────────────────────────────────────────────────────
    teacher_acc = models_info.get('Teacher', {}).get('accuracy', 0)
    teacher_params = models_info.get('Teacher', {}).get('parameters', 1)
    teacher_size = models_info.get('Teacher', {}).get('size_mb', 1)
    teacher_time = models_info.get('Teacher', {}).get('inference_ms', 1)
    
    print(f"\n{'='*90}")
    print(f"  {'Model':<20} {'Accuracy':>10} {'Params':>12} {'Size (MB)':>10} {'Inf (ms)':>10} {'Compress':>10} {'Acc Drop':>10}")
    print(f"  {'-'*82}")
    
    for name, info in models_info.items():
        compress = teacher_params / info['parameters'] if info['parameters'] > 0 else 0
        acc_drop = info['accuracy'] - teacher_acc
        
        print(f"  {name:<20} {info['accuracy']:>10.4f} {info['parameters']:>12,} "
              f"{info['size_mb']:>10.3f} {info['inference_ms']:>10.3f} "
              f"{compress:>9.1f}x {acc_drop:>+10.4f}")
    
    print(f"{'='*90}\n")
    
    # ─── SNR Accuracy Comparison Plot ────────────────────────────────────────
    if all_snr_results:
        plot_snr_accuracy(
            all_snr_results,
            title='All Models — Accuracy vs SNR Comparison',
            save_path=os.path.join(args.save_dir, 'comparison_snr_accuracy.png'),
            figsize=(14, 7)
        )
    
    # ─── Bar Chart: Parameters & Size Comparison ─────────────────────────────
    if len(models_info) > 1:
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        names = list(models_info.keys())
        colors = ['#2196F3', '#FF5722', '#4CAF50', '#9C27B0']
        
        # Accuracy
        accs = [models_info[n]['accuracy'] for n in names]
        bars = axes[0].bar(names, accs, color=colors[:len(names)], alpha=0.85, edgecolor='white', linewidth=1.5)
        axes[0].set_ylabel('Accuracy', fontsize=12)
        axes[0].set_title('Classification Accuracy', fontsize=13, fontweight='bold')
        axes[0].set_ylim([0, 1])
        for bar, acc in zip(bars, accs):
            axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                        f'{acc:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        axes[0].tick_params(axis='x', rotation=15)
        
        # Parameters (log scale)
        params = [models_info[n]['parameters'] for n in names]
        bars = axes[1].bar(names, params, color=colors[:len(names)], alpha=0.85, edgecolor='white', linewidth=1.5)
        axes[1].set_ylabel('Parameters', fontsize=12)
        axes[1].set_title('Model Parameters', fontsize=13, fontweight='bold')
        axes[1].set_yscale('log')
        for bar, p in zip(bars, params):
            axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() * 1.1,
                        f'{p:,}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        axes[1].tick_params(axis='x', rotation=15)
        
        # Size
        sizes = [models_info[n]['size_mb'] for n in names]
        bars = axes[2].bar(names, sizes, color=colors[:len(names)], alpha=0.85, edgecolor='white', linewidth=1.5)
        axes[2].set_ylabel('Size (MB)', fontsize=12)
        axes[2].set_title('Model Size', fontsize=13, fontweight='bold')
        for bar, s in zip(bars, sizes):
            axes[2].text(bar.get_x() + bar.get_width()/2., bar.get_height() + max(sizes)*0.02,
                        f'{s:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        axes[2].tick_params(axis='x', rotation=15)
        
        plt.suptitle('Model Comparison', fontsize=15, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(args.save_dir, 'comparison_bar_charts.png'),
                    dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[PLOT] Bar charts saved to {args.save_dir}/comparison_bar_charts.png")
    
    # ─── Confusion Matrices Side by Side ─────────────────────────────────────
    n_models = len(models_info)
    if n_models > 0:
        fig, axes = plt.subplots(1, n_models, figsize=(8*n_models, 7))
        if n_models == 1:
            axes = [axes]
        
        labels = [label_map[i] for i in sorted(label_map.keys())]
        
        for idx, (name, info) in enumerate(models_info.items()):
            from sklearn.metrics import confusion_matrix
            cm = confusion_matrix(info['results']['y_true'], info['results']['y_pred'], normalize='true')
            sns.heatmap(cm, annot=True, fmt='.2f', cmap='Blues',
                       xticklabels=labels, yticklabels=labels, ax=axes[idx],
                       linewidths=0.5, linecolor='gray', cbar=False)
            axes[idx].set_title(f'{name}\nAcc: {info["accuracy"]:.4f}', fontsize=12, fontweight='bold')
            axes[idx].set_xlabel('Predicted')
            if idx == 0:
                axes[idx].set_ylabel('True')
            axes[idx].tick_params(axis='x', rotation=45)
        
        plt.suptitle('Confusion Matrix Comparison', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(args.save_dir, 'comparison_confusion_matrices.png'),
                    dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[PLOT] Confusion matrices saved to {args.save_dir}/comparison_confusion_matrices.png")
    
    # ─── Save comprehensive results ──────────────────────────────────────────
    comprehensive = {}
    for name, info in models_info.items():
        comprehensive[name] = {
            'accuracy': float(info['accuracy']),
            'parameters': int(info['parameters']),
            'size_mb': float(info['size_mb']),
            'inference_ms': float(info['inference_ms']),
            'per_snr_accuracy': {str(k): float(v) for k, v in info['results']['per_snr_accuracy'].items()}
        }
    
    with open(os.path.join(args.save_dir, 'comprehensive_comparison.json'), 'w') as f:
        json.dump(comprehensive, f, indent=2)
    
    print(f"\n[DONE] All comparison results saved to {args.save_dir}/")
    print(f"  - comparison_snr_accuracy.png")
    print(f"  - comparison_bar_charts.png")
    print(f"  - comparison_confusion_matrices.png")
    print(f"  - comprehensive_comparison.json")


if __name__ == '__main__':
    main()
