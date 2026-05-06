"""
Phase 2C: Post-Training Quantization
Converts the pruned student model from FP32 to INT8 for edge deployment.
Supports both dynamic and static quantization.

Usage:
    python quantize_model.py

Requirements:
    - Pruned student model in results/student/student_pruned_best.pth
    - RadioML 2016.10a dataset in data/RML2016.10a_dict.pkl
"""

import os
import sys
import json
import argparse
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.quantization as quant
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.student import StudentNet
from utils.dataset import get_dataloaders
from utils.metrics import (evaluate_model, plot_confusion_matrix, plot_snr_accuracy,
                           count_parameters, get_model_size_mb, measure_inference_time)


def parse_args():
    parser = argparse.ArgumentParser(description='Quantize Student Model')
    parser.add_argument('--data_path', type=str, default='data/RML2016.10a_dict.pkl')
    parser.add_argument('--student_path', type=str, default='results/student/student_pruned_best.pth',
                        help='Path to pruned student model (or KD model if skipping pruning)')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--save_dir', type=str, default='results/student')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--num_calibration_batches', type=int, default=50,
                        help='Number of batches for static quantization calibration')
    return parser.parse_args()


def get_model_file_size_kb(model, save_path):
    """Save model and get file size in KB."""
    torch.save(model.state_dict(), save_path)
    size_kb = os.path.getsize(save_path) / 1024
    return size_kb


class QuantizableStudentNet(nn.Module):
    """
    Quantization-aware version of StudentNet.
    Adds QuantStub/DeQuantStub for static quantization support.
    """
    
    def __init__(self, num_classes=11, in_channels=2):
        super().__init__()
        
        self.quant = quant.QuantStub()
        self.dequant = quant.DeQuantStub()
        
        # Same architecture as StudentNet
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            
            nn.Conv1d(32, 64, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            
            nn.Conv1d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )
        
        self._flat_size = self._get_flat_size(in_channels)
        
        self.classifier = nn.Sequential(
            nn.Linear(self._flat_size, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    
    def _get_flat_size(self, in_channels):
        with torch.no_grad():
            dummy = torch.randn(1, in_channels, 128)
            out = self.features(dummy)
            return out.view(1, -1).shape[1]
    
    def forward(self, x):
        x = self.quant(x)
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        x = self.dequant(x)
        return x
    
    def fuse_model(self):
        """Fuse Conv-BN-ReLU layers for better quantization."""
        # Fuse conv+bn+relu in features
        # Block 1: Conv1d(idx=0) + BN(idx=1) + ReLU(idx=2)
        torch.quantization.fuse_modules(
            self.features, ['0', '1', '2'], inplace=True
        )
        # Block 2: Conv1d(idx=3) + BN(idx=4) + ReLU(idx=5)
        torch.quantization.fuse_modules(
            self.features, ['3', '4', '5'], inplace=True
        )
        # Block 3: Conv1d(idx=7) + BN(idx=8) + ReLU(idx=9)
        torch.quantization.fuse_modules(
            self.features, ['7', '8', '9'], inplace=True
        )


def dynamic_quantization(model, save_dir):
    """
    Apply dynamic quantization to Linear layers.
    Quick and doesn't require calibration data.
    
    Args:
        model: PyTorch model (FP32)
        save_dir: Directory to save quantized model
        
    Returns:
        quantized_model: Dynamically quantized model
    """
    print("\n[QUANT] Applying Dynamic Quantization (Linear layers -> INT8)...")
    
    model_cpu = copy.deepcopy(model).cpu()
    model_cpu.eval()
    
    quantized_model = torch.quantization.quantize_dynamic(
        model_cpu,
        {nn.Linear},  # Quantize only Linear layers
        dtype=torch.qint8
    )
    
    # Save
    save_path = os.path.join(save_dir, 'student_dynamic_quant.pth')
    torch.save(quantized_model.state_dict(), save_path)
    
    return quantized_model


def static_quantization(model, train_loader, num_calibration_batches, save_dir):
    """
    Apply static quantization with calibration.
    Quantizes both Conv1d and Linear layers.
    
    Args:
        model: PyTorch model (FP32)
        train_loader: DataLoader for calibration
        num_calibration_batches: Number of batches to calibrate
        save_dir: Directory to save quantized model
        
    Returns:
        quantized_model: Statically quantized model
    """
    print("\n[QUANT] Applying Static Quantization (Conv + Linear -> INT8)...")
    
    # Create quantizable version and copy weights
    q_model = QuantizableStudentNet(num_classes=11)
    
    # Copy weights from original student
    original_state = model.state_dict()
    q_state = q_model.state_dict()
    
    # Map weights (skip quant/dequant stubs)
    for key in original_state:
        if key in q_state:
            q_state[key] = original_state[key]
    
    q_model.load_state_dict(q_state, strict=False)
    q_model.cpu()
    q_model.eval()
    
    # Fuse Conv-BN-ReLU
    print("[QUANT] Fusing Conv-BN-ReLU layers...")
    q_model.fuse_model()
    
    # Attach quantization config
    q_model.qconfig = quant.get_default_qconfig('x86')
    
    # Prepare for static quantization
    quant.prepare(q_model, inplace=True)
    
    # Calibration: run representative data through the model
    print(f"[QUANT] Calibrating with {num_calibration_batches} batches...")
    with torch.no_grad():
        for i, batch in enumerate(train_loader):
            if i >= num_calibration_batches:
                break
            if len(batch) == 3:
                x, _, _ = batch
            else:
                x, _ = batch
            q_model(x)
    
    # Convert to quantized model
    quantized_model = quant.convert(q_model, inplace=True)
    
    # Save
    save_path = os.path.join(save_dir, 'student_static_quant.pth')
    torch.save(quantized_model.state_dict(), save_path)
    
    return quantized_model


def evaluate_quantized_model(model, dataloader, device='cpu'):
    """Evaluate a quantized model (must run on CPU)."""
    model = model.cpu()
    model.eval()
    
    all_preds = []
    all_labels = []
    all_snrs = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Evaluating quantized', leave=False):
            if len(batch) == 3:
                x, y, snr = batch
                all_snrs.extend(snr.numpy().tolist())
            else:
                x, y = batch
            
            x = x.cpu()
            logits = model(x)
            preds = logits.argmax(dim=1)
            
            all_preds.extend(preds.numpy().tolist())
            all_labels.extend(y.numpy().tolist())
    
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    snrs_arr = np.array(all_snrs) if all_snrs else None
    
    from sklearn.metrics import accuracy_score
    overall_acc = accuracy_score(y_true, y_pred)
    
    per_snr_acc = {}
    if snrs_arr is not None:
        for snr in sorted(np.unique(snrs_arr)):
            mask = snrs_arr == snr
            if mask.sum() > 0:
                per_snr_acc[snr] = accuracy_score(y_true[mask], y_pred[mask])
    
    return {
        'accuracy': overall_acc,
        'per_snr_accuracy': per_snr_acc,
        'y_true': y_true,
        'y_pred': y_pred,
        'snrs': snrs_arr
    }


def main():
    args = parse_args()
    
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    print(f"\n{'='*60}")
    print(f"  PHASE 2C: Post-Training Quantization")
    print(f"{'='*60}")
    print(f"  Calibration Batches: {args.num_calibration_batches}")
    print(f"{'='*60}\n")
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Load data
    train_loader, val_loader, test_loader, label_map = get_dataloaders(
        data_path=args.data_path, batch_size=args.batch_size,
        num_workers=args.num_workers, augment=False, seed=args.seed
    )
    
    # Load student model (FP32)
    print("[QUANT] Loading student model (FP32)...")
    student_fp32 = StudentNet(num_classes=11)
    ckpt = torch.load(args.student_path, map_location='cpu')
    student_fp32.load_state_dict(ckpt['model_state_dict'])
    student_fp32.eval()
    
    # Get FP32 baseline
    fp32_size_kb = get_model_file_size_kb(
        student_fp32, os.path.join(args.save_dir, 'student_fp32_temp.pth')
    )
    fp32_results = evaluate_quantized_model(student_fp32, test_loader, device='cpu')
    fp32_time, _ = measure_inference_time(student_fp32, device='cpu', num_runs=500)
    
    print(f"\n[FP32 Baseline]")
    print(f"  Accuracy: {fp32_results['accuracy']:.4f}")
    print(f"  Size: {fp32_size_kb:.1f} KB")
    print(f"  Inference: {fp32_time:.3f} ms")
    
    # ─── Dynamic Quantization ────────────────────────────────────────────────
    dyn_model = dynamic_quantization(student_fp32, args.save_dir)
    dyn_size_kb = get_model_file_size_kb(
        dyn_model, os.path.join(args.save_dir, 'student_dynamic_quant.pth')
    )
    dyn_results = evaluate_quantized_model(dyn_model, test_loader, device='cpu')
    dyn_time, _ = measure_inference_time(dyn_model, device='cpu', num_runs=500)
    
    print(f"\n[Dynamic Quantization]")
    print(f"  Accuracy: {dyn_results['accuracy']:.4f} (diff = {dyn_results['accuracy'] - fp32_results['accuracy']:+.4f})")
    print(f"  Size: {dyn_size_kb:.1f} KB ({fp32_size_kb/dyn_size_kb:.1f}x smaller)")
    print(f"  Inference: {dyn_time:.3f} ms ({fp32_time/dyn_time:.1f}x faster)")
    
    # ─── Static Quantization ─────────────────────────────────────────────────
    try:
        static_model = static_quantization(
            student_fp32, train_loader, args.num_calibration_batches, args.save_dir
        )
        static_size_kb = get_model_file_size_kb(
            static_model, os.path.join(args.save_dir, 'student_static_quant.pth')
        )
        static_results = evaluate_quantized_model(static_model, test_loader, device='cpu')
        static_time, _ = measure_inference_time(static_model, device='cpu', num_runs=500)
        
        print(f"\n[Static Quantization]")
        print(f"  Accuracy: {static_results['accuracy']:.4f} (diff = {static_results['accuracy'] - fp32_results['accuracy']:+.4f})")
        print(f"  Size: {static_size_kb:.1f} KB ({fp32_size_kb/static_size_kb:.1f}x smaller)")
        print(f"  Inference: {static_time:.3f} ms ({fp32_time/static_time:.1f}x faster)")
        
        has_static = True
    except Exception as e:
        print(f"\n[WARN] Static quantization failed: {e}")
        print("[WARN] Continuing with dynamic quantization only.")
        has_static = False
    
    # ─── Summary ─────────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  QUANTIZATION SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Model':<25} {'Accuracy':>10} {'Size (KB)':>10} {'Inf. (ms)':>10} {'Speedup':>8}")
    print(f"  {'-'*63}")
    print(f"  {'FP32 (baseline)':<25} {fp32_results['accuracy']:>10.4f} {fp32_size_kb:>10.1f} {fp32_time:>10.3f} {'1.0x':>8}")
    print(f"  {'Dynamic INT8':<25} {dyn_results['accuracy']:>10.4f} {dyn_size_kb:>10.1f} {dyn_time:>10.3f} {fp32_time/dyn_time:>7.1f}x")
    if has_static:
        print(f"  {'Static INT8':<25} {static_results['accuracy']:>10.4f} {static_size_kb:>10.1f} {static_time:>10.3f} {fp32_time/static_time:>7.1f}x")
    print(f"{'='*70}\n")
    
    # Pick best quantized model
    if has_static and static_results['accuracy'] >= dyn_results['accuracy'] - 0.01:
        best_quant = 'static'
        best_results = static_results
        best_size = static_size_kb
    else:
        best_quant = 'dynamic'
        best_results = dyn_results
        best_size = dyn_size_kb
    
    # Plots
    plot_confusion_matrix(
        best_results['y_true'], best_results['y_pred'], label_map,
        title=f'Student ({best_quant.title()} INT8) — Confusion Matrix',
        save_path=os.path.join(args.save_dir, 'quantized_confusion_matrix.png')
    )
    
    plot_snr_accuracy(
        {f'Student ({best_quant.title()} INT8)': best_results['per_snr_accuracy']},
        title=f'Student ({best_quant.title()} INT8) — Accuracy vs SNR',
        save_path=os.path.join(args.save_dir, 'quantized_snr_accuracy.png')
    )
    
    # Save results
    results_json = {
        'fp32_baseline': {
            'accuracy': float(fp32_results['accuracy']),
            'size_kb': float(fp32_size_kb),
            'inference_ms': float(fp32_time)
        },
        'dynamic_quantization': {
            'accuracy': float(dyn_results['accuracy']),
            'size_kb': float(dyn_size_kb),
            'inference_ms': float(dyn_time),
            'per_snr_accuracy': {str(k): float(v) for k, v in dyn_results['per_snr_accuracy'].items()}
        },
        'best_method': best_quant
    }
    if has_static:
        results_json['static_quantization'] = {
            'accuracy': float(static_results['accuracy']),
            'size_kb': float(static_size_kb),
            'inference_ms': float(static_time),
            'per_snr_accuracy': {str(k): float(v) for k, v in static_results['per_snr_accuracy'].items()}
        }
    
    with open(os.path.join(args.save_dir, 'quantization_results.json'), 'w') as f:
        json.dump(results_json, f, indent=2)
    
    print(f"[DONE] Quantization results saved to {args.save_dir}/")


if __name__ == '__main__':
    main()
