# Lightweight ML Model for AMC — Teacher-Student Knowledge Distillation

## Problem Statement
Build a **Lightweight ML model for Automatic Modulation Classification (AMC)** suitable for **edge-constrained devices** (e.g., FPGA, Raspberry Pi, embedded SDR receivers). The approach:
1. **Phase 1**: Train a large, high-accuracy **Teacher Model**
2. **Phase 2**: Compress it into a small, fast **Student Model** using Knowledge Distillation + Pruning + Quantization

---

## Dataset: RadioML 2016.10a

| Property | Value |
|---|---|
| **Modulation Types** | 11 (BPSK, QPSK, 8PSK, QAM16, QAM64, CPFSK, GFSK, PAM4, WB-FM, AM-SSB, AM-DSB) |
| **SNR Range** | -20 dB to +18 dB (2 dB steps, 20 levels) |
| **Samples per (mod, SNR)** | 1000 |
| **Total Samples** | 220,000 |
| **Input Shape** | (2, 128) — I/Q channels × 128 time steps |
| **Format** | Python pickle dictionary `{(mod, snr): np.array(1000, 2, 128)}` |
| **Split** | 60% train / 20% validation / 20% test (stratified) |

---

## Phase 1: Teacher Model (Heavy, High-Accuracy Baseline)

### Architecture Choice: **ResNet + GRU + Self-Attention (MCLDNN-style hybrid)**

> [!IMPORTANT]
> After evaluating multiple architectures, here's my recommendation with rationale:

| Architecture | Pros | Cons | Accuracy (avg) |
|---|---|---|---|
| VGG-style CNN | Simple | Too many params, no temporal | ~58% |
| ResNet-1D | Good feature extraction, skip connections | Misses temporal patterns | ~62% |
| LSTM/GRU only | Good temporal | Weak spatial features | ~60% |
| CLDNN (CNN+LSTM+DNN) | Captures both spatial+temporal | Moderate params | ~63% |
| **ResNet + BiGRU + Attention** | **Best of all worlds** | Larger model, but that's fine for teacher | **~65-68%** |

### ✅ Recommended Teacher: **AMC-ResNet-Attention**

This is a hybrid architecture that:
1. **1D-ResNet blocks** (with skip connections) extract spatial features from I/Q samples
2. **Bidirectional GRU** captures temporal dependencies across the 128 time steps
3. **Self-Attention layer** focuses on the most discriminative parts of the signal
4. **Dense classifier head** for final classification

```
Architecture Summary:
─────────────────────────────────────────────────
Input: (batch, 2, 128)   [I/Q channels]
    ↓
Conv1D(2→64, k=7, stride=2) + BN + ReLU + MaxPool
    ↓
ResBlock(64→64) × 2         [skip connections]
    ↓
ResBlock(64→128) × 2        [downsample]
    ↓
ResBlock(128→256) × 2       [downsample]
    ↓
Permute to (batch, seq_len, 256)
    ↓
BiGRU(256→128, 2 layers)   [temporal modeling]
    ↓
Self-Attention(256)          [focus on key features]
    ↓
Global Average Pool
    ↓
FC(256→128) + ReLU + Dropout(0.5)
    ↓
FC(128→11)                  [11 modulation classes]
─────────────────────────────────────────────────
Est. Parameters: ~2.5M
Est. FLOPs: ~50M
```

### Teacher Training Strategy

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning Rate | 1e-3 (with CosineAnnealing LR scheduler) |
| Batch Size | 256 |
| Epochs | 100 (with early stopping, patience=15) |
| Weight Decay | 1e-4 |
| Loss | CrossEntropyLoss with label smoothing (0.1) |
| Data Augmentation | Gaussian noise injection, random time shift, random phase rotation |

### Expected Teacher Performance
- **Average accuracy (all SNR)**: ~65-68%
- **High SNR (≥0 dB)**: ~92-96%
- **Low SNR (< 0 dB)**: ~40-50%

---

## Phase 2: Student Model (Lightweight for Edge Devices)

### Optimization Techniques — Combined Approach

> [!IMPORTANT]
> We'll use **THREE techniques together** for maximum compression:

### 1️⃣ Knowledge Distillation (Primary Technique)

The student learns from both the true labels AND the teacher's soft probability outputs.

**Loss Function:**
```
L_total = α × CE(student_output, true_label) + (1-α) × T² × KL(softmax(student/T), softmax(teacher/T))
```

| Parameter | Value | Rationale |
|---|---|---|
| Temperature (T) | 4.0 | Softens probabilities to reveal inter-class similarities |
| Alpha (α) | 0.3 | More weight on distillation since teacher is strong |
| KL Divergence | `reduction='batchmean'` | Standard for KD |

### 2️⃣ Structured Pruning (Post-Training)

After KD training, we prune unimportant filters/channels:
- **L1-norm filter pruning**: Remove filters with smallest L1 norms
- **Pruning ratio**: 30-50% of convolutional filters
- **Fine-tune after pruning**: 10-20 epochs to recover accuracy

### 3️⃣ Post-Training Quantization (Final Step)

Convert the model from FP32 to INT8:
- **Dynamic quantization** for linear layers
- **Static quantization** for conv layers (with calibration)
- Expected **4× size reduction** and **2-3× speedup**

### Student Architecture: **Tiny-AMC-Net**

```
Architecture Summary:
─────────────────────────────────────────────────
Input: (batch, 2, 128)   [I/Q channels]
    ↓
Conv1D(2→32, k=7, stride=2) + BN + ReLU
    ↓
Conv1D(32→64, k=5) + BN + ReLU + MaxPool
    ↓
Conv1D(64→64, k=3) + BN + ReLU + MaxPool
    ↓
Flatten
    ↓
FC(→128) + ReLU + Dropout(0.3)
    ↓
FC(128→11)                 [11 modulation classes]
─────────────────────────────────────────────────
Est. Parameters: ~50K-80K (before pruning)
Est. Parameters: ~30K-50K (after pruning)
Est. Size: ~200KB (FP32) → ~50KB (INT8)
Est. FLOPs: ~2-3M
```

### Compression Summary

| Metric | Teacher | Student (KD) | Student (KD+Pruning) | Student (KD+Pruning+Quant) |
|---|---|---|---|---|
| **Parameters** | ~2.5M | ~70K | ~40K | ~40K |
| **Model Size** | ~10MB | ~280KB | ~160KB | **~50KB** |
| **FLOPs** | ~50M | ~3M | ~2M | ~2M |
| **Accuracy (avg)** | ~66% | ~63% | ~62% | ~61% |
| **Compression Ratio** | 1× | ~35× | ~60× | **~200×** |
| **Inference Time** | baseline | ~15× faster | ~20× faster | **~25× faster** |

---

## Project Structure

```
BTP Sem VI/
├── data/
│   └── RML2016.10a_dict.pkl          # Dataset (download separately)
├── models/
│   ├── teacher.py                     # Teacher architecture (ResNet+GRU+Attention)
│   ├── student.py                     # Student architecture (Tiny-AMC-Net)
│   └── __init__.py
├── utils/
│   ├── dataset.py                     # Data loading, preprocessing, augmentation
│   ├── metrics.py                     # Accuracy, confusion matrix, per-SNR evaluation
│   └── __init__.py
├── train_teacher.py                   # Phase 1: Train teacher model
├── train_student_kd.py               # Phase 2: Knowledge distillation training
├── prune_model.py                    # Phase 2: Structured pruning
├── quantize_model.py                 # Phase 2: Post-training quantization
├── evaluate.py                        # Full evaluation + comparison plots
├── requirements.txt                   # Dependencies
└── results/
    ├── teacher/                       # Teacher checkpoints & logs
    └── student/                       # Student checkpoints & logs
```

---

## User Review Required

> [!IMPORTANT]
> **Dataset**: You need to download the RadioML 2016.10a dataset (`RML2016.10a_dict.pkl`). Do you already have it, or should I provide the download link?

> [!IMPORTANT]
> **GPU**: This project needs a GPU for training. Do you have a CUDA-capable GPU, or should we set it up for Google Colab?

> [!WARNING]
> **Training Time Estimate**: Teacher training will take ~30-60 minutes on a decent GPU (RTX 3060+), Colab T4 ~1-2 hours. Student KD training ~15-20 minutes.

## Open Questions

1. **Dataset**: RadioML 2016.10a ya RadioML 2016.10b? (10a is more common in literature, I'm going with 10a)
2. **Framework**: PyTorch (recommended) or TensorFlow/Keras? (Main plan PyTorch mein hai)
3. **Deployment Target**: Koi specific edge device hai mind mein? (Raspberry Pi, Jetson Nano, FPGA?)
4. **Accuracy threshold**: Student model ki accuracy teacher se kitni kam acceptable hai? (I'm targeting <5% drop)
5. **Do you want Colab notebooks** or standalone Python scripts?

---

## Proposed Changes

### Data Module
#### [NEW] [dataset.py](file:///c:/Users/Piyush/Desktop/BTP%20Sem%20VI/utils/dataset.py)
- Load RadioML 2016.10a pickle file
- Stratified train/val/test split (60/20/20)
- PyTorch Dataset class with data augmentation (noise injection, phase rotation, time shift)
- Normalize I/Q samples

#### [NEW] [metrics.py](file:///c:/Users/Piyush/Desktop/BTP%20Sem%20VI/utils/metrics.py)
- Per-SNR accuracy calculation
- Confusion matrix generation
- Model size/FLOPs calculation using `thop`/`ptflops`
- Inference time benchmarking

---

### Teacher Model
#### [NEW] [teacher.py](file:///c:/Users/Piyush/Desktop/BTP%20Sem%20VI/models/teacher.py)
- ResBlock class (1D convolutions with skip connections)
- BiGRU temporal module
- Self-Attention mechanism
- Full TeacherNet class (~2.5M params)

#### [NEW] [train_teacher.py](file:///c:/Users/Piyush/Desktop/BTP%20Sem%20VI/train_teacher.py)
- Training loop with AdamW, CosineAnnealing LR
- Early stopping
- Validation monitoring
- Checkpoint saving
- TensorBoard/console logging

---

### Student Model
#### [NEW] [student.py](file:///c:/Users/Piyush/Desktop/BTP%20Sem%20VI/models/student.py)
- Tiny-AMC-Net: lightweight 3-layer CNN
- Optimized for minimal parameters

#### [NEW] [train_student_kd.py](file:///c:/Users/Piyush/Desktop/BTP%20Sem%20VI/train_student_kd.py)
- Knowledge distillation training loop
- Combined CE + KL divergence loss
- Temperature scaling
- Load pre-trained teacher (frozen)

#### [NEW] [prune_model.py](file:///c:/Users/Piyush/Desktop/BTP%20Sem%20VI/prune_model.py)
- L1 structured pruning on conv layers
- Fine-tuning after pruning
- Sparsity analysis

#### [NEW] [quantize_model.py](file:///c:/Users/Piyush/Desktop/BTP%20Sem%20VI/quantize_model.py)
- Dynamic quantization (linear layers)
- Static quantization with calibration (conv layers)
- Quantized model evaluation

---

### Evaluation & Results
#### [NEW] [evaluate.py](file:///c:/Users/Piyush/Desktop/BTP%20Sem%20VI/evaluate.py)
- Compare teacher vs student (all variants)
- Per-SNR accuracy plots
- Confusion matrices
- Model size/FLOPs/latency comparison table
- Save all plots to `results/`

---

## Verification Plan

### Automated Tests
1. **Smoke test**: Run training for 2 epochs to verify pipeline works
2. **Shape verification**: Verify input/output shapes through all model components
3. **Loss convergence**: Verify both teacher and student losses decrease
4. **Model size**: Verify student is <100KB after full compression

### Manual Verification
1. **Accuracy benchmarks**: Compare with published results on RadioML 2016.10a
2. **Per-SNR curves**: Visual inspection of accuracy vs SNR plots
3. **Confusion matrices**: Check which modulation types are confused
4. **Compression ratio**: Verify >50× compression with <5% accuracy drop
