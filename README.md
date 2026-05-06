# DeepAMR — Edge-Optimized Automatic Modulation Classification

A deep learning pipeline for **Automatic Modulation Recognition (AMR)** targeting edge deployment. This project implements a teacher-student knowledge distillation framework with structured pruning and quantization for efficient inference on resource-constrained devices.

## Overview

The pipeline consists of four stages:

1. **Teacher Training** — A high-capacity ResNet-GRU-Attention model trained on the RadioML 2016.10a dataset
2. **Knowledge Distillation** — Compresses the teacher into a lightweight Tiny-AMC-Net student model
3. **Structured Pruning** — Removes redundant filters to reduce model size and FLOPs
4. **Quantization** — INT8 static/dynamic quantization for edge deployment

## Project Structure

```
DeepAMR/
├── models/
│   ├── teacher.py          # ResNet-GRU-Attention teacher model
│   └── student.py          # Tiny-AMC-Net student model
├── utils/
│   ├── dataset.py          # RadioML 2016.10a data loading & preprocessing
│   └── metrics.py          # Evaluation metrics & visualization
├── results/
│   ├── teacher/            # Teacher model checkpoints & results
│   └── student/            # Student model checkpoints & results
├── train_teacher.py        # Teacher training script
├── train_student_kd.py     # Knowledge distillation training
├── prune_model.py          # Structured pruning pipeline
├── quantize_model.py       # INT8 quantization pipeline
├── evaluate.py             # Model evaluation & comparison
├── download_dataset.py     # Dataset download utility
├── demo.py                 # Interactive demo
├── requirements.txt        # Python dependencies
├── run_pipeline.ps1        # Full pipeline automation (PowerShell)
└── run_all.ps1             # Quick run script
```

## Setup

### Prerequisites
- Python 3.10+
- CUDA-capable GPU (recommended)

### Installation

```bash
pip install -r requirements.txt
```

### Dataset

Download the RadioML 2016.10a dataset:

```bash
python download_dataset.py
```

## Usage

### Run Full Pipeline

```powershell
.\run_pipeline.ps1
```

### Individual Steps

```bash
# 1. Train teacher model
python train_teacher.py

# 2. Train student via knowledge distillation
python train_student_kd.py

# 3. Prune the student model
python prune_model.py

# 4. Quantize the pruned model
python quantize_model.py

# 5. Evaluate all models
python evaluate.py
```

### Demo

```bash
python demo.py
```

## Results

The pipeline achieves significant model compression while maintaining high classification accuracy across 11 modulation types (8PSK, AM-DSB, AM-SSB, BPSK, CPFSK, GFSK, PAM4, QAM16, QAM64, QPSK, WBFM).

## Authors

- Piyush Singhal
- Harshit Dudhani

## License

This project is part of a B.Tech Project (BTP) — Semester VI.
