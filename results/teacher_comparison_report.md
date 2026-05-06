# Teacher Model Upgrade Results

We upgraded the Teacher model (AMC-ResNet-Attention) with the following techniques:
1. **Mixup Augmentation** (alpha=0.4)
2. **Focal Loss** (gamma=2.0) to focus on hard examples
3. **Longer Training** (200 epochs max) with ReduceLROnPlateau and Warmup

## Performance Comparison

| Metric | Baseline Teacher | Upgraded Teacher | Improvement |
|--------|------------------|------------------|-------------|
| **Overall Accuracy** | 56.91% | 57.43% | **+0.52%** |
