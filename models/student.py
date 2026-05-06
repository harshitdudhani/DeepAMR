"""
Student Model: Tiny-AMC-Net
A lightweight CNN architecture designed for edge-constrained devices.
To be trained via Knowledge Distillation from the Teacher model.

Architecture:
    Input (2, 128) → 3 Conv1D layers → Flatten → FC → 11 classes
    
Estimated: ~70K parameters (before pruning)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class StudentNet(nn.Module):
    """
    Tiny-AMC-Net: Lightweight student model for modulation classification.
    
    Designed for:
        - Minimal parameters (~70K)
        - Low FLOPs (~3M)
        - Edge deployment (Raspberry Pi, FPGA, embedded SDR)
        - Knowledge distillation training from TeacherNet
    
    Architecture:
        Conv1D(2→32, k=7) → BN → ReLU
        Conv1D(32→64, k=5) → BN → ReLU → MaxPool
        Conv1D(64→64, k=3) → BN → ReLU → MaxPool
        Flatten → FC(→128) → ReLU → Dropout → FC(→11)
    
    Input: (batch, 4, 128) — 4 channels (I, Q, Amp, Phase), 128 time steps
    Output: (batch, 11) — 11 modulation classes
    """
    
    def __init__(self, num_classes=11, in_channels=4):
        super().__init__()
        
        # ─── Feature Extractor ───────────────────────────────────────────
        self.features = nn.Sequential(
            # Block 1: capture initial patterns
            nn.Conv1d(in_channels, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            
            # Block 2: deepen features
            nn.Conv1d(32, 64, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            
            # Block 3: final feature extraction
            nn.Conv1d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )
        
        # Calculate flattened size dynamically
        self._flat_size = self._get_flat_size(in_channels)
        
        # ─── Classifier Head ────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(self._flat_size, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _get_flat_size(self, in_channels):
        """Calculate flattened feature size by doing a forward pass."""
        with torch.no_grad():
            dummy = torch.randn(1, in_channels, 128)
            out = self.features(dummy)
            return out.view(1, -1).shape[1]
    
    def _init_weights(self):
        """Kaiming init for conv, Xavier for linear."""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Args:
            x: (batch, 2, 128) — I/Q signal samples
        Returns:
            logits: (batch, num_classes)
        """
        x = self.features(x)
        x = x.view(x.size(0), -1)  # Flatten
        logits = self.classifier(x)
        return logits


def get_student_model(num_classes=11, device='cuda'):
    """Helper to create and move student model to device."""
    model = StudentNet(num_classes=num_classes)
    model = model.to(device)
    
    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[STUDENT] Tiny-AMC-Net")
    print(f"[STUDENT] Total parameters: {total_params:,}")
    print(f"[STUDENT] Trainable parameters: {trainable_params:,}")
    print(f"[STUDENT] Device: {device}\n")
    
    return model


if __name__ == '__main__':
    # Quick test
    model = StudentNet(num_classes=11)
    x = torch.randn(4, 2, 128)
    out = model(x)
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters:   {sum(p.numel() for p in model.parameters()):,}")
