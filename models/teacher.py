"""
Teacher Model: AMC-ResNet-Attention
A hybrid deep learning architecture for Automatic Modulation Classification.
Combines 1D-ResNet blocks + Bidirectional GRU + Self-Attention.

Architecture:
    Input (2, 128) → ResNet Feature Extraction → BiGRU Temporal Modeling 
    → Self-Attention → Classification Head → 11 classes
    
Estimated: ~2.5M parameters
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock1D(nn.Module):
    """
    Squeeze-and-Excitation Block for 1D signals.
    Adaptively recalibrates channel-wise feature responses.
    """
    def __init__(self, channels, reduction=4):
        super().__init__()
        # Ensure minimum of 8 channels for reduction
        reduced_channels = max(8, channels // reduction)
        self.fc1 = nn.Linear(channels, reduced_channels)
        self.fc2 = nn.Linear(reduced_channels, channels)
        
    def forward(self, x):
        b, c, _ = x.size()
        # Squeeze: Global Average Pooling (B, C)
        y = x.mean(dim=-1)
        # Excitation
        y = F.relu(self.fc1(y))
        y = torch.sigmoid(self.fc2(y)).view(b, c, 1)
        # Scale
        return x * y


class ResBlock1D(nn.Module):
    """1D Residual Block with skip connection."""
    
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.se = SEBlock1D(out_channels)
        
        self.downsample = downsample
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        identity = x
        
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity
        out = self.relu(out)
        return out


class SelfAttention(nn.Module):
    """
    Scaled Dot-Product Self-Attention mechanism.
    Allows the model to focus on the most discriminative time steps.
    """
    
    def __init__(self, hidden_dim):
        super().__init__()
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.scale = hidden_dim ** 0.5
        self.layer_norm = nn.LayerNorm(hidden_dim)
    
    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, hidden_dim)
        Returns:
            out: (batch, seq_len, hidden_dim)
        """
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)
        
        # Attention scores
        attn_weights = torch.bmm(Q, K.transpose(1, 2)) / self.scale
        attn_weights = F.softmax(attn_weights, dim=-1)
        
        # Weighted sum
        attn_output = torch.bmm(attn_weights, V)
        
        # Residual + LayerNorm
        out = self.layer_norm(attn_output + x)
        return out


class TeacherNet(nn.Module):
    """
    AMC-ResNet-Attention: Heavy baseline teacher model for modulation classification.
    
    Architecture:
        1. Initial Conv1D feature extraction
        2. Stack of ResBlocks (64 → 128 → 256 channels)
        3. Bidirectional GRU for temporal modeling
        4. Self-Attention for focusing on discriminative features
        5. Global Average Pooling + Classification head
    
    Input: (batch, 4, 128) — 4 channels (I, Q, Amp, Phase), 128 time steps
    Output: (batch, 11) — 11 modulation classes
    """
    
    def __init__(self, num_classes=11, in_channels=4):
        super().__init__()
        
        # ─── Stage 1: Initial Feature Extraction ─────────────────────────
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        )
        
        # ─── Stage 2: ResNet Backbone ────────────────────────────────────
        self.layer1 = nn.Sequential(
            ResBlock1D(64, 64),
            ResBlock1D(64, 64)
        )
        self.layer2 = nn.Sequential(
            ResBlock1D(64, 128, stride=2),
            ResBlock1D(128, 128)
        )
        self.layer3 = nn.Sequential(
            ResBlock1D(128, 256, stride=2),
            ResBlock1D(256, 256)
        )
        
        # ─── Stage 3: Temporal Modeling (BiGRU) ──────────────────────────
        self.gru = nn.GRU(
            input_size=256,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )
        
        # BiGRU output: 128 * 2 = 256
        self.gru_output_dim = 256
        
        # ─── Stage 4: Self-Attention ─────────────────────────────────────
        self.attention = SelfAttention(self.gru_output_dim)
        
        # ─── Stage 5: Classification Head ────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(self.gru_output_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Kaiming initialization for conv layers, Xavier for linear layers."""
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
        # ResNet feature extraction: (B, 2, 128) → (B, 256, L)
        x = self.stem(x)        # (B, 64, 32)
        x = self.layer1(x)      # (B, 64, 32)
        x = self.layer2(x)      # (B, 128, 16)
        x = self.layer3(x)      # (B, 256, 8)
        
        # Prepare for GRU: (B, 256, L) → (B, L, 256)
        x = x.permute(0, 2, 1)
        
        # BiGRU temporal modeling: (B, L, 256) → (B, L, 256)
        x, _ = self.gru(x)
        
        # Self-Attention: (B, L, 256) → (B, L, 256)
        x = self.attention(x)
        
        # Global Average Pooling: (B, L, 256) → (B, 256)
        x = x.mean(dim=1)
        
        # Classification: (B, 256) → (B, num_classes)
        logits = self.classifier(x)
        
        return logits


def get_teacher_model(num_classes=11, device='cuda'):
    """Helper to create and move teacher model to device."""
    model = TeacherNet(num_classes=num_classes)
    model = model.to(device)
    
    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[TEACHER] AMC-ResNet-Attention")
    print(f"[TEACHER] Total parameters: {total_params:,}")
    print(f"[TEACHER] Trainable parameters: {trainable_params:,}")
    print(f"[TEACHER] Device: {device}\n")
    
    return model


if __name__ == '__main__':
    # Quick test
    model = TeacherNet(num_classes=11)
    x = torch.randn(4, 4, 128)
    out = model(x)
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters:   {sum(p.numel() for p in model.parameters()):,}")
