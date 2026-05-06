import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import os

# Create directory if needed
os.makedirs('results', exist_ok=True)

def draw_architecture_diagram():
    fig, ax = plt.subplots(figsize=(8, 12))
    ax.axis('off')
    
    # Define blocks
    blocks = [
        ("Input Signal\n(4 channels, 128 samples)", '#E3F2FD'),
        ("1D-ResBlock 1\n+ SE Attention (64 filters)", '#BBDEFB'),
        ("1D-ResBlock 2\n+ SE Attention (128 filters)", '#90CAF9'),
        ("1D-ResBlock 3\n+ SE Attention (256 filters)", '#64B5F6'),
        ("Bidirectional GRU\n(128 units per direction)", '#42A5F5'),
        ("Self-Attention Mechanism\n(Temporal Weighting)", '#2196F3'),
        ("Global Average Pooling", '#1E88E5'),
        ("Dense (128 units) + ReLU\n+ Dropout (0.5)", '#1976D2'),
        ("Output / Classification Head\n(11 Classes)", '#1565C0')
    ]
    
    y_start = 0.95
    box_height = 0.08
    box_width = 0.7
    spacing = 0.11
    
    for i, (text, color) in enumerate(blocks):
        y = y_start - i * spacing
        
        # Draw box
        rect = patches.FancyBboxPatch(
            (0.15, y - box_height/2), box_width, box_height,
            boxstyle="round,pad=0.02",
            facecolor=color, edgecolor='black', linewidth=1.5
        )
        ax.add_patch(rect)
        
        # Add text
        ax.text(0.5, y, text, ha='center', va='center', 
                fontsize=11, fontweight='bold', color='black' if i < 6 else 'white')
        
        # Draw arrow to next block
        if i < len(blocks) - 1:
            ax.annotate('', xy=(0.5, y - box_height/2 - 0.01), 
                        xytext=(0.5, y - box_height/2 - spacing + box_height + 0.01),
                        arrowprops=dict(facecolor='black', shrink=0.05, width=2, headwidth=8))

    plt.title("AMC-ResNet-Attention (Teacher Architecture)", fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('results/teacher_architecture_diagram.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Generated Teacher Architecture Diagram")

def draw_dataset_distribution():
    classes = ['8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64', 'QPSK', 'WBFM']
    # 220,000 total samples / 11 classes = 20,000 each
    counts = [20000] * 11
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars = ax.bar(classes, counts, color='#4CAF50', edgecolor='black', linewidth=1)
    
    # Add values on top of bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 500,
                f'{int(height):,}',
                ha='center', va='bottom', fontweight='bold')
                
    ax.set_ylabel('Number of Samples', fontsize=12, fontweight='bold')
    ax.set_xlabel('Modulation Scheme', fontsize=12, fontweight='bold')
    ax.set_title('RadioML 2016.10a Dataset Class Distribution', fontsize=15, fontweight='bold')
    ax.set_ylim(0, 25000)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('results/dataset_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Generated Dataset Distribution Chart")

def draw_pipeline_flow():
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.axis('off')
    
    # Define blocks
    blocks = [
        ("RadioML 2016.10a Dataset\n(4-Channel Input)", '#E8F5E9'),
        ("Teacher Training\n(AMC-ResNet-Attention | 1.87M Params)", '#C8E6C9'),
        ("Knowledge Distillation\n(Transfer Knowledge to Student)", '#A5D6A7'),
        ("Structural Pruning\n(Remove Redundant Weights)", '#81C784'),
        ("Dynamic INT8 Quantization\n(FP32 → INT8 Conversion)", '#66BB6A'),
        ("Edge Device Deployment\n(Final Model: 231 KB | 155K Params)", '#4CAF50')
    ]
    
    x_center = 0.5
    y_start = 0.9
    box_height = 0.1
    box_width = 0.6
    spacing = 0.15
    
    for i, (text, color) in enumerate(blocks):
        y = y_start - i * spacing
        
        # Draw box
        rect = patches.FancyBboxPatch(
            (x_center - box_width/2, y - box_height/2), box_width, box_height,
            boxstyle="round,pad=0.03",
            facecolor=color, edgecolor='black', linewidth=1.5
        )
        ax.add_patch(rect)
        
        # Add text
        ax.text(x_center, y, text, ha='center', va='center', 
                fontsize=12, fontweight='bold', color='black' if i < 5 else 'white')
        
        # Draw arrow to next block
        if i < len(blocks) - 1:
            ax.annotate('', xy=(x_center, y - box_height/2 - 0.01), 
                        xytext=(x_center, y - box_height/2 - spacing + box_height + 0.01),
                        arrowprops=dict(facecolor='black', shrink=0.05, width=3, headwidth=10))

    plt.title("End-to-End Edge Deployment Pipeline", fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('results/pipeline_flow_diagram.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Generated Pipeline Flow Diagram")

if __name__ == "__main__":
    draw_architecture_diagram()
    draw_dataset_distribution()
    draw_pipeline_flow()
