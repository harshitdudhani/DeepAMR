import json
import os
import matplotlib.pyplot as plt
import numpy as np

def main():
    # 1. Load old teacher results from comprehensive_comparison.json
    try:
        with open('results/comprehensive_comparison.json', 'r') as f:
            old_data = json.load(f)
        old_teacher = old_data.get('Teacher', {})
    except Exception as e:
        print(f"Error loading old teacher results: {e}")
        return

    # 2. Load new teacher results
    try:
        with open('results/teacher/results.json', 'r') as f:
            new_teacher = json.load(f)
    except Exception as e:
        print(f"Error loading new teacher results: {e}")
        return

    # 3. Extract metrics
    # Old Teacher
    old_acc_all = old_teacher.get('accuracy', 0.0) * 100
    old_per_snr = {float(k): v * 100 for k, v in old_teacher.get('per_snr_accuracy', {}).items()}
    old_high_snr_acc = np.mean([v for k, v in old_per_snr.items() if k >= 10.0]) if old_per_snr else 0.0

    # New Teacher
    new_acc_all = new_teacher.get('test_accuracy', 0.0) * 100
    new_per_snr = {float(k): v * 100 for k, v in new_teacher.get('per_snr_accuracy', {}).items()}
    new_high_snr_acc = np.mean([v for k, v in new_per_snr.items() if k >= 10.0]) if new_per_snr else 0.0

    print(f"=== Teacher Model Comparison ===")
    print(f"Metric              | Old Teacher | New Teacher (Mixup+Focal)")
    print(f"--------------------|-------------|--------------------------")
    print(f"Overall Acc         | {old_acc_all:.2f}%      | {new_acc_all:.2f}%")
    print(f"High SNR Acc (>=10) | {old_high_snr_acc:.2f}%      | {new_high_snr_acc:.2f}%")
    
    # Calculate improvements
    print("\nImprovements:")
    print(f"Overall Accuracy: {(new_acc_all - old_acc_all):+.2f}%")
    print(f"High SNR Accuracy: {(new_high_snr_acc - old_high_snr_acc):+.2f}%")

    # 4. Generate Plot (Bar chart for Overall and High SNR)
    labels = ['Overall Accuracy (All SNR)', 'High SNR Accuracy (≥ 10 dB)']
    old_scores = [old_acc_all, old_high_snr_acc]
    new_scores = [new_acc_all, new_high_snr_acc]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 6))
    rects1 = ax.bar(x - width/2, old_scores, width, label='Teacher (Baseline)', color='#3498db')
    rects2 = ax.bar(x + width/2, new_scores, width, label='Teacher (Mixup + Focal)', color='#2ecc71')

    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Teacher Model Accuracy Improvement')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 100)
    ax.legend(loc='lower right')

    # Add text labels on bars
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.2f}%',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontweight='bold')

    autolabel(rects1)
    autolabel(rects2)

    fig.tight_layout()
    plt.savefig('results/teacher_v1_vs_v2.png', dpi=300, bbox_inches='tight')
    print("\nPlot saved to results/teacher_v1_vs_v2.png")

    # 5. Generate Per-SNR Plot
    if old_per_snr and new_per_snr:
        plt.figure(figsize=(10, 6))
        snrs = sorted(list(old_per_snr.keys()))
        
        old_accs = [old_per_snr[s] for s in snrs]
        new_accs = [new_per_snr[s] for s in snrs]
        
        plt.plot(snrs, old_accs, marker='o', linestyle='-', linewidth=2, color='#3498db', label='Teacher (Baseline)')
        plt.plot(snrs, new_accs, marker='s', linestyle='-', linewidth=2, color='#2ecc71', label='Teacher (Mixup + Focal)')
        
        plt.title('Teacher Accuracy vs SNR Comparison')
        plt.xlabel('Signal-to-Noise Ratio (dB)')
        plt.ylabel('Classification Accuracy (%)')
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend()
        
        # Set x-ticks to match SNR values
        plt.xticks(snrs)
        plt.ylim(0, 100)
        
        plt.savefig('results/teacher_snr_comparison.png', dpi=300, bbox_inches='tight')
        print("SNR Comparison Plot saved to results/teacher_snr_comparison.png")

    # 6. Save a markdown report
    with open('results/teacher_comparison_report.md', 'w') as f:
        f.write("# Teacher Model Upgrade Results\n\n")
        f.write("We upgraded the Teacher model (AMC-ResNet-Attention) with the following techniques:\n")
        f.write("1. **Mixup Augmentation** (alpha=0.4)\n")
        f.write("2. **Focal Loss** (gamma=2.0) to focus on hard examples\n")
        f.write("3. **Longer Training** (200 epochs max) with ReduceLROnPlateau and Warmup\n\n")
        
        f.write("## Performance Comparison\n\n")
        f.write("| Metric | Baseline Teacher | Upgraded Teacher | Improvement |\n")
        f.write("|--------|------------------|------------------|-------------|\n")
        f.write(f"| **Overall Accuracy** | {old_acc_all:.2f}% | {new_acc_all:.2f}% | **{(new_acc_all - old_acc_all):+.2f}%** |\n")
        f.write(f"| **High SNR (≥10 dB)** | {old_high_snr_acc:.2f}% | {new_high_snr_acc:.2f}% | **{(new_high_snr_acc - old_high_snr_acc):+.2f}%** |\n\n")
        
        f.write("## Visualizations\n\n")
        f.write("See `teacher_v1_vs_v2.png` for the bar chart and `teacher_snr_comparison.png` for the full SNR curve.\n")

if __name__ == "__main__":
    main()
