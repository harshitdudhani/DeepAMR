import os
import sys
import time
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add current directory to path so we can import modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.student import StudentNet
from utils.dataset import get_dataloaders

def main():
    print("\n" + "="*60)
    print(" LIVE AMC DEMONSTRATION ")
    print("="*60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Load Data
    print("\n[1] Loading dataset...")
    # We only need the test loader
    _, _, test_loader, label_map = get_dataloaders(
        data_path='data/RML2016.10a_dict.pkl', 
        batch_size=1, # Load 1 by 1 for the demo
        num_workers=0, 
        augment=False, 
        seed=np.random.randint(0, 10000) # Random seed to get a different signal every run
    )

    # 2. Pick a random high-quality signal
    print("[2] Searching for a random high-SNR signal...")
    x_sample, y_true, snr = None, None, None
    for batch in test_loader:
        x, y, s = batch
        # Pick a signal with SNR >= 10 dB so the demo looks clean
        if s.item() >= 10.0:
            x_sample = x
            y_true = y.item()
            snr = s.item()
            break

    true_label = label_map[y_true]
    print(f"    --> Selected a {true_label} signal at {snr} dB")

    # 3. Load the Optimized Student Model
    print("\n[3] Loading Edge-Optimized Student Model (155K params)...")
    model = StudentNet(num_classes=11, in_channels=4).to(device)
    model_path = 'results/student/student_pruned_best.pth'
    
    if not os.path.exists(model_path):
        print(f"[ERROR] Could not find model at {model_path}. Please run pipeline first.")
        return
        
    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # 4. Run Inference
    print("\n[4] Running Inference...")
    x_sample = x_sample.to(device)
    
    # Warmup
    with torch.no_grad():
        _ = model(x_sample)
        
    # Measure time
    start_time = time.perf_counter()
    with torch.no_grad():
        logits = model(x_sample)
    end_time = time.perf_counter()
    
    inference_time_ms = (end_time - start_time) * 1000
    
    # Calculate Confidence
    probabilities = torch.nn.functional.softmax(logits, dim=1).squeeze()
    confidence, predicted_idx = torch.max(probabilities, dim=0)
    predicted_label = label_map[predicted_idx.item()]

    print("\n" + "="*60)
    print(" RESULTS")
    print("="*60)
    print(f"  True Modulation:      {true_label}")
    print(f"  Predicted Modulation: {predicted_label}")
    
    if true_label == predicted_label:
        print("  Status:               [CORRECT]")
    else:
        print("  Status:               [INCORRECT]")
        
    print(f"  Confidence Score:     {confidence.item()*100:.2f}%")
    print(f"  Inference Speed:      {inference_time_ms:.3f} ms")
    print("="*60 + "\n")

    # 5. Plot the Signal
    print("[5] Generating Signal Visualization...")
    # x_sample shape is (1, 4, 128). 4 channels: I, Q, Amp, Phase
    signal = x_sample.squeeze().cpu().numpy()
    
    fig, axs = plt.subplots(2, 1, figsize=(10, 6))
    
    # Plot I/Q
    axs[0].plot(signal[0, :], label='In-Phase (I)', color='blue')
    axs[0].plot(signal[1, :], label='Quadrature (Q)', color='red')
    axs[0].set_title(f"Raw I/Q Components ({true_label} @ {snr} dB)")
    axs[0].set_ylabel("Amplitude")
    axs[0].legend(loc='upper right')
    axs[0].grid(True, alpha=0.3)
    
    # Plot Amplitude/Phase
    axs[1].plot(signal[2, :], label='Instantaneous Amplitude', color='green')
    axs[1].plot(signal[3, :], label='Instantaneous Phase', color='purple', alpha=0.5)
    axs[1].set_title("Derived Features (4-Channel Representation)")
    axs[1].set_xlabel("Time (samples)")
    axs[1].set_ylabel("Magnitude / Radians")
    axs[1].legend(loc='upper right')
    axs[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = 'demo_signal.png'
    plt.savefig(plot_path, dpi=150)
    plt.close()
    
    print(f"[DONE] Signal plot saved to {plot_path}")
    print("You can show this terminal output and the plot in your presentation!\n")

if __name__ == "__main__":
    main()
