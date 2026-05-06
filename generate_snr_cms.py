import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.student import StudentNet
from utils.dataset import get_dataloaders
from utils.metrics import plot_confusion_matrix

def main():
    print("Generating specific SNR Confusion Matrices...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Load Data
    _, _, test_loader, label_map = get_dataloaders(
        data_path='data/RML2016.10a_dict.pkl', 
        batch_size=256, 
        num_workers=2, 
        augment=False, 
        seed=42
    )

    # 2. Load the Final Student Model
    model = StudentNet(num_classes=11, in_channels=4).to(device)
    ckpt = torch.load('results/student/student_pruned_best.pth', map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # 3. Collect Predictions
    all_preds = []
    all_labels = []
    all_snrs = []
    
    with torch.no_grad():
        for batch in test_loader:
            x, y, snrs = batch
            x, y = x.to(device), y.to(device)
            logits = model(x)
            preds = logits.argmax(dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            all_snrs.extend(snrs.numpy())
            
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_snrs = np.array(all_snrs)

    # 4. Filter for +10 dB and plot
    mask_plus_10 = (all_snrs == 10.0)
    if mask_plus_10.sum() > 0:
        y_true_10 = all_labels[mask_plus_10]
        y_pred_10 = all_preds[mask_plus_10]
        accuracy_10 = np.mean(y_true_10 == y_pred_10)
        
        plot_confusion_matrix(
            y_true_10, y_pred_10, label_map, 
            title=f'Confusion Matrix at SNR = +10 dB (Acc: {accuracy_10*100:.1f}%)',
            save_path='results/student/cm_plus_10db.png'
        )

    # 5. Filter for -10 dB and plot
    mask_minus_10 = (all_snrs == -10.0)
    if mask_minus_10.sum() > 0:
        y_true_minus_10 = all_labels[mask_minus_10]
        y_pred_minus_10 = all_preds[mask_minus_10]
        accuracy_minus_10 = np.mean(y_true_minus_10 == y_pred_minus_10)
        
        plot_confusion_matrix(
            y_true_minus_10, y_pred_minus_10, label_map, 
            title=f'Confusion Matrix at SNR = -10 dB (Acc: {accuracy_minus_10*100:.1f}%)',
            save_path='results/student/cm_minus_10db.png'
        )

    print("Done generating matrices!")

if __name__ == "__main__":
    main()
