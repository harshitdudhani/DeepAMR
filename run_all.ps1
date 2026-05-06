Write-Host "======================================================"
Write-Host "1. Starting Teacher Model Training (4-Channel + SE + Curriculum)"
Write-Host "======================================================"
python train_teacher.py

Write-Host ""
Write-Host "======================================================"
Write-Host "2. Starting Student Knowledge Distillation Training"
Write-Host "======================================================"
python train_student_kd.py

Write-Host ""
Write-Host "======================================================"
Write-Host "3. Pruning the Student Model"
Write-Host "======================================================"
python prune_model.py

Write-Host ""
Write-Host "======================================================"
Write-Host "4. Quantizing the Student Model"
Write-Host "======================================================"
python quantize_model.py

Write-Host ""
Write-Host "======================================================"
Write-Host "5. Running Final Pipeline Evaluation"
Write-Host "======================================================"
python evaluate.py

Write-Host ""
Write-Host "======================================================"
Write-Host "PIPELINE COMPLETE! ALL METRICS AND PLOTS SAVED."
Write-Host "======================================================"

Add-Type -AssemblyName PresentationFramework
[System.Windows.MessageBox]::Show('AMC Training Pipeline Complete! The 4-channel Advanced Pipeline has finished.', 'Antigravity Agent')
