Write-Host "======================================================"
Write-Host "Waiting for Teacher Model training to complete..."
Write-Host "======================================================"

# Wait for train_teacher.py to finish
while (Get-WmiObject Win32_Process -Filter "CommandLine LIKE '%train_teacher.py%'") {
    Start-Sleep -Seconds 60
}

Write-Host "Teacher Model training finished!"
Write-Host ""
Write-Host "======================================================"
Write-Host "1. Generating Teacher Comparison for Presentation..."
Write-Host "======================================================"
python compare_teacher_results.py

Write-Host ""
Write-Host "======================================================"
Write-Host "2. Starting Student Knowledge Distillation Training..."
Write-Host "======================================================"
python train_student_kd.py

Write-Host ""
Write-Host "======================================================"
Write-Host "3. Pruning the Student Model..."
Write-Host "======================================================"
python prune_model.py

Write-Host ""
Write-Host "======================================================"
Write-Host "4. Quantizing the Student Model..."
Write-Host "======================================================"
python quantize_model.py

Write-Host ""
Write-Host "======================================================"
Write-Host "5. Running Final Pipeline Evaluation..."
Write-Host "======================================================"
python evaluate.py

Write-Host ""
Write-Host "======================================================"
Write-Host "PIPELINE COMPLETE! ALL METRICS AND PLOTS SAVED."
Write-Host "======================================================"
