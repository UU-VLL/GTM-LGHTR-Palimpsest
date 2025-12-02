#!/bin/bash

# Combined script to run both training scripts sequentially
# Usage: Run this in a screen session with logging

# Set log file with timestamp
LOG_FILE="training_log_$(date +%Y%m%d_%H%M%S).log"

echo "==========================================" | tee -a "$LOG_FILE"
echo "Starting training sequence at $(date)" | tee -a "$LOG_FILE"
echo "Log file: $LOG_FILE" | tee -a "$LOG_FILE"
echo "==========================================" | tee -a "$LOG_FILE"
echo ""

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate g-ahtr

# Change to project directory
cd GTM-LGHTR-Palimpsest/text_recognition_HTR

echo "==========================================" | tee -a "$LOG_FILE"
echo "Starting train_g-ahtr.sh at $(date)" | tee -a "$LOG_FILE"
echo "==========================================" | tee -a "$LOG_FILE"
echo ""

# Run first script and log all output
bash sh_scripts/train_g-ahtr.sh 2>&1 | tee -a "$LOG_FILE"

EXIT_CODE_1=$?
if [ $EXIT_CODE_1 -eq 0 ]; then
    echo "" | tee -a "$LOG_FILE"
    echo "==========================================" | tee -a "$LOG_FILE"
    echo "train_g-ahtr.sh completed successfully at $(date)" | tee -a "$LOG_FILE"
    echo "==========================================" | tee -a "$LOG_FILE"
else
    echo "" | tee -a "$LOG_FILE"
    echo "==========================================" | tee -a "$LOG_FILE"
    echo "train_g-ahtr.sh FAILED with exit code $EXIT_CODE_1 at $(date)" | tee -a "$LOG_FILE"
    echo "==========================================" | tee -a "$LOG_FILE"
fi

echo "" | tee -a "$LOG_FILE"
echo "==========================================" | tee -a "$LOG_FILE"
echo "Starting train_ahtr.sh at $(date)" | tee -a "$LOG_FILE"
echo "==========================================" | tee -a "$LOG_FILE"
echo ""

# Run second script and log all output
bash sh_scripts/train_ahtr.sh 2>&1 | tee -a "$LOG_FILE"

EXIT_CODE_2=$?
if [ $EXIT_CODE_2 -eq 0 ]; then
    echo "" | tee -a "$LOG_FILE"
    echo "==========================================" | tee -a "$LOG_FILE"
    echo "train_ahtr.sh completed successfully at $(date)" | tee -a "$LOG_FILE"
    echo "==========================================" | tee -a "$LOG_FILE"
else
    echo "" | tee -a "$LOG_FILE"
    echo "==========================================" | tee -a "$LOG_FILE"
    echo "train_ahtr.sh FAILED with exit code $EXIT_CODE_2 at $(date)" | tee -a "$LOG_FILE"
    echo "==========================================" | tee -a "$LOG_FILE"
fi

echo "" | tee -a "$LOG_FILE"
echo "==========================================" | tee -a "$LOG_FILE"
echo "Training sequence completed at $(date)" | tee -a "$LOG_FILE"
echo "Final status:" | tee -a "$LOG_FILE"
echo "  train_g-ahtr.sh: $([ $EXIT_CODE_1 -eq 0 ] && echo 'SUCCESS' || echo 'FAILED')" | tee -a "$LOG_FILE"
echo "  train_ahtr.sh: $([ $EXIT_CODE_2 -eq 0 ] && echo 'SUCCESS' || echo 'FAILED')" | tee -a "$LOG_FILE"
echo "==========================================" | tee -a "$LOG_FILE"

