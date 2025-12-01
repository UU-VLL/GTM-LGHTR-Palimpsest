#!/bin/bash
# SLURM batch job script for Berzelius

#SBATCH -A <project_id>
#SBATCH --gpus=1                      # Request 1 GPU
#SBATCH -C "fat"                      # Request thin/fat node (A100 40GB/80GB)
#SBATCH -t 3-00:00:00                 # Wall time: 3 days (72h)
#SBATCH --output=<output_path>/genhtsr_job_%j.log

# Create logs directory if it doesn't exist
mkdir -p <output_path>/logs/

# Load environment
conda activate GenHTSR

# Setup env vars
export INPUT_PATH=<input_path>
export OUTPUT_PATH=<output_path>

# Log job start information
echo "=========================================="
echo "Job started at: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "=========================================="

# Execution - Run all training scripts
echo "Scripts: MNIST_cDDM1.py, MNIST_cDDM2.py, MNIST_pix2pix_pytorch.py, SaintGall_cDDM1.py, SaintGall_cDDM2.py, SaintGall_pix2pix_pytorch.py, Georgian_cDDM1.py, Georgian_cDDM2.py, Georgian_pix2pix_pytorch.py"


# Start non-GPU-intensive training scripts (MNIST) in background to run parallelly
echo "Starting non-GPU-intensive training scripts in background..."

# Run MNIST_cDDM1.py in background (GPU consumption: ~4000MB)
python -u $INPUT_PATH/MNIST_cDDM1.py > $OUTPUT_PATH/logs/mnist_cddm1_${SLURM_JOB_ID}.log 2>&1 &
MNIST_CDDM1_PID=$!

# Run MNIST_cDDM2.py in background (GPU consumption: ~4000MB)
python -u $INPUT_PATH/MNIST_cDDM2.py > $OUTPUT_PATH/logs/mnist_cddm2_${SLURM_JOB_ID}.log 2>&1 &
MNIST_CDDM2_PID=$!

# Run MNIST_pix2pix_pytorch.py in background (GPU consumption: ~500MB)
python -u $INPUT_PATH/MNIST_pix2pix_pytorch.py > $OUTPUT_PATH/logs/mnist_pix2pix_pytorch_${SLURM_JOB_ID}.log 2>&1 &
MNIST_PIX2PIX_PYTORCH_PID=$!

# Run SaintGall_pix2pix_pytorch.py in background (GPU consumption: ~5000MB)
python -u $INPUT_PATH/SaintGall_pix2pix_pytorch.py > $OUTPUT_PATH/logs/saintgall_pix2pix_pytorch_${SLURM_JOB_ID}.log 2>&1 &
SAINTGALL_PIX2PIX_PYTORCH_PID=$!

# Run Georgian_pix2pix_pytorch.py in background (GPU consumption: ~5000MB)
python -u $INPUT_PATH/Georgian_pix2pix_pytorch.py > $OUTPUT_PATH/logs/georgian_pix2pix_pytorch_${SLURM_JOB_ID}.log 2>&1 &
GEORGIAN_PIX2PIX_PYTORCH_PID=$!



echo "Parallel processes started:"
echo "  MNIST cDDM1 PID: $MNIST_CDDM1_PID"
echo "  MNIST cDDM2 PID: $MNIST_CDDM2_PID"
echo "  MNIST pix2pix_pytorch PID: $MNIST_PIX2PIX_PYTORCH_PID"
echo "  SaintGall pix2pix_pytorch PID: $SAINTGALL_PIX2PIX_PYTORCH_PID"
echo "  Georgian pix2pix_pytorch PID: $GEORGIAN_PIX2PIX_PYTORCH_PID"



# Run SaintGall & Georgian cDDM scripts sequentially (GPU memory intensive)
echo "Running SaintGall & Georgian cDDM scripts sequentially..."


# Run SaintGall_cDDM1.py (GPU consumption: ~50000MB)
echo "Starting SaintGall_cDDM1.py..."
python -u $INPUT_PATH/SaintGall_cDDM1.py > $OUTPUT_PATH/logs/saintgall_cddm1_${SLURM_JOB_ID}.log 2>&1
SAINTGALL_CDDM1_EXIT_CODE=$?
echo "SaintGall_cDDM1.py completed with exit code: $SAINTGALL_CDDM1_EXIT_CODE"
# Rename best model file if training was successful
if [ $SAINTGALL_CDDM1_EXIT_CODE -eq 0 ]; then
    if [ -f "$OUTPUT_PATH/models/cDDM1_SaintGall/best_model_cDDM1_SaintGall.pth" ]; then
        mv "$OUTPUT_PATH/models/cDDM1_SaintGall/best_model_cDDM1_SaintGall.pth" "$OUTPUT_PATH/models/cDDM1_SaintGall/best_model_cDDM1_SaintGall_${SLURM_JOB_ID}.pth"
        echo "Renamed to: best_model_cDDM1_SaintGall_${SLURM_JOB_ID}.pth"
    else
        echo "Warning: best_model_cDDM1_SaintGall.pth not found in expected location"
    fi
fi
# Evaluate the results after completion of SaintGall_cDDM1.py (has been merged into the .py script)
# if [ $SAINTGALL_CDDM1_EXIT_CODE -eq 0 ]; then
#     echo "Running evaluation for SaintGall_cDDM1..."
#     python -u $INPUT_PATH/eval_text_separation.py \
#     --prediction_path $OUTPUT_PATH/cDDM1_SaintGall_ep200_test \
#     --target_path $INPUT_PATH/synthetic_SaintGall/test/undertext \
#     >> $OUTPUT_PATH/logs/saintgall_cddm1_${SLURM_JOB_ID}.log 2>&1
#     SAINTGALL_CDDM1_EVAL_EXIT_CODE=$?
#     echo "SaintGall_cDDM1 evaluation completed with exit code: $SAINTGALL_CDDM1_EVAL_EXIT_CODE"
# else
#     echo "SaintGall_cDDM1 failed, skipping evaluation"
#     SAINTGALL_CDDM1_EVAL_EXIT_CODE=1
# fi


# Run SaintGall_cDDM2.py (GPU consumption: ~50000MB)
echo "Starting SaintGall_cDDM2.py..."
python -u $INPUT_PATH/SaintGall_cDDM2.py > $OUTPUT_PATH/logs/saintgall_cddm2_${SLURM_JOB_ID}.log 2>&1
SAINTGALL_CDDM2_EXIT_CODE=$?
echo "SaintGall_cDDM2.py completed with exit code: $SAINTGALL_CDDM2_EXIT_CODE"
# Rename best model file if training was successful
if [ $SAINTGALL_CDDM2_EXIT_CODE -eq 0 ]; then
    if [ -f "$OUTPUT_PATH/models/cDDM2_SaintGall/best_model_cDDM2_SaintGall.pth" ]; then
        mv "$OUTPUT_PATH/models/cDDM2_SaintGall/best_model_cDDM2_SaintGall.pth" "$OUTPUT_PATH/models/cDDM2_SaintGall/best_model_cDDM2_SaintGall_${SLURM_JOB_ID}.pth"
        echo "Renamed to: best_model_cDDM2_SaintGall_${SLURM_JOB_ID}.pth"
    else
        echo "Warning: best_model_cDDM2_SaintGall.pth not found in expected location"
    fi
fi



# Run SaintGall_pix2pix_pytorch.py (GPU consumption: ~5000MB)
echo "Starting SaintGall_pix2pix_pytorch.py..."
python -u $INPUT_PATH/SaintGall_pix2pix_pytorch.py > $OUTPUT_PATH/logs/saintgall_pix2pix_pytorch_${SLURM_JOB_ID}.log 2>&1
SAINTGALL_PIX2PIX_PYTORCH_EXIT_CODE=$?
echo "SaintGall_pix2pix_pytorch.py completed with exit code: $SAINTGALL_PIX2PIX_PYTORCH_EXIT_CODE"
# Rename best model file if training was successful
if [ $SAINTGALL_PIX2PIX_PYTORCH_EXIT_CODE -eq 0 ]; then
    if [ -d "$OUTPUT_PATH/models/pix2pix_SaintGall/" ]; then
        mv "$OUTPUT_PATH/models/pix2pix_SaintGall/" "$OUTPUT_PATH/models/pix2pix_SaintGall_${SLURM_JOB_ID}/"
        echo "Renamed to: pix2pix_SaintGall_${SLURM_JOB_ID}/"
    else
        echo "Warning: pix2pix_SaintGall not found in expected location"
    fi
fi
# Evaluate the results after completion of SaintGall_pix2pix_pytorch.py (has been merged into the .py script)



# Run Georgian_cDDM1.py (GPU consumption: ~25000MB)
echo "Starting Georgian_cDDM1.py..."
python -u $INPUT_PATH/Georgian_cDDM1.py > $OUTPUT_PATH/logs/georgian_cddm1_${SLURM_JOB_ID}.log 2>&1
GEORGIAN_CDDM1_EXIT_CODE=$?
echo "Georgian_cDDM1.py completed with exit code: $GEORGIAN_CDDM1_EXIT_CODE"
# Rename best model file if training was successful
if [ $GEORGIAN_CDDM1_EXIT_CODE -eq 0 ]; then
    echo "Renaming best model file..."
    if [ -f "$OUTPUT_PATH/models/cDDM1_Georgian/best_model_cDDM1_Georgian.pth" ]; then
        mv "$OUTPUT_PATH/models/cDDM1_Georgian/best_model_cDDM1_Georgian.pth" "$OUTPUT_PATH/models/cDDM1_Georgian/best_model_cDDM1_Georgian_${SLURM_JOB_ID}.pth"
        echo "Renamed to: best_model_cDDM1_Georgian_${SLURM_JOB_ID}.pth"
    else
        echo "Warning: best_model_cDDM1_Georgian.pth not found in expected location"
    fi
fi
# Evaluate the results after completion of Georgian_cDDM1.py (has been merged into the .py script)



# Run Georgian_cDDM2.py (GPU consumption: ~25000MB when T=30, ~50000MB when T=500)
echo "Starting Georgian_cDDM2.py..."
python -u $INPUT_PATH/Georgian_cDDM2.py > $OUTPUT_PATH/logs/georgian_cddm2_${SLURM_JOB_ID}.log 2>&1
GEORGIAN_CDDM2_EXIT_CODE=$?
echo "Georgian_cDDM2.py completed with exit code: $GEORGIAN_CDDM2_EXIT_CODE"
# Rename best model file if training was successful
if [ $GEORGIAN_CDDM2_EXIT_CODE -eq 0 ]; then
    echo "Renaming best model file..."
    if [ -f "$OUTPUT_PATH/models/cDDM2_Georgian/best_model_cDDM2_Georgian.pth" ]; then
        mv "$OUTPUT_PATH/models/cDDM2_Georgian/best_model_cDDM2_Georgian.pth" "$OUTPUT_PATH/models/cDDM2_Georgian/best_model_cDDM2_Georgian_${SLURM_JOB_ID}.pth"
        echo "Renamed to: best_model_cDDM2_Georgian_${SLURM_JOB_ID}.pth"
    else
        echo "Warning: best_model_cDDM2_Georgian.pth not found in expected location"
    fi
fi
# Evaluate the results after completion of Georgian_cDDM2.py (has been merged into the .py script)



# Run Georgian_pix2pix_pytorch.py (GPU consumption: ~5000MB)
echo "Starting Georgian_pix2pix_pytorch.py..."
python -u $INPUT_PATH/Georgian_pix2pix_pytorch.py > $OUTPUT_PATH/logs/georgian_pix2pix_pytorch_${SLURM_JOB_ID}.log 2>&1
GEORGIAN_PIX2PIX_PYTORCH_EXIT_CODE=$?
echo "Georgian_pix2pix_pytorch.py completed with exit code: $GEORGIAN_PIX2PIX_PYTORCH_EXIT_CODE"
# Rename best model file if training was successful
if [ $GEORGIAN_PIX2PIX_PYTORCH_EXIT_CODE -eq 0 ]; then
    echo "Renaming best model folder..."
    if [ -d "$OUTPUT_PATH/models/pix2pix_Georgian/" ]; then
        mv "$OUTPUT_PATH/models/pix2pix_Georgian/" "$OUTPUT_PATH/models/pix2pix_Georgian_${SLURM_JOB_ID}/"
        echo "Renamed to: pix2pix_Georgian_${SLURM_JOB_ID}/"
    else
        echo "Warning: pix2pix_Georgian not found in expected location"
    fi
fi
# Evaluate the results after completion of Georgian_pix2pix_pytorch.py (has been merged into the .py script)





# Wait for parallel processes to complete
echo "Waiting for parallel processes to complete..."


wait $MNIST_CDDM1_PID
MNIST_CDDM1_EXIT_CODE=$?
echo "MNIST_cDDM1.py completed with exit code: $MNIST_CDDM1_EXIT_CODE"
# Rename best model file if training was successful
if [ $MNIST_CDDM1_EXIT_CODE -eq 0 ]; then
    if [ -f "$OUTPUT_PATH/models/cDDM1_MNIST/best_model_cDDM1_MNIST.pth" ]; then
        mv "$OUTPUT_PATH/models/cDDM1_MNIST/best_model_cDDM1_MNIST.pth" "$OUTPUT_PATH/models/cDDM1_MNIST/best_model_cDDM1_MNIST_${SLURM_JOB_ID}.pth"
        echo "Renamed to: best_model_cDDM1_MNIST_${SLURM_JOB_ID}.pth"
    else
        echo "Warning: best_model_cDDM1_MNIST.pth not found in expected location"
    fi
fi
# Evaluate the results after completion of MNIST_cDDM1.py (has been merged into the .py script)



wait $MNIST_CDDM2_PID
MNIST_CDDM2_EXIT_CODE=$?
echo "MNIST_cDDM2.py completed with exit code: $MNIST_CDDM2_EXIT_CODE"
# Rename best model file if training was successful
if [ $MNIST_CDDM2_EXIT_CODE -eq 0 ]; then
    if [ -f "$OUTPUT_PATH/models/cDDM2_MNIST/best_model_cDDM2_MNIST.pth" ]; then
        mv "$OUTPUT_PATH/models/cDDM2_MNIST/best_model_cDDM2_MNIST.pth" "$OUTPUT_PATH/models/cDDM2_MNIST/best_model_cDDM2_MNIST_${SLURM_JOB_ID}.pth"
        echo "Renamed to: best_model_cDDM2_MNIST_${SLURM_JOB_ID}.pth"
    else
        echo "Warning: best_model_cDDM2_MNIST.pth not found in expected location"
    fi
fi
# Evaluate the results after completion of MNIST_cDDM2.py (has been merged into the .py script)
# if [ $MNIST_CDDM2_EXIT_CODE -eq 0 ]; then
#     echo "Running evaluation for MNIST_cDDM2..."
#     python -u $INPUT_PATH/eval_text_separation.py \
#     --prediction_path $OUTPUT_PATH/cDDM2_MNIST_ep200_test \
#     --target_path $INPUT_PATH/synthetic_MNIST/test/undertext \
#     >> $OUTPUT_PATH/logs/mnist_cddm2_${SLURM_JOB_ID}.log 2>&1
#     MNIST_CDDM2_EVAL_EXIT_CODE=$?
#     echo "MNIST_cDDM2 evaluation completed with exit code: $MNIST_CDDM2_EVAL_EXIT_CODE"
# else
#     echo "MNIST_cDDM2 failed, skipping evaluation"
#     MNIST_CDDM2_EVAL_EXIT_CODE=1
# fi


wait $MNIST_PIX2PIX_PYTORCH_PID
MNIST_PIX2PIX_PYTORCH_EXIT_CODE=$?
echo "MNIST_pix2pix_pytorch.py completed with exit code: $MNIST_PIX2PIX_PYTORCH_EXIT_CODE"
# Rename best model file if training was successful
if [ $MNIST_PIX2PIX_PYTORCH_EXIT_CODE -eq 0 ]; then
    echo "Renaming best model file..."
    if [ -d "$OUTPUT_PATH/models/pix2pix_MNIST/" ]; then
        mv "$OUTPUT_PATH/models/pix2pix_MNIST/" "$OUTPUT_PATH/models/pix2pix_MNIST_${SLURM_JOB_ID}/"
        echo "Renamed to: pix2pix_MNIST_${SLURM_JOB_ID}/"
    else
        echo "Warning: pix2pix_MNIST not found in expected location"
    fi
fi
# Evaluate the results after completion of MNIST_pix2pix_pytorch.py (has been merged into the .py script)



wait $SAINTGALL_PIX2PIX_PYTORCH_PID
SAINTGALL_PIX2PIX_PYTORCH_EXIT_CODE=$?
echo "SaintGall_pix2pix_pytorch.py completed with exit code: $SAINTGALL_PIX2PIX_PYTORCH_EXIT_CODE"
# Rename best model file if training was successful
if [ $SAINTGALL_PIX2PIX_PYTORCH_EXIT_CODE -eq 0 ]; then
    echo "Renaming best model folder..."
    if [ -d "$OUTPUT_PATH/models/pix2pix_SaintGall/" ]; then
        mv "$OUTPUT_PATH/models/pix2pix_SaintGall/" "$OUTPUT_PATH/models/pix2pix_SaintGall_${SLURM_JOB_ID}/"
        echo "Renamed to: pix2pix_SaintGall_${SLURM_JOB_ID}/"
    else
        echo "Warning: pix2pix_SaintGall not found in expected location"
    fi
fi
# Evaluate the results after completion of SaintGall_pix2pix_pytorch.py (has been merged into the .py script)



wait $GEORGIAN_PIX2PIX_PYTORCH_PID
GEORGIAN_PIX2PIX_PYTORCH_EXIT_CODE=$?
echo "Georgian_pix2pix_pytorch.py completed with exit code: $GEORGIAN_PIX2PIX_PYTORCH_EXIT_CODE"
# Rename best model file if training was successful
if [ $GEORGIAN_PIX2PIX_PYTORCH_EXIT_CODE -eq 0 ]; then
    echo "Renaming best model folder..."
    if [ -d "$OUTPUT_PATH/models/pix2pix_Georgian/" ]; then
        mv "$OUTPUT_PATH/models/pix2pix_Georgian/" "$OUTPUT_PATH/models/pix2pix_Georgian_${SLURM_JOB_ID}/"
        echo "Renamed to: pix2pix_Georgian_${SLURM_JOB_ID}/"
    else
        echo "Warning: pix2pix_Georgian not found in expected location"
    fi
fi
# Evaluate the results after completion of SaintGall_pix2pix_pytorch.py (has been merged into the .py script)





# Check if all processes completed successfully
echo "=========================================="
echo "Final Results Summary:"
echo "  SaintGall_cDDM1: $SAINTGALL_CDDM1_EXIT_CODE"
echo "  SaintGall_cDDM2: $SAINTGALL_CDDM2_EXIT_CODE"
echo "  SaintGall_pix2pix_pytorch: $SAINTGALL_PIX2PIX_PYTORCH_EXIT_CODE"
echo "  Georgian_cDDM1: $GEORGIAN_CDDM1_EXIT_CODE"
echo "  Georgian_cDDM2: $GEORGIAN_CDDM2_EXIT_CODE"
echo "  Georgian_pix2pix_pytorch: $GEORGIAN_PIX2PIX_PYTORCH_EXIT_CODE"
echo "  MNIST_cDDM1: $MNIST_CDDM1_EXIT_CODE"
echo "  MNIST_cDDM2: $MNIST_CDDM2_EXIT_CODE"
echo "  MNIST_pix2pix_pytorch: $MNIST_PIX2PIX_PYTORCH_EXIT_CODE"
echo "=========================================="

if [ $SAINTGALL_CDDM1_EXIT_CODE -eq 0 ] && [ $SAINTGALL_CDDM2_EXIT_CODE -eq 0 ] && [ $SAINTGALL_PIX2PIX_EXIT_CODE -eq 0 ] && [ $GEORGIAN_CDDM1_EXIT_CODE -eq 0 ] && [ $GEORGIAN_CDDM2_EXIT_CODE -eq 0 ] && [ $GEORGIAN_PIX2PIX_EXIT_CODE -eq 0 ] && [ $MNIST_CDDM1_EXIT_CODE -eq 0 ] && [ $MNIST_CDDM2_EXIT_CODE -eq 0 ] && [ $MNIST_PIX2PIX_EXIT_CODE -eq 0 ]; then
    echo "All training processes completed successfully!"
    echo "Job completed successfully at: $(date)"
else
    echo "One or more training processes failed:"
    echo "  SaintGall_cDDM1: $SAINTGALL_CDDM1_EXIT_CODE"
    echo "  SaintGall_cDDM2: $SAINTGALL_CDDM2_EXIT_CODE"
    echo "  SaintGall_pix2pix_pytorch: $SAINTGALL_PIX2PIX_PYTORCH_EXIT_CODE"
    echo "  Georgian_cDDM1: $GEORGIAN_CDDM1_EXIT_CODE"
    echo "  Georgian_cDDM2: $GEORGIAN_CDDM2_EXIT_CODE"
    echo "  Georgian_pix2pix_pytorch: $GEORGIAN_PIX2PIX_PYTORCH_EXIT_CODE"
    echo "  MNIST_cDDM1: $MNIST_CDDM1_EXIT_CODE"
    echo "  MNIST_cDDM2: $MNIST_CDDM2_EXIT_CODE"
    echo "  MNIST_pix2pix_pytorch: $MNIST_PIX2PIX_PYTORCH_EXIT_CODE"
    echo "Job failed at: $(date)"
    exit 1
fi
