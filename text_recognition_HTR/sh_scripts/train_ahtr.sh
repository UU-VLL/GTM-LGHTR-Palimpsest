#!/bin/bash

export MODEL_NAME=AHTR
export DATASET_NAME="SaintGall_cDDM"     # SaintGall, SaintGall_synth, SaintGall_cDDM, SaintGall_pix2pix
export CUDA_VISIBLE_DEVICES=0,1
for ((i = 0; i < 10; i++))
do
    echo ">>> Start training ${MODEL_NAME}_${DATASET_NAME}, number $((i + 1))/10"
    python3 model/train.py \
    --train_data data_processed/${DATASET_NAME}_lmdb/train \
    --valid_data data_processed/${DATASET_NAME}_lmdb/val \
    --select_data "/" \
    --batch_ratio 1 \
    --batch_size 64 \
    --FT \
    --manualSeed ${i} \
    --Transformation TPS \
    --FeatureExtraction ResNet \
    --SequenceModeling BiLSTM \
    --Prediction Attn \
    --saved_model model/pretrained_models/AttentionHTR-General-sensitive.pth \
    --sensitive \
    --patience 20 \
    --exp_name ${MODEL_NAME}_${DATASET_NAME}_adam \
    --num_iter 30000 \
    --dropout \
    --adam \  # use adam optimizer instead of AdaDelta
    --lr 5e-4
done

echo Task ended: Train model ${MODEL_NAME}_${DATASET_NAME}.