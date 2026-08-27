#!/bin/bash

export DATASET_NAME="MNIST"         # MNIST, SaintGall
export DATASET_VERSION="cDDM"    # undertext, combined, pix2pix, cDDM
export MODEL_NAME=AHTR
export CUDA_VISIBLE_DEVICES=2
for ((i = 0; i < 10; i++))
do
    echo ">>> Start training ${DATASET_NAME}/${MODEL_NAME}, number $((i + 1))/10"
    python3 src/AttentionHTR/train.py \
    --train_data data/${DATASET_NAME}/${DATASET_VERSION}/lmdb-crop/train \
    --valid_data data/${DATASET_NAME}/${DATASET_VERSION}/lmdb-crop/val \
    --select_data "/" \
    --batch_ratio 1 \
    --batch_size 64 \
    --FT \
    --manualSeed ${i} \
    --Transformation TPS \
    --FeatureExtraction ResNet \
    --SequenceModeling BiLSTM \
    --Prediction Attn \
    --saved_model ./pretrained_models/AttentionHTR-General-sensitive.pth \
    --sensitive \
    --patience 20 \
    --exp_name ${DATASET_NAME}/${DATASET_VERSION}/${MODEL_NAME} \
    --num_iter 30000 \
    --dropout \
    --lr 5e-4 \
    --adam
done

echo Task ended: Train model ${DATASET_NAME}/${MODEL_NAME}.