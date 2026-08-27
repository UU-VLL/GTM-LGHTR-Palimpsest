#!/bin/bash

export DATASET_NAME="MNIST"     # MNIST, SaintGall
export DATASET_VERSION="cDDM" # undertext, combined, pix2pix, cDDM
export CLIP_VERSION="nl"
export MODEL_NAME=G-AHTR
export CUDA_VISIBLE_DEVICES=0

for ((i = 0; i < 10; i++))
do
    echo ">>> Start training ${MODEL_NAME} on ${DATASET_NAME}/${DATASET_VERSION}, number $((i + 1))/10"
    python3 src/AttentionHTR/train.py \
    --train_data data/${DATASET_NAME}/${DATASET_VERSION}/lmdb-${CLIP_VERSION}/train \
    --valid_data data/${DATASET_NAME}/${DATASET_VERSION}/lmdb-${CLIP_VERSION}/val \
    --select_data "/" \
    --batch_ratio 1 \
    --batch_size 128 \
    --FT \
    --manualSeed ${i} \
    --Transformation TPS \
    --FeatureExtraction ResNet \
    --SequenceModeling BiLSTM \
    --Prediction Attn \
    --saved_model pretrained_models/AttentionHTR-General-sensitive.pth \
    --sensitive \
    --patience 20 \
    --num_iter 30000 \
    --lr 5e-4 \
    --exp_name ${DATASET_NAME}/${DATASET_VERSION}/${MODEL_NAME}-${CLIP_VERSION} \
    --attn_weight 1 \
    --dropout \
    --adam \
    --gals
done

echo Task ended: Train model ${MODEL_NAME}.