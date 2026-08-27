#!/bin/bash

DATASET_NAME="SaintGall"    # SaintGall, MNIST
CLIP_VERSION="nl"
DATASET_VERSION="undertext" # combined, undertext, pix2pix, cDDM
export CUDA_VISIBLE_DEVICES=0

python3 src/CLIP/train.py \
    --train_data ./data/${DATASET_NAME}/${DATASET_VERSION}/lmdb/train \
    --valid_data ./data/${DATASET_NAME}/${DATASET_VERSION}/lmdb/val \
    --exp_name ${DATASET_NAME}/${DATASET_VERSION}/CLIP-${CLIP_VERSION} \
    --select_data "/" \
    --batch_ratio 1 \
    --batch_size 32 \
    --num_epoch 5 \
    --text_input_format ${CLIP_VERSION} 

echo Task ended: Train CLIP on ${DATASET_NAME}/${DATASET_VERSION}.