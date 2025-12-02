#!/bin/bash

DATASET_NAME="SaintGall"
CLIP_VERSION="barewords" # "barewords" or "nl"
DATASET_VERSION="cDDM"
export CUDA_VISIBLE_DEVICES=0,1,2

python3 train_clip.py \
    --train_data data_processed/${DATASET_NAME}_${DATASET_VERSION}_lmdb/train \
    --valid_data data_processed/${DATASET_NAME}_${DATASET_VERSION}_lmdb/val \
    --exp_name CLIP_${CLIP_VERSION}_${DATASET_NAME}_${DATASET_VERSION} \
    --select_data "/" \
    --batch_ratio 1 \
    --batch_size 64 \
    --num_epoch 20 \
    --text_input_format ${CLIP_VERSION} 

echo Task ended: Train CLIP on ${DATASET_NAME}_${DATASET_VERSION}.