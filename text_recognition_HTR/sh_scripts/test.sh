#!/bin/bash

MODEL_NAME=G-AHTR-nl        # G-AHTR-nl, AHTR
DATASET_NAME=SaintGall      # MNIST, SaintGall
DATASET_VERSION=undertext   # undertext, combined. pix2pix. cDDM

export CUDA_VISIBLE_DEVICES=0,1,2,3

for ((i=0; i<10; i++))
do
    echo ">>> Start testing ${MODEL_NAME}_${DATASET_NAME}, number $((i + 1))/10"
    python3 src/AttentionHTR/test.py \
    --eval_data data/${DATASET_NAME}/${DATASET_VERSION}/lmdb-nl/test \
    --Transformation TPS \
    --FeatureExtraction ResNet \
    --SequenceModeling BiLSTM \
    --Prediction Attn \
    --eval_name ${DATASET_NAME}/${DATASET_VERSION}/${MODEL_NAME} \
    --saved_model result_models/${DATASET_NAME}/${DATASET_VERSION}/${MODEL_NAME}/seed$i \
    --sensitive
done

echo Task ended: Test model ${MODEL_NAME} on ${DATASET_NAME}/${DATASET_VERSION}.