#!/bin/bash

MODEL_NAME=AHTR
DATASET_NAME=SaintGall_barewords_cDDM

EVAL_NAME=${MODEL_NAME}_${DATASET_NAME}
export CUDA_VISIBLE_DEVICES=2,3

for ((i=0; i<1; i++))
do
    echo ">>> Start testing ${MODEL_NAME}_${DATASET_NAME}, number $((i + 1))/10"
    python3 model/test.py \
    --eval_data data_processed/${DATASET_NAME}_lmdb/test \
    --Transformation TPS \
    --FeatureExtraction ResNet \
    --SequenceModeling BiLSTM \
    --Prediction Attn \
    --eval_name ${EVAL_NAME} \
    --saved_model saved_models/debug_${MODEL_NAME}/seed$i \
    --sensitive
done

echo Task ended: Test model ${MODEL_NAME}_${DATASET_NAME}.