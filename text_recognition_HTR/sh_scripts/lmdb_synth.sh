#!/bin/bash

# For finetuning CLIP only
# this file does not contain cropping

DATASET_NAME="SaintGall"         # "MNIST", "SaintGall"
DATASET_VERSION="undertext"       # "undertext" for gt, "combined" for overlaid

python3 src/create_lmdb_dataset.py \
--inputPath ~/all_datasets/synthetic_${DATASET_NAME}/train/${DATASET_VERSION}/ \
--gtFile ~/all_datasets/palimp_${DATASET_NAME}/cDDM/gt_train.txt \
--outputPath ./data/${DATASET_NAME}/${DATASET_VERSION}/lmdb/train 

python3 src/create_lmdb_dataset.py \
--inputPath ~/all_datasets/synthetic_${DATASET_NAME}/train/${DATASET_VERSION}/ \
--gtFile ~/all_datasets/palimp_${DATASET_NAME}/cDDM/gt_val.txt \
--outputPath ./data/${DATASET_NAME}/${DATASET_VERSION}/lmdb/val 

python3 src/create_lmdb_dataset.py \
--inputPath ~/all_datasets/synthetic_${DATASET_NAME}//test/${DATASET_VERSION} \
--gtFile ~/all_datasets/palimp_${DATASET_NAME}/cDDM/gt_test.txt \
--outputPath ./data/${DATASET_NAME}/${DATASET_VERSION}/lmdb/test 

echo Task ended: Convert to lmdb for ${DATASET_NAME}/${DATASET_VERSION}.