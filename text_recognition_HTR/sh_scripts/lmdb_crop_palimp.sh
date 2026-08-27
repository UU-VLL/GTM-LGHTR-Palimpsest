#!/bin/bash

# For AHTR

DATASET_NAME="MNIST"         # "MNIST", "SaintGall"
DATASET_VERSION="pix2pix"       # pix2pix, cDDM

python3 src/create_lmdb_dataset.py \
--inputPath ~/all_datasets/palimp_${DATASET_NAME}/${DATASET_VERSION}/train/ \
--gtFile ~/all_datasets/palimp_${DATASET_NAME}/cDDM/gt_train.txt \
--outputPath ./data/${DATASET_NAME}/${DATASET_VERSION}/lmdb-crop/train \
--autocropSize "(32,100)"

python3 src/create_lmdb_dataset.py \
--inputPath ~/all_datasets/palimp_${DATASET_NAME}/${DATASET_VERSION}/val/ \
--gtFile ~/all_datasets/palimp_${DATASET_NAME}/cDDM/gt_val.txt \
--outputPath ./data/${DATASET_NAME}/${DATASET_VERSION}/lmdb-crop/val \
--autocropSize "(32,100)"

python3 src/create_lmdb_dataset.py \
--inputPath ~/all_datasets/palimp_${DATASET_NAME}/${DATASET_VERSION}/test/ \
--gtFile ~/all_datasets/palimp_${DATASET_NAME}/cDDM/gt_test.txt \
--outputPath ./data/${DATASET_NAME}/${DATASET_VERSION}/lmdb-crop/test \
--autocropSize "(32,100)"

echo Task ended: Convert to lmdb for ${DATASET_NAME}/${DATASET_VERSION}.