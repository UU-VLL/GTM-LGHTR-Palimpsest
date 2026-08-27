#!/bin/bash

# For G-AHTR

DATASET_NAME="MNIST"         # "MNIST", "SaintGall"
DATASET_VERSION="pix2pix"     # "pix2pix", "cDDM"
CLIP_VERSION="nl"           # nl, barewords, base

python3 src/create_lmdb_dataset.py \
--inputPath ~/all_datasets/palimp_${DATASET_NAME}/${DATASET_VERSION}/train \
--gtFile ~/all_datasets/palimp_${DATASET_NAME}/cDDM/gt_train.txt \
--activationPath ./data/${DATASET_NAME}/${DATASET_VERSION}/activation-${CLIP_VERSION} \
--outputPath ./data/${DATASET_NAME}/${DATASET_VERSION}/lmdb-${CLIP_VERSION}/train \
--autocropSize "(32,100)"

python3 src/create_lmdb_dataset.py \
--inputPath ~/all_datasets/palimp_${DATASET_NAME}/${DATASET_VERSION}/val \
--gtFile ~/all_datasets/palimp_${DATASET_NAME}/cDDM/gt_val.txt \
--activationPath ./data/${DATASET_NAME}/${DATASET_VERSION}/activation-${CLIP_VERSION} \
--outputPath ./data/${DATASET_NAME}/${DATASET_VERSION}/lmdb-${CLIP_VERSION}/val \
--autocropSize "(32,100)"

python3 src/create_lmdb_dataset.py \
--inputPath ~/all_datasets/palimp_${DATASET_NAME}/${DATASET_VERSION}/test \
--gtFile ~/all_datasets/palimp_${DATASET_NAME}/cDDM/gt_test.txt \
--activationPath ./data/${DATASET_NAME}/${DATASET_VERSION}/activation-${CLIP_VERSION} \
--outputPath ./data/${DATASET_NAME}/${DATASET_VERSION}/lmdb-${CLIP_VERSION}/test \
--autocropSize "(32,100)"

echo Task ended: Convert to lmdb for ${DATASET_NAME}/${DATASET_VERSION}.