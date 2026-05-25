#!/bin/bash

DATASET_NAME="SaintGall"         # "MNIST", "SaintGall", "iam"
DATASET_VERSION="cDDM"     # "gt", "synth", "pix2pix", "cDDM"
CLIP_VERSION="nl"    # "nl", "barewords"


for task in "train" "val" "test"
do
python3 src/create_lmdb_dataset.py \
--inputPath all_datasets/palimp_${DATASET_NAME}/${DATASET_VERSION}_partitioned/${task}/ \
--gtFile all_datasets/palimp_${DATASET_NAME}/${DATASET_VERSION}_partitioned/gt_${task}.txt \
--activationPath data_processed/${DATASET_NAME}_${CLIP_VERSION}_${DATASET_VERSION}_autocrop_activation \
--outputPath data_processed/${DATASET_NAME}_${CLIP_VERSION}_${DATASET_VERSION}_autocrop_lmdb/${task} \
--autocropSize "(32,100)"
done

echo Task ended: Convert to lmdb for ${DATASET_NAME}_${CLIP_VERSION}_${DATASET_VERSION}_autocrop_lmdb.