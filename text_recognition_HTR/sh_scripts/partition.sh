#!/bin/bash

DATASET_NAME="SaintGall"    # "MNIST", "SaintGall", "iam"
RAW_DATA_PATH="all_datasets/synthetic_SaintGall"     # e.g. "../all_datasets/synthetic_MNIST", "../all_datasets/synthetic_SaintGall", "../all_datasets/iam"
VERSION="cDDM"          # "gt" or "synth" or "pix2pix" or "cDDM"

python process_datasets/partition_${DATASET_NAME}.py \
--raw_data_path ${RAW_DATA_PATH} \
--output_path all_datasets/palimp_SaintGall \
--version ${VERSION} 

echo Task ended: partition the ${DATASET_NAME}_${VERSION} dataset from ${RAW_DATA_PATH}.