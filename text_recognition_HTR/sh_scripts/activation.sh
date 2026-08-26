#!/bin/bash

# change configs in activation.yaml

export CUDA_VISIBLE_DEVICES=0,1,2,3

echo ">>> Start extracting activation maps."

python src/extract_activation_maps.py \
--config configs/activation.yaml

echo Task ended: extract activation maps.