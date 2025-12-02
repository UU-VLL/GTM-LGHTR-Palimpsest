# Under-text separation from Palimpsests

## Overview

This repository implements generative models for separating and recovering under-text from palimpsest images, including **cDDM1**, **cDDM2**, and **Pix2pix**.

## Repository Structure

```
text_separation/              
├── train_script/             # Training scripts for different models and datasets
├── saved_models/             # Pre-trained model checkpoints
├── eval_text_separation.py   # Evaluate separation results
├── generate_predictions.py   # Generate predictions from loading pre-trained model
├── README.md
├── requirements.txt          # Required packages
└── sbatch_train.sh           # Bash script for training
```

## Supported Palimpsest Datasets
- **Synthetic MNIST**: We designed a synthetic palimpsest dataset based on MNIST digits. We will make this dataset publicly available.
- **Synthetic Georgian**: Synthetic MSI Images of Georgian Palimpsests by Jampour et al. University of Hamburg.
- **Synthetic Saint Gall**: We designed a synthetic variant of the Saint Gall dataset. We will make this dataset publicly available.


## Installation

### Set up environment

If there is no environment in use, run this line to create a new conda environment; otherwise skip this line.
```bash
conda create --name g-ahtr python=3.10
```

### Install packages

Then in the text_separation/ directory, run this line to install from requirements 
```bash
pip install -r requirements.txt
```
Sometimes one needs to specify torch version and cuda version adapting to the local system, e.g.:
```bash
pip install torch==2.0.1+cu117 torchvision==0.15.2+cu117 torchaudio==2.0.2     --index-url https://download.pytorch.org/whl/cu117
```

## Training

Execute
```bash
sbatch sbatch_train.sh
```
to train all models on all the datasets, feel free to comment out unwanted models/datasets. 

Note that this script is designed for training on HPC clusters using SLURM, adjust the configuration lines to fit in different systems.


## Reproducing Results

Results can also be reproduced via loading the pre-trained model and run `generate_predictions.py`.
```bash
python generate_predictions.py \
    --dataset_name SaintGall \
    --model_names "cDDM1,cDDM2,pix2pix" \
    --model_paths '{"cDDM1":"/path/to/model1.pth","cDDM2":"/path/to/model2.pth",...}' \
    --output_dir predictions/SaintGall \
    --num_samples 100  # Optional: limit number of samples
```


## Citation

If you use this code in your research, please cite:

```bibtex
(to be added)
```

## License

See [LICENSE](../LICENSE) for details.
