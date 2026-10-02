# GTM-LGHTR-Palimpsest

Code repository for *Generative Text Modeling and Language-Guided Visual Attention for Deciphering Palimpsests*, an approach towards automated palimpsest handwritten text modeling for under-text recovery.

## Overview

This repository implements a comprehensive pipeline for palimpsest under-text recovery, consisting of two main components:

1. **Text Separation**: Generative models for separating and recovering under-text from palimpsest images
2. **Text Recognition**: Handwritten text recognition (HTR) and language-guidance for transcribing the recovered under-text

## Project Structure

```
GTM-LGHTR-Palimpsest/
├── palimpsest_datasets/      # Palimpsest datasets, to be released
│   └── ...                   
├── text_separation/          # Text separation module
│   ├── train_script/         # Training scripts for different models and datasets
│   ├── saved_models/         # Pre-trained model checkpoints
│   ├── eval_text_separation.py
│   ├── generate_predictions.py
│   ├── sbatch_train.sh
│   ├── README.md             # Refer to README in this folder for more details
│   └── ...
├── text_recognition_HTR/     # Text recognition module
│   ├── README.md             # Refer to README in this folder for more details
│   └── ...
├── LICENSE
└── README.md
```

## Text Separation

The text separation module implements multiple generative models for recovering under-text from palimpsest images:

### Supported Models
- **cDDM1**: Conditional Diffusion Model (variant 1)
- **cDDM2**: Conditional Diffusion Model (variant 2)
- **Pix2Pix**: Image-to-image translation using conditional GANs
- **FlowMatching**: Continuous normalizing flows for image generation

### Supported Palimpsest Datasets
- **Synthetic MNIST**: We designed a synthetic palimpsest dataset based on MNIST digits. We will make this dataset publicly available.
- **Synthetic Georgian**: Synthetic MSI Images of Georgian Palimpsests by Jampour et al. University of Hamburg.
- **Synthetic Saint Gall**: We designed a synthetic variant of the Saint Gall dataset. We will make this dataset publicly available.

### Features
- Training scripts for all model-dataset combinations
- Evaluation and prediction generation utilities
- Joint progress visualization for comparing model outputs
- Support for both train and test set evaluation

## Text Recognition

The text recognition module provides HTR capabilities for transcribing the recovered under-text.

### Supported Models
- **AHTR**: Attention HTR: a handwritten text recognition method based on attention encoder-decoder networks
- **G-AHTR**: Language-Guided AttentionHTR

### Features
- Fine-tuning scripts for CLIP on given dataset
- Training scripts for all model-dataset combinations
- Evaluation and visualization utilities
- Detailed bash scripts for both train, test, and debug


## Installation

Please follow the detailed instructions in each sub-module.

## Training

Training scripts and usages can be found within each subfolder.

## Reproducing Results

Please follow the detailed instructions in each subfolder.

## Citation

If you use this code in your research, please cite:

```bibtex
(to be added)
```

## Acknowledgement

This research was supported by the Kjell and Märta Beijer Foundation, and the Wallenberg AI, Autonomous Systems and Software Program (WASP) funded by the Knut and Alice Wallenberg Foundation. Computational resources were provided on the Berzelius system funded by the Knut and Alice Wallenberg foundation and operated by NAISS.

## License

See [LICENSE](LICENSE) for details.
