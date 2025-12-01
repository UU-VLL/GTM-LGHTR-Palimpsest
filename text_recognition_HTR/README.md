# GALS-AHTR

GALS-AHTR (GALS based AttentionHTR) is a model for fine-tuning [Attention-HTR](https://arxiv.org/abs/2201.09390) using the [GALS](https://arxiv.org/abs/2202.08926) method.

The repo can be implemented independently as an HTR model or in combination with [GenHTSR](https://github.com/ever00/GenHTSR).


## Installation

### Set up environment

First, run this line to create a new conda environment 
```bash
conda create --name gals-ahtr python=3.10
```
then in the GALS-AHTR/ directory, run this line to install from requirements 
```bash
pip install -r requirements.txt
```
Sometimes one needs to specify torch version and cuda version
```bash
pip install torch==2.0.1+cu117 torchvision==0.15.2+cu117 torchaudio==2.0.2     --index-url https://download.pytorch.org/whl/cu117
```

### Download pretrained weights

**CLIP**: there should be a file `./CLIP/clip/bpe_simple_vocab_16e6.txt.gz`, one needs to download it.

**Attention-HTR**: `AttentionHTR-General-sensitive.pth` should be downloaded from [here](https://drive.google.com/drive/folders/1h6edewgRUTJPzI81Mn0eSsqItnk9RMeO) as `./model/pretrained_models/AttentionHTR-General-sensitive.pth`


## Project structure 

G-AHTR: 
(Partition dataset) -> (create lmdb dataset -> train clip) -> generate activation map -> create lmdb dataset -> train g-ahtr -> test g-ahtr

AHTR:
(Partition dataset) -> create lmdb dataset ->train ahtr -> text ahtr

### The repo

This repo contains the following files:
```
project
│   README.md
│   requirements.txt
│   extract_attention.py: extracts attention (saliency) map from images
│   .gitignore
└───CLIP: the CLIP model
│
└───configs: yaml files that contain configuration details 
│       attention.yaml
│       ...
└───model: contains the model, code for training and testing, and pretrained weights
│   │   test.py
│   │   train.py
│   │   ...
│   └───pretrained_models: contain a file for pretrained weights
│   │       *AttentionHTR-General-sensitive.pth
│   └───modules: components of the model
│           feature_extraction.py
│           ...
└───process_datasets: .py files for processing datasets
│   │   create_lmdb_dataset.py: converts a fold into LMDB format
│   │   partition_iam.py: split the iam (words) dataset, consistent with AttentionHTR
│   │   ...
│   └───iam_partitions: files for partitioning the iam dataset
│           ...
└───result_plot: .py files used to generate plots form validation and test results
│       test_plot.py
│       val_plot.py
│
└───sh_scripts: .sh files used to run .py files in this repo
│       ...
└───*data_processed: processed data from patitioning, attention extraction and lmdb conversion
│       ...
└───*saved_models: resulting models from training
│   └───G-AHTR: contains checkpoint models and log info for 
│       ...
└───*result_test_tables: .csv files generated from test.py, each row is a seed
        ...
```
*\* files/directories that will be generated from the programme.*

To finetune the model, follow instructions in **Datasets**, **Training** and **Testing**. To implement the model directly, skip to **from directory** in **Testing**.

### Datasets

To implement this repo independently, follow the *iam* dataset as an example. To implement based on text seperation, follow [GenHTSR](https://github.com/ever00/GenHTSR) to generate the dataset for *MNIST* or *SaintGall* as an example.

After the dataset is downloaded/generated, follow the following steps to prepare the data for training

**Partition datasets:**
After downloading a dataset, change the variables `DATASET_NAME`, `RAW_DATA_PATH` and `VERSION` in

```bash
sh_scripts/partition.sh
```
to match an available dataset here

| DATASET_NAME | RAW_DATA_PATH              | VERSION |
| --------     | -------                    |-------  |
| iam          | <path>/iam                 |"original"       |
| MNIST        | <path>/synthetic_MNIST     |"original" or "synth"|
| SaintGall    | <path>/synthetic_SaintGall |"original" or "synth"|

then run the script. 

*Result*: `./data_processed/<DATASET_NAME>_<VERSION>_partitioned`

*(You can also change the command line argument `--output_path`, but then you will need to modify `DATA.RAW_DATA_PATH` in `attention.yaml` for extarcting attention, as well as '--inputPath' in `lmdb.sh` for creating LMDB dataset.)*

**Extract Attention (Skip for bare AttentionHTR):**

Attention/saliency map is generated based on the [GALS](https://arxiv.org/abs/2202.08926) method. The prompts used to genrate attention are defined in `extract_attention.py` (search for "define prompts") and can be customised.

The GALS-AHTR model relies on saliency maps to guide training. To extract the saliency maps, go to `./configs/attention.yaml`, change `DATA.NAME` and `DATA.VERSION` to match what had been partitioned, then run

```bash
sh_scripts/attention.sh
```

*Result*: `./data_processed/<DATASET_NAME>_<VERSION>_attention`

**Convert to lmdb format:**

For the datasets acquired above, change the variables `DATASET_NAME`, `DATASET_VERSION` and `ATTENTION_VERSION` in

```bash
sh_scripts/lmdb.sh
```

Note that `DATASET_VERSION` and `ATTENTION_VERSION` need not be the same, in which case the lmdb dataset will be named `<DATASET_NAME>_mix_lmdb`

*Result*: `./data_processed/<DATASET_NAME>_<DATASET_VERSION>_lmdb`


## Training

### Training

Run the below shell script (nohup or scheduler recommended)

```bash
bash sh_scripts/train/g-ahtr-v1.sh
```
### Resulting models

Independently: AHTR and G-AHTR models on iam and Imgur5K

Depending on text image separation, with MNIST as an example: 

  AHTR_MNIST, AHTR_MNIST_synth, G-AHTR_MNIST, G-AHTR_MNIST_synth

## Testing

If you have created lmdb datasets following the **Datasets** section, go to **from lmdb**; otherwise, follow **from directory** to test on raw data. Note that the latter will still create an lmdb dataset.

### from lmdb
Run the below shell script

```bash
bash sh_scripts/test/g-ahtr-v1.sh
```

### from directory


## Acknowledgements

etc...

## Reference

etc...
