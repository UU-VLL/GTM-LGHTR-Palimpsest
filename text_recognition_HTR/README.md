# G-AHTR

G-AHTR (GALS-based/Guided AttentionHTR) is a model based on [Attention-HTR](https://arxiv.org/abs/2201.09390) and fine-tuned using the [GALS](https://arxiv.org/abs/2202.08926) method.

This repo can be implemented independently as an HTR model or in combination with the text separation models in [text_separation/](../text_separation/).


## Installation

### Set up environment

If there is no environment in use, run this line to create a new conda environment; otherwise skip this line.
```bash
conda create --name g-ahtr python=3.10
```
then in the text_recognition_HTR/ directory, run this line to install from requirements 
```bash
pip install -r requirements.txt
```
Sometimes one needs to specify torch version and cuda version adapting to the local system, e.g.:
```bash
pip install torch==2.0.1+cu117 torchvision==0.15.2+cu117 torchaudio==2.0.2     --index-url https://download.pytorch.org/whl/cu117
```

### Download pretrained weights

**CLIP**: there should be a file `./CLIP/clip/bpe_simple_vocab_16e6.txt.gz`, if not it can be downloaded from [HuggingFace/LanguageBind/](https://huggingface.co/spaces/LanguageBind/LanguageBind/resolve/main/open_clip/bpe_simple_vocab_16e6.txt.gz).

**Attention-HTR**: `AttentionHTR-General-sensitive.pth` should be downloaded from [here](https://drive.google.com/drive/folders/1h6edewgRUTJPzI81Mn0eSsqItnk9RMeO) as `./model/pretrained_models/AttentionHTR-General-sensitive.pth`

## Repo structure

This repo contains the following files:
```
project
│   README.md
│   requirements.txt
│   extract_activation_map.py: extracts attention (saliency) map from images
│   train_clip.py: fine-tune CLIP on input dataset
└───CLIP: the CLIP model
│
└───configs: yaml files that contain configuration details 
│       activation.yaml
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
└───*all_datasets: folder to store all input datasets (from download or prior generation)
│       ...
└───*data_processed: processed data created from patitioning, attention extraction and lmdb conversion
│       ...
└───*saved_models: resulting models from training
│   └───G-AHTR: contains checkpoint models and log info for 
│       ...
└───*result_tables: .csv files generated from test.py, each row is a seed
        ...
```
*\* files/directories that will be generated from the programme.*

## Execution pipeline 

G-AHTR: 
(Partition dataset) -> (create lmdb dataset -> train clip) -> generate activation map -> create lmdb dataset -> train g-ahtr -> test g-ahtr

AHTR:
(Partition dataset) -> create lmdb dataset ->train ahtr -> text ahtr

To start from scratch, i.e. train HTR models and test, follow instructions in **Datasets**, **Training** and **Testing**. To apply the pre-trained model directly, skip the followings and jump to **from directory** in **Testing**.

### Datasets

To implement G-AHTR independently, use an raw HTR dataset for example *iam* or *MNIST*. To implement the combined pipeline, i.e. HTR based on text seperation, follow [text_separation/](../text_separation/) to first generate the dataset for *MNIST* or *SaintGall*.

After the dataset is downloaded/generated, follow the following steps to prepare the data for training

**Partition datasets:**
Change the variables `DATASET_NAME`, `RAW_DATA_PATH` and `VERSION` in

```bash
sh_scripts/partition.sh
```
to match the dataset format like the following (subject to different input paths)

| DATASET_NAME | RAW_DATA_PATH              | VERSION |
| --------     | -------                    |-------  |
| iam          | <path>/iam                 |"original"       |
| MNIST        | <path>/synthetic_MNIST     |"original" or "synth"|
| SaintGall    | <path>/synthetic_SaintGall |"original" or "synth"|

then run the script. 

*Result*: `./data_processed/<DATASET_NAME>_<VERSION>_partitioned`

*(You can also change the command line argument `--output_path`, but then you will need to modify `DATA.RAW_DATA_PATH` in `attention.yaml` for extracting attention, as well as '--inputPath' in `lmdb.sh` for creating LMDB dataset.)*


**Convert to lmdb format:**

For the datasets acquired above, change the variables `DATASET_NAME` and `DATASET_VERSION` in

```bash
sh_scripts/lmdb.sh
```
, and then run the script to generate LMDB (Lightning Memory-Mapped Database) for the dataset.

*Result*: `./data_processed/<DATASET_NAME>_<DATASET_VERSION>_lmdb`


**Fine-tune CLIP (Skip for bare AttentionHTR):**
To use the vision-language model (CLIP) to guide the AHTR model, we first need to fine-tune the CLIP model on the train set to align the input images and their lables (texts). The fine-tuning process can be executed by running

```bash
sh_scripts/train_clip.sh
```
with the same variables `DATASET_NAME` and `DATASET_VERSION`, and a selected CLIP version `CLIP_VERSION`.

*Result*: `./saved_models/CLIP_<CLIP_VERSION>_<DATASET_NAME>_<DATASET_VERSION>/`


**Extract Attention (Skip for bare AttentionHTR):**

After fine-tuning CLIP, we use its language-aligned attention maps to regularise the training of the HTR model. Attention/saliency map is generated based on the [GALS](https://arxiv.org/abs/2202.08926) method. The prompts used to genrate attention are defined in `extract_activation_map.py` (as variable "prompts") and can be customised.

The G-AHTR model relies on saliency maps to calculate the activation loss to guide training. To extract the saliency maps, first change the `INPUT_PATH` and `PRETRAINED_PATH` in `./configs/activation.yaml` to match the dataset path and the fine-tuned CLIP model path, then run

```bash
sh_scripts/activation.sh
```

*Result*: `./data_processed/<DATASET_NAME>_<CLIP_VERSION>_<DATASET_VERSION>_attention`


**Convert all to lmdb format (Skip for bare AttentionHTR):**

For the datasets and attentions acquired above, change the variables `DATASET_NAME`, `DATASET_VERSION` and `CLIP_VERSION` in

```bash
sh_scripts/lmdb_after_attn.sh
```
to match the above settings, then run the script to generate the LMDB.

*Result*: `./data_processed/<DATASET_NAME>_<CLIP_VERSION>_<DATASET_VERSION>_lmdb`


## Training

### Training

Run the below shell script (nohup or scheduler recommended)

```bash
bash sh_scripts/train_g-ahtr.sh
```
to start training G-AHTR. For training AHTR, use 
```bash
bash sh_scripts/train_ahtr.sh
```
or 
```bash
bash sh_scripts/train_both.sh
```
to train them together.


### Resulting models

The training logs and best model weights will be saved in `./saved_models/` under name 

  AHTR\_<DATASET_NAME>\_<DATASET_VERSION>, G-AHTR_<DATASET_NAME>_<DATASET_VERSION>, ...

subject to the input dataset name and version.

## Testing

If you have created lmdb datasets following the **Datasets** section, go to **from lmdb**; Otherwise, repeat **Partition datasets:** and **Convert to lmdb format:** in the above **Datasets** section to partition raw data and convert into an lmdb. Note that the latter should create an lmdb dataset `./data_processed/xxxx_lmdb`.

### from lmdb
Run the below shell script

```bash
bash sh_scripts/test/g-ahtr-v1.sh
```

*Result*: Tables of metrics stored in csv format, within `./result_tables`

### plot results

```bash
python result_plot/test_plot.py
```
Note that you may need to change the variables in `test_plot.py` to match the previous generated results.

*Result*: Boxplot of metrics, in `./result_plot`


## Acknowledgements

This project draws inspiration and incorporates components from the following repositories: [OpenAI/CLIP](https://github.com/openai/CLIP.git), [GALS](https://github.com/spetryk/GALS.git), [GradCAM](https://github.com/jacobgil/pytorch-grad-cam.git), and [AttentionHTR](https://github.com/dmitrijsk/AttentionHTR.git). We thank the authors of these projects for their valuable open-source contributions.