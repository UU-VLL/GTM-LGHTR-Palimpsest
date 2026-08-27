# GALS-AHTR

GALS-AHTR (GALS based AttentionHTR) is a model for fine-tuning [Attention-HTR](https://arxiv.org/abs/2201.09390) using the [GALS](https://arxiv.org/abs/2202.08926) method.

The repo can be implemented independently as an HTR model or in combination with [GenHTSR](https://github.com/ever00/GenHTSR) to perform HTR on palimpsests.


## Installation

### Set up environment

After cloning the repo, create a new conda environment with dependencies using
```bash
conda env create -f environment.yml
```

Sometimes one needs to specify torch version and cuda version (TODO: can we get rid of this?)

```bash
pip install torch==2.0.1+cu117 torchvision==0.15.2+cu117 torchaudio==2.0.2     --index-url https://download.pytorch.org/whl/cu117
```



### Download pretrained weights

**CLIP**: there should be a file `./CLIP/clip/bpe_simple_vocab_16e6.txt.gz`, but I don't remember if it is created automatically or if one needs to download it. (TODO)

**Attention-HTR**: `AttentionHTR-General-sensitive.pth` should be downloaded from [here](https://drive.google.com/drive/folders/1h6edewgRUTJPzI81Mn0eSsqItnk9RMeO) as `./model/pretrained_models/AttentionHTR-General-sensitive.pth`


## Project structure 

G-AHTR: 
(Partition dataset) -> (create lmdb dataset -> train clip) -> generate activation map -> create lmdb dataset -> train g-ahtr -> test g-ahtr

AHTR:
(Partition dataset) -> create lmdb dataset ->train ahtr -> text ahtr

### The repo


```
GALS-AHTR
├── *data
│   └── ...
├── *pretrained_models
├── *result_models
├── sh_scripts
├── src
│   ├── AttentionHTR
│   │   ├── train.py
│   │   ├── test.py
│   │   └── ...
│   ├── CLIP
│   │   ├── train.py
│   │   └── ...
│   ├── config
│   │   └── ...
│   ├── data_processing
│   │   └── ...
│   └── extract_activation_maps.py
├── environment.yml
├── README.md
└── requirements.txt
```

*\* files/directories that need to be downloaded or will be generated from the programme.* (TODO: sort this out)

To finetune the model, follow instructions in **Datasets**, **Training** and **Testing**. To implement the model directly, skip to **from directory** in **Testing**.

### Data preperation

For AttentionHTR, do 1, 4; for G-AHTR with original CLIP, do 1, 3, 4; for G-AHTR + fintuning CLIP, do all 4

1. **Generate datasets**: follow [GenHTSR](https://github.com/ever00/GenHTSR) for *MNIST* or *SaintGall*.
*Result*: e.g. for MNIST

```
synthetic_MNIST
├── train
│   ├── undertext   // gt images
│   └── combined    // overlaid images
└── test
    ├── undertext   // gt images
    └── combined    // overlaid images

palimp_MNIST
├── cDDM
│   ├── train/...   // generated undertext images
│   ├── val/...     // generated undertext images
│   ├── test/...    // generated undertext images
│   ├── gt_train.txt    // gt text
│   ├── gt_val.txt
│   └── gt_test.txt
└── pix2pix
    ├── train  
    ├── val
    ├──  test
    ├── gt_train.txt
    ├── gt_val.txt
    └── gt_test.txt
```


2. **G-AHTR: Finetune CLIP (optional):**

Convert to lmdb format (without cropping) using 

```bash
bash sh_scripts/lmdb.sh
```

(*Result*: `./data/<DATASET_NAME>/<VERSION>/lmdb/*`)

then train CLIP via

```bash
bash sh_scripts/train_clip.sh
```

(*Result*: `./result_models/<DATASET_NAME>/<VERSION>/CLIP-<CLIP_VERSION>/*`)


3. **G-AHTR: Extract Activation Maps:**

Activation maps (aka attention/saliency maps) are generated based on the [GALS](https://arxiv.org/abs/2202.08926) method. The prompts used to genrate activation maps are defined in `model_activation/extract_activation_maps.py` (search for "define prompts") and can be customised.

The GALS-AHTR model relies on activation maps to guide training. To extract the activation maps, go to `./src/configs/activation.yaml`, change `DATA.NAME` and `DATA.VERSION` to match what had been partitioned, then run

```bash
bash sh_scripts/activation.sh
```

(*Result*: `./data/<DATASET_NAME>/<VERSION>/activation-<CLIP_VERSION>`)


4. **Convert to lmdb format:**

Change the variables `DATASET_NAME`, `DATASET_VERSION` and `ATTENTION_VERSION` in

For dataset with text overlay, use

```bash
bash sh_scripts/lmdb_activation_synth.sh
```

For dataset with generated undertext, use

```bash
bash sh_scripts/lmdb_activation_palimp.sh
```

(*Result*: `./data/<DATASET_NAME>/<DATASET_VERSION>/lmdb-<CLIP_VERSION>` or similar)


If training only AttentionHTR (i.e. without activation maps), use 

```bash
bash sh_scripts/lmdb_crop.sh
```

(*Result*: `./data/<DATASET_NAME>/<DATASET_VERSION>/lmdb`)


## Training

### Training

Run the below shell script (nohup or scheduler recommended)

```bash
bash sh_scripts/train_g-ahtr.sh
```

or

```bash
bash sh_scripts/train_ahtr.sh
```

(*Result*: `./result_models/<DATASET_NAME>/<DATASET_VERSION>/<MODEL_NAME>/seed<i>`)

## Testing

Change the variables in the below script and run

```bash
bash sh_scripts/test.sh
```

(*Result*: `./result_eval/<DATASET_NAME>/<DATASET_VERSION>/<MODEL_NAME>/[accuracy, cer, norm_ed, preds].csv`)

You can run `result_eval/basic_analysis.py` to perform basic analysis on the results.

## Acknowledgements

This project draws inspiration and incorporates components from the following repositories: [OpenAI/CLIP](https://github.com/openai/CLIP.git), [GALS](https://github.com/spetryk/GALS.git), [GradCAM](https://github.com/jacobgil/pytorch-grad-cam.git), and [AttentionHTR](https://github.com/dmitrijsk/AttentionHTR.git). We thank the authors of these projects for their valuable open-source contributions.