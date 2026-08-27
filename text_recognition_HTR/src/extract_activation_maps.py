# Based on GALS/extract_attention.py

import os
import sys
from tqdm import tqdm
import argparse

from omegaconf import OmegaConf
import numpy as np
import torch
import torchvision
from torch.cuda.amp import autocast
from torchvision import transforms

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from AttentionHTR import attention_utils as au
from src.CLIP.clip import clip

# Only plot/save visuals for these specific files
FILE_LIST = ["page59_line02-alitem.png", "page39_line15-itaq.png"]

parser = argparse.ArgumentParser()
parser.add_argument('--config', type=str, required=True)
parser.add_argument('overrides', nargs='*', help="Any key=value arguments to override config values")

flags  = parser.parse_args()
overrides = OmegaConf.from_cli(flags.overrides)
cfg       = OmegaConf.load(flags.config)
args      = OmegaConf.merge(cfg, overrides)

# Reproducibility
seed = 0
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

DEVICE = 'cuda' if 'CUDA_VISIBLE_DEVICES' in os.environ else 'cpu'

SAVE_PATH = args.DATA.OUTPUT_PATH
os.makedirs(SAVE_PATH, exist_ok=True)

save_config_path = os.path.join(SAVE_PATH, 'extract_attention_config.yaml')
with open(save_config_path, 'w') as f:
    OmegaConf.save(config=args, f=save_config_path)

def main(args):
    DATA_PATH = args.DATA.INPUT_PATH
    GT_PATH = args.DATA.GT_PATH
    filenames = {}
    for partition in ['train', 'val', 'test']:
        file_path = os.path.join(GT_PATH, f'gt_{partition}.txt')
        if not os.path.exists(file_path): continue
        
        file_list = []
        with open(file_path, 'r') as file:
            for line in file:
                file_list.append(line.split())
        filenames[partition] = file_list

    if args.APPROACH == 'clip':
        model, preprocess = clip.load(args.MODEL_TYPE, device=DEVICE, jit=False)
        if args.PRETRAINED_PATH:
            model.load_state_dict(torch.load(args.PRETRAINED_PATH, map_location=DEVICE))

        # Adjust transforms to remove CenterCrop
        new_transforms = []
        for t in preprocess.transforms:
            if isinstance(t, transforms.Resize):
                new_transforms.append(transforms.Resize((224,224), interpolation=transforms.InterpolationMode.BICUBIC))
            elif not isinstance(t, transforms.CenterCrop):
                new_transforms.append(t)
        transform = transforms.Compose(new_transforms)
    else:
        raise NotImplementedError

    is_tty = sys.stdout.isatty()

    with autocast():

        all_files = [f for f in os.listdir(DATA_PATH) if os.path.isfile(os.path.join(DATA_PATH, f))]

        for partition, files in filenames.items():
            print(f">>> Processing {partition} partition")
            for f in tqdm(files, disable=not is_tty):
                img_name = f[0]
                label = f[1]
                
                # Check if we should save visualization for this file
                current_vis_path = None
                if any(target in img_name for target in FILE_LIST):
                    current_vis_path = os.path.join(SAVE_PATH, 'vis', os.path.splitext(os.path.basename(img_name))[0])
                    os.makedirs(current_vis_path, exist_ok=True)


                if args.DATA.TEXT_INPUT_FORMAT == "barewords":
                    prompt = [label]
                elif args.DATA.TEXT_INPUT_FORMAT == "nl":
                    prompt = [f"A photo of a handwritten word {label}"]
                

                clip_text = clip.tokenize(prompt).to(DEVICE)

                if img_name in all_files:
                    matching_file = img_name
                else:
                    search_query = os.path.splitext(os.path.basename(img_name))[0]
                    matching_file = next(
                        (filename for filename in all_files if search_query in filename),
                        None
                    )
                    
                if matching_file:
                    img_full_path = os.path.join(DATA_PATH, matching_file)
                else:
                    print(f'Warning: No file found containing "{img_name}" in {DATA_PATH}')
                    continue

            
                if args.ATTENTION_TYPE == 'transformer':
                    attention = au.transformer_attention(
                        model, transform, img_full_path, prompt, clip_text, DEVICE,
                        save_vis_path=current_vis_path, resize=False
                    )
                elif args.ATTENTION_TYPE == 'gradcam':
                    attention = au.clip_gcam(
                        model, transform, img_full_path, prompt, clip_text, args.TARGET_LAYER, DEVICE,
                        save_vis_path=current_vis_path, resize=False
                    )
                else:
                    raise NotImplementedError

                # Save .pth file
                tail = img_name.split(SAVE_PATH)[-1]
                save_filepath = os.path.join(SAVE_PATH, tail.replace('.png', '.pth').replace('.jpg', '.pth'))
                os.makedirs(os.path.dirname(save_filepath), exist_ok=True)
                
                torch.save(attention, save_filepath)

if __name__ == '__main__':
    main(args)