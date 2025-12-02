# Based on GALS/extract_attention.py

import os
import sys
import argparse
from torch.cuda.amp import autocast

from omegaconf import OmegaConf
import numpy as np
import torch
from torchvision import transforms
import torchvision
from CLIP.clip import clip
from tqdm import tqdm

from model import attention_utils as au


parser = argparse.ArgumentParser()

parser.add_argument('--config', type=str, required=True)
parser.add_argument('overrides', nargs='*', help="Any key=value arguments to override config values "
                                                "(use dots for.nested=overrides)")

flags  = parser.parse_args()
overrides = OmegaConf.from_cli(flags.overrides)
cfg       = OmegaConf.load(flags.config)
args      = OmegaConf.merge(cfg, overrides)
args.yaml = flags.config

# reproducibility
seed = 0
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

DEVICE = 'cuda' if 'CUDA_VISIBLE_DEVICES' in os.environ else 'cpu'

# ***** Set dataset *****

SAVE_PATH = args.DATA.OUTPUT_PATH

if not os.path.exists(SAVE_PATH):
    print('>>> Creating folder: {}'.format(SAVE_PATH))
    os.makedirs(SAVE_PATH)
else:
    print('>>> Path exists: {}\n Attention will be overwritten.'.format(SAVE_PATH))

save_config_path = os.path.join(SAVE_PATH, 'extract_attention_config.yaml')
print('>>> Saving config to {}'.format(save_config_path))
with open(save_config_path, 'w') as f:
    OmegaConf.save(config=args, f=save_config_path)


def main(args):
    # Create dataset only to get filenames.
    DATA_PATH = args.DATA.INPUT_PATH

    filenames = {}
    for partition in ['train', 'val', 'test']:
        
        file_path = os.path.join(DATA_PATH, f'gt_{partition}.txt')
        file_name = []
            
        # Read the file line by line
        with open(file_path, 'r') as file:
            for line in file:
                # Split the line and extract the first column
                newline = line.split()
                file_name.append(newline)
            # Store the list in the dictionary, keyed by the file name
            filenames[partition.rsplit('.', 1)[0]] = file_name



    if args.APPROACH == 'clip':
        print('>>> Loading {} CLIP model'.format(args.MODEL_TYPE))
        model, preprocess = clip.load(args.MODEL_TYPE, device=DEVICE, jit=False)

        if args.PRETRAINED_PATH:
            model.load_state_dict(torch.load(args.PRETRAINED_PATH, map_location=DEVICE))

        preprocess_no_crop = []
        for t in preprocess.transforms:
            if type(t) == torchvision.transforms.transforms.Resize:
                preprocess_no_crop.append(
                    transforms.Resize((224,224), interpolation=transforms.InterpolationMode.BICUBIC)
                )
            else:
                if type(t) != torchvision.transforms.transforms.CenterCrop:
                    preprocess_no_crop.append(t)
        preprocess = transforms.Compose(preprocess_no_crop)

        transform = preprocess
    else:
        raise NotImplementedError

    is_tty = sys.stdout.isatty()
    num_visualized = 0

    with autocast():
        for index, partition in enumerate(filenames):
            for i, f in enumerate(tqdm((file for file in filenames[partition]), total = len(filenames[partition]), disable=not is_tty)):
                tail = f[0].split(SAVE_PATH)[-1]
                tail_path = os.path.join(SAVE_PATH, *tail.split(os.sep)[:-1])
                os.makedirs(tail_path, exist_ok=True)
                plot_vis = (i % 50 == 0) and num_visualized < 30
                if plot_vis:
                    num_visualized += 1
                os.makedirs(os.path.join(SAVE_PATH, 'vis'), exist_ok=True)
                save_vis_path = os.path.join(
                    os.path.join(
                        SAVE_PATH,
                        'vis',
                        tail.split(os.sep)[-1]
                    )
                )

                ############################ define prompts ############################
                # prompts = [f'A photo of a hand-written word.']      # v1
                # prompts = [f"A photo of a hand-written word '{f[1]}'."]        # v3
                prompts = [f"{f[1]}"]   # barewords

                clip_text = clip.tokenize(prompts).to(DEVICE)
            
                attention = None
                if args.ATTENTION_TYPE == 'transformer':
                    attention = au.transformer_attention(
                        model,
                        transform,
                        os.path.join(DATA_PATH, partition, f[0]),      # path
                        text_list=prompts,
                        tokenized_text=clip_text,
                        device=DEVICE,
                        plot_vis=plot_vis,
                        save_vis_path=save_vis_path,
                        resize=False
                    )
                elif args.ATTENTION_TYPE == 'gradcam':
                    attention = au.clip_gcam(
                        model,
                        transform,
                        os.path.join(DATA_PATH, partition, f[0]),      # path
                        text_list=prompts,
                        tokenized_text=clip_text,
                        layer=args.TARGET_LAYER,
                        device=DEVICE,
                        plot_vis=plot_vis,
                        save_vis_path=save_vis_path,
                        resize=False
                    )
                else:
                    raise NotImplementedError
                assert attention is not None
                save_filepath = os.path.join(SAVE_PATH, tail.strip(os.sep))
                save_filepath = save_filepath.replace('.png', '.pth')
                save_filepath = save_filepath.replace('.jpg', '.pth')

                for value in attention.values():
                    if isinstance(value, torch.Tensor):
                        value.detach().cpu()
                    

                torch.save(attention, save_filepath)
            print(f"Progress: {index}/{len(filenames)}")


if __name__ == '__main__':
    main(args)