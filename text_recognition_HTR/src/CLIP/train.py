"""This file is for funetuning CLIP"""


import os
import sys
import torch
import torch.nn as nn
from tqdm import tqdm
import argparse

import clip

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from AttentionHTR.dataset import Batch_Balanced_Dataset


# TODO: add evaluation, save checkpoint from best performing model only

def train_clip(opt):

    SAVE_DIR = os.path.join("result_models", opt.exp_name)

    os.makedirs(SAVE_DIR, exist_ok=True)
    print(f"Training results will be saved at {SAVE_DIR}")
    

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model, preprocess = clip.load("ViT-B/32", device=device, jit=False)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-6, betas=(0.9, 0.98), eps=1e-6, weight_decay=0.01
    )

    for name, param in model.named_parameters():
        param.requires_grad = True

    opt.select_data = opt.select_data.split('-')
    opt.batch_ratio = opt.batch_ratio.split('-')
    train_dataset = Batch_Balanced_Dataset(opt)

    criterion = nn.CrossEntropyLoss(ignore_index=0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6, weight_decay=1e-4)

    temperature = 0.07
    model.train()
    model.float()
    is_tty = sys.stdout.isatty()
    for epoch in range(opt.num_epoch):
        epoch_loss_sum = 0
        for iter in tqdm(range(train_dataset.number_dataset // opt.batch_size), disable=not is_tty):
            try:
                image_tensors, labels, gt_attention, file_names = train_dataset.get_batch()
            except:
                image_tensors, labels, gt_attention = train_dataset.get_batch()
                
            if opt.text_input_format == "barewords":
                labels = [w for w in labels]
            elif opt.text_input_format == "nl":
                labels = [f"A photo of a handwritten word {w}" for w in labels]
            
            images = torch.nn.functional.interpolate(image_tensors, size=(224, 224), mode='bilinear', align_corners=False)

            images = images.to(device)
            if images.shape[1] == 1:
                images = images.repeat(1, 3, 1, 1)
            

            # Do NOT require gradients on raw images
            image_features = model.encode_image(images)
            text_tokens = clip.tokenize(labels).to(device)
            text_features = model.encode_text(text_tokens)

            # Normalize features (important!)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            logits = image_features @ text_features.T / temperature

            B = images.shape[0]
            target_labels = torch.arange(B, device=device)

            loss = (criterion(logits, target_labels) + criterion(logits.T, target_labels)) / 2

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # prevent exploding gradients
            optimizer.step()

            epoch_loss_sum += loss.item()

        print(f"Epoch {epoch+1}/{opt.num_epoch}: loss {epoch_loss_sum/(train_dataset.number_dataset//opt.batch_size):.4f}")

    torch.save(model.state_dict(), os.path.join(SAVE_DIR, "weights.pth"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp_name', help='Where to store logs and models')
    parser.add_argument('--train_data', required=True, help='path to training dataset')
    parser.add_argument('--valid_data', required=True, help='path to validation dataset')
    parser.add_argument('--workers', type=int, help='number of data loading workers', default=4)
    parser.add_argument('--batch_size', type=int, default=192, help='input batch size')
    parser.add_argument('--num_epoch', type=int, default=20, help='number of iterations to train for')
    # parser.add_argument('--valInterval', type=int, default=2000, help='Interval between each validation')
    """ Data processing """
    parser.add_argument('--select_data', type=str, default='MJ-ST',
                        help='select training data (default is MJ-ST, which means MJ and ST used as training data)')
    parser.add_argument('--batch_ratio', type=str, default='0.5-0.5',
                        help='assign ratio for each selected data in the batch')
    parser.add_argument('--total_data_usage_ratio', type=str, default='1.0',
                        help='total data usage ratio, this ratio is multiplied to total number of data.')
    parser.add_argument('--batch_max_length', type=int, default=25, help='maximum-label-length')
    parser.add_argument('--imgH', type=int, default=32, help='the height of the input image')
    parser.add_argument('--imgW', type=int, default=100, help='the width of the input image')
    parser.add_argument('--rgb', action='store_true', help='use rgb input')
    parser.add_argument('--character', type=str,
                        default='0123456789abcdefghijklmnopqrstuvwxyz', help='character label')
    parser.add_argument('--sensitive', action='store_true', help='for sensitive character mode')
    parser.add_argument('--PAD', action='store_true', help='whether to keep ratio then pad for image resize')
    parser.add_argument('--data_filtering_off', action='store_true', help='for data_filtering_off mode')
    parser.add_argument('--text_input_format', type=str, help='barewords or nl')

    opt = parser.parse_args()

    opt.num_class = len(opt.character)

    train_clip(opt)
