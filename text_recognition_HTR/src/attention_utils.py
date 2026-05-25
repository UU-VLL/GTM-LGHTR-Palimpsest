import os
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
import matplotlib
import matplotlib.pyplot as plt

matplotlib.use('Agg')

def transformer_attention(model, preprocess, file_path, text_list, tokenized_text, device,
                          save_vis_path=None, resize=False):
    image = preprocess(Image.open(file_path)).unsqueeze(0).to(device)
    logits_per_image, _ = model(image, tokenized_text)
    probs = logits_per_image.softmax(dim=-1).detach().cpu().numpy()

    attentions = []
    unnormalized_attentions = []
    for idx in range(len(text_list)):
        one_hot = torch.zeros((1, logits_per_image.size()[-1]), device=device)
        one_hot[0, idx] = 1
        loss = torch.sum(one_hot * logits_per_image)
        
        model.zero_grad()
        loss.backward(retain_graph=True)

        resblocks = list(dict(model.visual.transformer.resblocks.named_children()).values())
        num_tokens = resblocks[0].attn_probs.shape[-1]
        R = torch.eye(num_tokens, device=device, dtype=resblocks[0].attn_probs.dtype)
        
        for blk in resblocks:
            cam = blk.attn_probs.reshape(-1, blk.attn_probs.shape[-1], blk.attn_probs.shape[-1])
            grad = blk.attn_grad.reshape(-1, blk.attn_grad.shape[-1], blk.attn_grad.shape[-1])
            cam = (grad * cam).clamp(min=0).mean(dim=0)
            R += torch.matmul(cam, R)
            
        image_relevance = R[0, 1:].reshape(1, 1, 7, 7).detach().float().cpu()
        
        unnormalized_attentions.append(image_relevance)
        attentions.append(normalize(image_relevance))

    if save_vis_path:
        plot_attention_helper(image, attentions, unnormalized_attentions, probs, text_list, 
                              save_vis_path=save_vis_path, resize=resize)

    return {
        'unnormalized_attentions': torch.cat(unnormalized_attentions),
        'attentions': torch.cat(attentions),
        'text_list': text_list,
        'probs': probs
    }

def clip_gcam(model, preprocess, file_path, text_list, tokenized_text, layer, device,
              save_vis_path=None, resize=False):
    from torchray.attribution.grad_cam import grad_cam as tr_gradcam
    image = preprocess(Image.open(file_path)).unsqueeze(0).to(device)

    image_features = model.encode_image(image)
    text_features = model.encode_text(tokenized_text).detach()
    
    image_features_norm = image_features.norm(dim=-1, keepdim=True)
    text_features_new = text_features / text_features.norm(dim=-1, keepdim=True)
    
    logits_per_image = (model.logit_scale.exp() * (image_features / image_features_norm) @ text_features_new.t())
    probs = logits_per_image.softmax(dim=-1).detach().cpu().numpy()

    attentions = []
    unnormalized_attentions = []
    for i in range(len(text_list)):
        text_prediction = (text_features_new[[i]] * image_features_norm)
        saliency = tr_gradcam(model.visual, image.type(model.dtype), text_prediction, saliency_layer=layer)
        saliency = saliency.detach().float().cpu()
        unnormalized_attentions.append(saliency)
        attentions.append(normalize(saliency))

    if save_vis_path:
        plot_attention_helper(image, attentions, unnormalized_attentions, probs, text_list, 
                              save_vis_path=save_vis_path, resize=resize)

    return {
        'unnormalized_attentions': torch.cat(unnormalized_attentions),
        'attentions': torch.cat(attentions),
        'text_list': text_list,
        'probs': probs
    }

def normalize(sal):
    B, C, H, W = sal.shape
    sal = sal.view(B, -1)
    sal_min = sal.min(dim=1, keepdim=True)[0]
    sal_max = sal.max(dim=1, keepdim=True)[0]
    sal = (sal - sal_min) / (sal_max - sal_min + 1e-8)
    return sal.view(B, C, H, W)

def show_cam_on_image(img, attention):
    heatmap = cv2.applyColorMap(np.uint8(255 * attention), cv2.COLORMAP_JET)
    heatmap = np.float32(cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)) / 255
    cam = heatmap + np.float32(img)
    return cam / np.max(cam)

def plot_attention_helper(image, attentions, unnormalized_attentions, probs, text_list,
                          save_vis_path=None, resize=False):
    if not save_vis_path: return
    os.makedirs(save_vis_path, exist_ok=True)

    image_vis = image[0].permute(1, 2, 0).detach().cpu().numpy()
    image_vis = (image_vis - image_vis.min()) / (image_vis.max() - image_vis.min() + 1e-8)
    plt.imsave(os.path.join(save_vis_path, "image.png"), np.clip(image_vis, 0, 1))

    sort = np.argsort(probs)[0][::-1]
    for rank, idx in enumerate(sort):
        sal_map = unnormalized_attentions[idx]
        if not resize:
            sal_map = F.interpolate(sal_map, image.shape[2:], mode="bilinear", align_corners=False)
        sal_map = normalize(sal_map)[0][0].numpy()

        vis = show_cam_on_image(image_vis, sal_map)
        safe_prompt = "".join([c if c.isalnum() else "_" for c in text_list[idx]])
        filename = "clip_map.png" if (len(text_list) == 1 or rank == 0) else f"clip_map_{safe_prompt}.png"
        plt.imsave(os.path.join(save_vis_path, filename), np.clip(vis, 0, 1))

def plot_bare_map(images, pred_maps, text_list, save_path_list):
    """
    Requirement 2: Saves results under .../vis/{filename}/001.png, 002.png etc.
    save_path_list is a list of strings/None of length Batch_Size
    """
    if save_path_list is None:
        return

    images = (images - images.min()) / (images.max() - images.min() + 1e-8)
    # Resize activation maps to image size
    pred_maps = F.interpolate(pred_maps, images.shape[2:], mode="bilinear", align_corners=False)

    for idx, (img, act_map, save_path) in enumerate(zip(images, pred_maps, save_path_list)):
        # Skip if this specific image in the batch isn't in FILE_LIST
        if save_path is None:
            continue
            
        os.makedirs(save_path, exist_ok=True)

        act_map = act_map.unsqueeze(0).mean(dim=1, keepdim=True)
        arr = np.uint8(255 * normalize(act_map)[0, 0].detach().cpu().numpy())
        
        heatmap = cv2.applyColorMap(arr, cv2.COLORMAP_JET)
        heatmap = np.float32(cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)) / 255
        
        img_np = img.permute(1, 2, 0).cpu().numpy()
        if img_np.shape[-1] == 1:
            img_np = np.repeat(img_np, 3, axis=2)
            
        vis = (heatmap + np.float32(img_np)) / 2.0
        
        # Requirement 2: 001, 002, etc numbering
        existing_files = [f for f in os.listdir(save_path) if f.endswith('.png')]
        next_num = len(existing_files) + 1
        img_save_path = os.path.join(save_path, f"{next_num:03d}.png")

        plt.imsave(img_save_path, np.clip(vis, 0, 1))


def compute_gradcam(fmaps, logits, character, max_length, labels, device, images=None, 
                    resize=True, resize_shape=None, save_vis_path=None):
    # # Mapping and One-hot logic...
    # char_to_index = {char: idx+1 for idx, char in enumerate(sorted(character))}
    # label_indices = [[char_to_index.get(char, 0) for char in label] for label in labels]
    # padded = [l + [0]*(max_length - len(l)) for l in label_indices]
    # ids = torch.tensor(padded, device=device).unsqueeze(-1)
    # FIX: Match AttnLabelConverter: 0=[GO], 1=[s], then classes follow `character` string order
    # (not sorted), same as model/modules prediction embedding indices.
    char_to_index = {c: 2 + i for i, c in enumerate(character)}
    s_idx = 1  # [s] token index
    T = logits.size(1)
    rows = []
    for label in labels:
        row = [char_to_index[c] for c in label]
        row.append(s_idx)
        if len(row) > T:
            row = row[:T]
        else:
            row = row + [0] * (T - len(row))
        rows.append(row)
    ids = torch.tensor(rows, device=device, dtype=torch.long).unsqueeze(-1)
    
    one_hot = torch.zeros_like(logits).scatter_(2, ids, 1.0)
    grads = torch.autograd.grad(logits, fmaps, grad_outputs=one_hot, retain_graph=True)[0]
    weights = F.adaptive_avg_pool2d(grads, 1)
    gcam = F.relu(torch.mul(fmaps, weights).sum(dim=1, keepdim=True))

    if resize and resize_shape:
        gcam = F.interpolate(gcam, resize_shape, mode="bilinear", align_corners=False)

    gcam = normalize(gcam)

    if save_vis_path:
        # plot_bare_map(images=images, pred_maps=fmaps, text_list=labels, save_path_list=save_vis_path)
        # Overlay the actual GradCAM saliency, not raw fmaps (was a bug).
        plot_bare_map(images=images, pred_maps=gcam, text_list=labels, save_path_list=save_vis_path)

    
    return gcam