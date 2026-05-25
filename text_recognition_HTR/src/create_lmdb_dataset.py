import fire
import os
import lmdb
import cv2
import torch
import io
from tqdm import tqdm
import numpy as np

def checkImageIsValid(imageBin):
    if imageBin is None:
        return False
    imageBuf = np.frombuffer(imageBin, dtype=np.uint8)
    img = cv2.imdecode(imageBuf, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return False
    imgH, imgW = img.shape[0], img.shape[1]
    if imgH * imgW == 0:
        return False
    return True

def writeCache(env, cache):
    with env.begin(write=True) as txn:
        for k, v in cache.items():
            txn.put(k, v)

def createDataset(inputPath, gtFile, outputPath, activationPath=None, autocropSize = None, checkValid=True):
    os.makedirs(outputPath, exist_ok=True) # Changed to exist_ok=True for convenience
    env = lmdb.open(outputPath, map_size=1099511627776)
    cache = {}
    cnt = 1

    # 1. Pre-scan the input folder to find all actual files
    print(f"Scanning directory: {inputPath}...")
    all_files = [f for f in os.listdir(inputPath) if os.path.isfile(os.path.join(inputPath, f))]
    
    with open(gtFile, 'r', encoding='utf-8') as data:
        datalist = data.readlines()

    nSamples = len(datalist)
    for i in tqdm(range(nSamples)):
        try:
            line_parts = datalist[i].strip('\n').split('\t')
            if len(line_parts) >= 2:
                imagePath, label = line_parts[0], line_parts[-1]
            else:
                # fallback for space separation
                imagePath, label = datalist[i].strip('\n').replace(' ', '\t').split('\t')
        except Exception as e:
            print(f"Skipping line {i} due to parse error: {e}")
            continue

        # 2. Extract base name (remove .png from search query if present)
        search_query = os.path.splitext(os.path.basename(imagePath))[0]

        filename = search_query+".png"
        if filename in all_files:
            targetPath = os.path.join(inputPath, filename)
        else:
            print(f'Warning: No file found containing "{search_query}" in {inputPath}')
            continue


        # Read and validate image
        with open(targetPath, 'rb') as f:
            imageBin = f.read()
        
        if checkValid:
            try:
                if not checkImageIsValid(imageBin):
                    print('%s is not a valid image' % targetPath)
                    continue
            except:
                print('error occured', i)
                continue

        img_np = cv2.imdecode(np.frombuffer(imageBin, np.uint8), cv2.IMREAD_GRAYSCALE)
        
        activation_maps = None
        activationBin = None

        if activationPath:
            activationFile = os.path.join(activationPath, search_query + ".pth")
            if os.path.exists(activationFile):
                try:
                    activationData = torch.load(activationFile, map_location='cpu')
                    # Just get the tensor, don't serialize to Bin yet
                    activation_maps = activationData.get('attentions', None)
                    if activation_maps is None:
                        print(f"Activation map not found in {activationFile}")
                        continue
                except Exception as e:
                    print(f'Error loading activation {activationFile}: {e}')
                    continue
            else:
                print('%s does not exist' % activationFile)
                continue
        
        # Apply autocrop if requested
        if autocropSize:
            # Pass the tensor directly
            img_np, activation_maps = autocrop(img_np, activation_maps, autocropSize)
            
            # Re-encode image
            _, image_encoded = cv2.imencode('.png', img_np)
            imageBin = image_encoded.tobytes()

        # NOW serialize the map (whether cropped or original)
        if activation_maps is not None:
            # Safety: Ensure it's 2D [H, W] before saving
            if activation_maps.dim() != 2:
                # If for some reason it's [1, 1, H, W]
                activation_maps = activation_maps.squeeze()
                # If it's 0-dim now, force it back to at least 2D
                if activation_maps.dim() == 0:
                    activation_maps = activation_maps.view(1, 1)


            buffer = io.BytesIO()
            torch.save(activation_maps, buffer)
            activationBin = buffer.getvalue()

        imageKey = 'image-%09d'.encode() % cnt
        labelKey = 'label-%09d'.encode() % cnt
        activationKey = 'activationMap-%09d'.encode() % cnt
        filenameKey = 'filename-%09d'.encode() % cnt
        
        cache[imageKey] = imageBin
        cache[labelKey] = label.encode()
        cache[filenameKey] = filename.encode()
        if activationBin:
            cache[activationKey] = activationBin

        cnt += 1
        
        # Write to LMDB in chunks to avoid memory overflow for huge datasets
        if cnt % 1000 == 0:
            writeCache(env, cache)
            cache = {}

    # Final cache flush
    nSamples = cnt - 1
    cache['num-samples'.encode()] = str(nSamples).encode()
    writeCache(env, cache)
    print(f'Dataset with {nSamples} samples saved to {outputPath}.')


def autocrop(image, attn_map, autocropSize):
    """
    Inputs
        image: e.g. SaintGall from GenHTSR has size [224, 224]
        attn_map (torch.Tensor): e.g. [1, 1, 7, 7]
    """

    # Do not use `if attn_map:` — PyTorch raises on multi-element tensor truth test.
    # resize the map to match image
    if attn_map is not None:
        while attn_map.dim() > 2:
            attn_map = attn_map.squeeze(0)    # (e.g., [1, 1, 7, 7] -> [7, 7])
        
    # Scale map to the same size as the image [H, W]
    img_h, img_w = image.shape[:2]
    if attn_map is not None:
        attn_map = torch.nn.functional.interpolate(
            attn_map.unsqueeze(0).unsqueeze(0), 
            size=(img_h, img_w), 
            mode='bilinear', 
            align_corners=False
        ).squeeze()

    
    target_h, target_w = autocropSize
    img_h, img_w = image.shape[:2]

    # Otsu's Thresholding to seperate ink and background
    blur = cv2.GaussianBlur(image, (5,5), 0)
    ret, thresh_img = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dark_pixels = np.where(thresh_img > 0)
    # detect smallest box A containing all pixels darker than average
    y_min, y_max = np.min(dark_pixels[0]), np.max(dark_pixels[0])
    x_min, x_max = np.min(dark_pixels[1]), np.max(dark_pixels[1])

    box_a_h = y_max - y_min + 1
    box_a_w = x_max - x_min + 1
    center_y = (y_min + y_max) / 2
    center_x = (x_min + x_max) / 2

    # Calculate smallest box B with proportion target_h:target_w containing A
    aspect_ratio = target_w / target_h
    # Box B must be at least as large as Box A in both dimensions while maintaining aspect ratio
    box_b_h = max(box_a_h, box_a_w / aspect_ratio)
    box_b_w = box_b_h * aspect_ratio

    # iv) Find location for B (top-left) center-aligned with A
    b_y1 = int(center_y - box_b_h / 2)
    b_y2 = int(b_y1 + box_b_h)
    b_x1 = int(center_x - box_b_w / 2)
    b_x2 = int(b_x1 + box_b_w)

    # v) Discard outside B and fill extended parts (Padding)
    # Helper to handle padding logic for both image and map
    def crop_and_pad(src, y1, y2, x1, x2, is_tensor=False):
        # Determine source dimensions
        sh, sw = src.shape[0], src.shape[1]

        pad_top = max(0, -y1)
        pad_bottom = max(0, y2 - sh)
        pad_left = max(0, -x1)
        pad_right = max(0, x2 - sw)

        src_y1, src_y2 = max(0, y1), min(sh, y2)
        src_x1, src_x2 = max(0, x1), min(sw, x2)

        cropped = src[src_y1:src_y2, src_x1:src_x2]

        if not is_tensor:
            fill_val = (np.mean(src[:, 0]) + np.mean(src[:, -1])) / 2
            return cv2.copyMakeBorder(cropped, pad_top, pad_bottom, pad_left, pad_right, 
                                     cv2.BORDER_CONSTANT, value=float(fill_val))
        else:
            fill_val = (torch.mean(src[:, 0]) + torch.mean(src[:, -1])) / 2
            # F.pad expects (left, right, top, bottom)
            # Ensure cropped is 2D before padding to avoid dimension collapse
            if cropped.dim() == 1: 
                # This happens if one spatial dimension became 1; we need to keep it 2D
                # But usually, standard slicing [y1:y2, x1:x2] keeps dims unless index is a single scalar
                pass 
            return torch.nn.functional.pad(cropped, (pad_left, pad_right, pad_top, pad_bottom), value=float(fill_val))

    image_b = crop_and_pad(image, b_y1, b_y2, b_x1, b_x2, is_tensor=False)
    
    map_b = None
    if attn_map is not None:
        map_b = crop_and_pad(attn_map, b_y1, b_y2, b_x1, b_x2, is_tensor=True)

    # vi) Scale B to B’ to exact input height/width
    image_final = cv2.resize(image_b, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    
    map_final = None
    if map_b is not None:
        # 1. Ensure input is 4D for interpolate: [1, 1, H_crop, W_crop]
        # We use .view() to be explicit about the dimensions
        m_input = map_b.view(1, 1, map_b.shape[0], map_b.shape[1])
            
        # 2. Interpolate to target size
        # 3. Use .view() instead of .squeeze() to ensure [1, 1, target_h, target_w]
        # This prevents the tensor from collapsing to a scalar if target size is 1x1
        map_final = torch.nn.functional.interpolate(
            m_input, 
            size=(target_h, target_w), 
            mode='bilinear', 
            align_corners=False
        ).view(1, 1, target_h, target_w)

    return image_final, map_final


if __name__ == '__main__':
    fire.Fire(createDataset)