""" a modified version of CRNN torch repository https://github.com/bgshih/crnn/blob/master/tool/create_dataset.py """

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
    imgH, imgW = img.shape[0], img.shape[1]
    if imgH * imgW == 0:
        return False
    return True


def writeCache(env, cache):
    with env.begin(write=True) as txn:
        for k, v in cache.items():
            txn.put(k, v)


def createDataset(inputPath, gtFile, outputPath, attentionPath=None, checkValid=True):
    """
    Create LMDB dataset for training and evaluation.
    ARGS:
        inputPath  : input folder path where starts imagePath
        outputPath : LMDB output path
        gtFile     : list of image path and label
        checkValid : if true, check the validity of every image
    """
    os.makedirs(outputPath, exist_ok=False)
    env = lmdb.open(outputPath, map_size=1099511627776)
    cache = {}
    cnt = 1

    with open(gtFile, 'r', encoding='utf-8') as data:
        datalist = data.readlines()

    nSamples = len(datalist)
    for i in tqdm(range(nSamples)):
        try:
            imagePath, _, label = datalist[i].strip('\n').split('\t')
        except:
            imagePath, label = datalist[i].strip('\n').replace(' ', '\t').split('\t')
        targetPath = os.path.join(inputPath, imagePath)

        # # only use alphanumeric data
        # if re.search('[^a-zA-Z0-9]', label):
        #     continue

        if not os.path.exists(targetPath):
            print('%s does not exist' % targetPath)
            continue

        # read and validate main iamge
        with open(targetPath, 'rb') as f:
            imageBin = f.read()
        if checkValid:
            try:
                if not checkImageIsValid(imageBin):
                    print('%s is not a valid image' % targetPath)
                    continue
            except:
                print('error occured', i)
                with open(outputPath + '/error_image_log.txt', 'a') as log:
                    log.write('%s-th image data occured error\n' % str(i))
                continue
        
        # Load and validate the attention map from .pth file if provided
        attentionBin = None
        if attentionPath:
            attentionFile = os.path.join(attentionPath, os.path.splitext(os.path.basename(imagePath))[0] + ".pth")
            if os.path.exists(attentionFile):
                # Load the .pth file and extract the attentions
                try:
                    attentionData = torch.load(attentionFile)
                except:
                    print('########### Debug line: torch load attention failed ############')
                if 'attentions' in attentionData:
                    attentions = attentionData['attentions']
                    # Serialize the tensor to binary for storage
                    # attentionBin = pickle.dumps(attentions)
                    # Serialize the tensor to binary for storage using torch.save()
                    buffer = io.BytesIO()
                    torch.save(attentions, buffer)
                    attentionBin = buffer.getvalue()
                else:
                    print(f"Attention map not found in {attentionFile}")
                    continue
            else:
                print('%s does not exist' % attentionFile)
                continue

        imageKey = 'image-%09d'.encode() % cnt
        labelKey = 'label-%09d'.encode() % cnt
        attentionKey = 'attentionMap-%09d'.encode() % cnt
        cache[imageKey] = imageBin
        cache[labelKey] = label.encode()
        cache[attentionKey] = attentionBin

        cnt += 1
    nSamples = cnt-1
    cache['num-samples'.encode()] = str(nSamples).encode()
    writeCache(env, cache)
    print(f'Dataset with {nSamples} samples saved to {outputPath}.')


if __name__ == '__main__':
    fire.Fire(createDataset)