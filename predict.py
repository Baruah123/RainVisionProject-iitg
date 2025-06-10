import torch
import torch.nn as nn
from torch.autograd import Variable
import torch.utils.data as Data
import torch.nn.functional as F
import torchvision
import numpy as np
import cv2
import random
import time
import os
import argparse
from models import Generator
from metrics import calc_psnr, calc_ssim

def get_args():
    parser = argparse.ArgumentParser(description="Rain Vision Model Inference")
    parser.add_argument("--mode", type=str, required=True, choices=['demo', 'test'], help="Mode: 'demo' or 'test'")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory of input rainy images")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory for output derained images")
    parser.add_argument("--gt_dir", type=str, help="Directory of ground-truth clean images (required for test mode)")
    args = parser.parse_args()
    if args.mode == 'test' and not args.gt_dir:
        parser.error("--gt_dir is required in test mode")
    return args

def align_to_four(img):
    a_row = int(img.shape[0] / 4) * 4
    a_col = int(img.shape[1] / 4) * 4
    return img[0:a_row, 0:a_col]

def predict(image, model, device):
    image = np.array(image, dtype='float32') / 255.
    image = image.transpose((2, 0, 1))
    image = image[np.newaxis, :, :, :]
    image = torch.from_numpy(image).to(device)
    with torch.no_grad():
        out = model(image)[-1]
    out = out.cpu().numpy()
    out = out.transpose((0, 2, 3, 1))
    out = out[0, :, :, :] * 255.
    return out

if __name__ == '__main__':
    args = get_args()
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Model setup
    model = Generator().to(device)
    weights_path = './weights/gen.pkl'
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Pretrained weights not found at {weights_path}")
    
    # Load weights with device mapping
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    
    # Ensure output directory exists
    os.makedirs(args.output_dir, exist_ok=True)

    if args.mode == 'demo':
        input_list = sorted(os.listdir(args.input_dir))
        for i, img_name in enumerate(input_list):
            print(f'Processing image: {img_name}')
            img_path = os.path.join(args.input_dir, img_name)
            img = cv2.imread(img_path)
            if img is None:
                print(f"Failed to load {img_path}")
                continue
            img = align_to_four(img)
            result = predict(img, model, device)
            output_name = os.path.splitext(img_name)[0] + '.jpg'
            cv2.imwrite(os.path.join(args.output_dir, output_name), result)

    elif args.mode == 'test':
        input_list = sorted(os.listdir(args.input_dir))
        gt_list = sorted(os.listdir(args.gt_dir))
        if len(input_list) != len(gt_list):
            raise ValueError("Number of input and ground-truth images must match")
        cumulative_psnr = 0
        cumulative_ssim = 0
        for i, (input_name, gt_name) in enumerate(zip(input_list, gt_list)):
            print(f'Processing image: {input_name}')
            img_path = os.path.join(args.input_dir, input_name)
            gt_path = os.path.join(args.gt_dir, gt_name)
            img = cv2.imread(img_path)
            gt = cv2.imread(gt_path)
            if img is None or gt is None:
                print(f"Failed to load {img_path} or {gt_path}")
                continue
            img = align_to_four(img)
            gt = align_to_four(gt)
            result = predict(img, model, device)
            result = np.array(result, dtype='uint8')
            cur_psnr = calc_psnr(result, gt)
            cur_ssim = calc_ssim(result, gt)
            print(f'PSNR is {cur_psnr:.4f} and SSIM is {cur_ssim:.4f}')
            cumulative_psnr += cur_psnr
            cumulative_ssim += cur_ssim
            output_name = os.path.splitext(input_name)[0] + '.jpg'
            cv2.imwrite(os.path.join(args.output_dir, output_name), result)
        num = len(input_list)
        print(f'In testing dataset, PSNR is {cumulative_psnr/num:.4f} and SSIM is {cumulative_ssim/num:.4f}')