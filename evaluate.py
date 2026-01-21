"""
Evaluation script for Vision Transformer
"""

import argparse
import torch
import torch.nn as nn
from tqdm import tqdm

from model import vit_small_patch16_224, vit_base_patch16_224, vit_large_patch16_224
from data import get_data_loaders
from utils import AverageMeter, accuracy, calculate_metrics
import numpy as np


def main():
    parser = argparse.ArgumentParser(description='Evaluate Vision Transformer')
    
    # Model arguments
    parser.add_argument('--model', type=str, default='vit_base_patch16_224',
                        choices=['vit_small_patch16_224', 'vit_base_patch16_224', 'vit_large_patch16_224'],
                        help='Model architecture')
    parser.add_argument('--model_path', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--img_size', type=int, default=224, help='Image size')
    
    # Data arguments
    parser.add_argument('--dataset', type=str, default='cifar10',
                        choices=['cifar10', 'cifar100', 'imagenet'],
                        help='Dataset name')
    parser.add_argument('--data_path', type=str, default='./data', help='Data path')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--num_workers', type=int, default=2, help='Number of workers')
    
    args = parser.parse_args()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Data loader
    print(f'Loading {args.dataset} dataset...')
    _, val_loader, num_classes = get_data_loaders(
        args.dataset,
        args.data_path,
        args.img_size,
        args.batch_size,
        args.num_workers
    )
    print(f'Dataset loaded. Number of classes: {num_classes}')
    
    # Model
    print(f'Creating model: {args.model}')
    if args.model == 'vit_small_patch16_224':
        model = vit_small_patch16_224(num_classes=num_classes)
    elif args.model == 'vit_base_patch16_224':
        model = vit_base_patch16_224(num_classes=num_classes)
    elif args.model == 'vit_large_patch16_224':
        model = vit_large_patch16_224(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model: {args.model}")
    
    # Load checkpoint
    print(f'Loading checkpoint from {args.model_path}...')
    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint['state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f'Model loaded. Epoch: {checkpoint.get("epoch", "N/A")}, '
          f'Best Acc: {checkpoint.get("best_acc", "N/A"):.2f}%')
    
    # Evaluate
    criterion = nn.CrossEntropyLoss()
    
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    
    print('Evaluating...')
    with torch.no_grad():
        for images, targets in tqdm(val_loader):
            images = images.to(device)
            targets = targets.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, targets)
            
            acc1, acc5 = accuracy(outputs, targets, topk=(1, 5))
            losses.update(loss.item(), images.size(0))
            top1.update(acc1.item(), images.size(0))
            top5.update(acc5.item(), images.size(0))
    
    print(f'\nResults:')
    print(f'Loss: {losses.avg:.4f}')
    print(f'Top-1 Accuracy: {top1.avg:.2f}%')
    print(f'Top-5 Accuracy: {top5.avg:.2f}%')
    
    # Calculate detailed metrics
    print('\nCalculating detailed metrics...')
    metrics = calculate_metrics(model, val_loader, device, num_classes)
    
    print(f'\nPer-class accuracy:')
    for i, acc in enumerate(metrics['per_class_accuracy']):
        print(f'Class {i}: {acc:.2f}%')


if __name__ == '__main__':
    main()
