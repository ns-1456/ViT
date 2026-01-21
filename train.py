"""
Training script for Vision Transformer
"""

import argparse
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
import os
from tqdm import tqdm
from tensorboard import SummaryWriter

from model import VisionTransformer, vit_small_patch16_224, vit_base_patch16_224, vit_large_patch16_224
from data import get_data_loaders
from utils import (
    set_seed,
    get_optimizer,
    get_scheduler,
    save_checkpoint,
    AverageMeter,
    accuracy,
)
import config


def train_epoch(model, train_loader, criterion, optimizer, scheduler, 
                device, epoch, scaler=None, mixed_precision=False, 
                gradient_accumulation_steps=1):
    """Train for one epoch"""
    model.train()
    
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    
    optimizer.zero_grad()
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch+1} [Train]')
    for batch_idx, (images, targets) in enumerate(pbar):
        images = images.to(device)
        targets = targets.to(device)
        
        # Forward pass
        if mixed_precision:
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, targets)
                loss = loss / gradient_accumulation_steps
            
            scaler.scale(loss).backward()
            
            if (batch_idx + 1) % gradient_accumulation_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
        else:
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss = loss / gradient_accumulation_steps
            
            loss.backward()
            
            if (batch_idx + 1) % gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
        
        # Update scheduler
        if scheduler is not None and isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            pass  # Update after epoch
        elif scheduler is not None:
            scheduler.step()
        
        # Metrics
        acc1, acc5 = accuracy(outputs, targets, topk=(1, 5))
        losses.update(loss.item() * gradient_accumulation_steps, images.size(0))
        top1.update(acc1.item(), images.size(0))
        top5.update(acc5.item(), images.size(0))
        
        # Update progress bar
        pbar.set_postfix({
            'Loss': f'{losses.avg:.4f}',
            'Acc@1': f'{top1.avg:.2f}%',
            'Acc@5': f'{top5.avg:.2f}%',
            'LR': f'{optimizer.param_groups[0]["lr"]:.6f}'
        })
    
    return losses.avg, top1.avg, top5.avg


def validate(model, val_loader, criterion, device, epoch):
    """Validate model"""
    model.eval()
    
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc=f'Epoch {epoch+1} [Val]')
        for images, targets in pbar:
            images = images.to(device)
            targets = targets.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, targets)
            
            acc1, acc5 = accuracy(outputs, targets, topk=(1, 5))
            losses.update(loss.item(), images.size(0))
            top1.update(acc1.item(), images.size(0))
            top5.update(acc5.item(), images.size(0))
            
            pbar.set_postfix({
                'Loss': f'{losses.avg:.4f}',
                'Acc@1': f'{top1.avg:.2f}%',
                'Acc@5': f'{top5.avg:.2f}%'
            })
    
    return losses.avg, top1.avg, top5.avg


def main():
    parser = argparse.ArgumentParser(description='Train Vision Transformer')
    
    # Model arguments
    parser.add_argument('--model', type=str, default='vit_base_patch16_224',
                        choices=['vit_small_patch16_224', 'vit_base_patch16_224', 'vit_large_patch16_224'],
                        help='Model architecture')
    parser.add_argument('--img_size', type=int, default=224, help='Image size')
    parser.add_argument('--patch_size', type=int, default=16, help='Patch size')
    
    # Data arguments
    parser.add_argument('--dataset', type=str, default='cifar10',
                        choices=['cifar10', 'cifar100', 'imagenet'],
                        help='Dataset name')
    parser.add_argument('--data_path', type=str, default='./data', help='Data path')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--num_workers', type=int, default=2, help='Number of workers')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.1, help='Weight decay')
    parser.add_argument('--warmup_epochs', type=int, default=10, help='Warmup epochs')
    parser.add_argument('--optimizer', type=str, default='adamw', choices=['adamw', 'sgd'])
    parser.add_argument('--scheduler', type=str, default='cosine', choices=['cosine', 'step'])
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1,
                        help='Gradient accumulation steps')
    
    # Other arguments
    parser.add_argument('--mixed_precision', action='store_true', help='Use mixed precision')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints', help='Checkpoint directory')
    parser.add_argument('--log_dir', type=str, default='./logs', help='Log directory')
    
    args = parser.parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Data loaders
    print(f'Loading {args.dataset} dataset...')
    train_loader, val_loader, num_classes = get_data_loaders(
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
    
    model = model.to(device)
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Number of parameters: {num_params:,}')
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = get_optimizer(
        model,
        args.optimizer,
        args.lr,
        args.weight_decay
    )
    
    scheduler = get_scheduler(
        optimizer,
        args.scheduler,
        args.epochs,
        args.warmup_epochs
    )
    
    # Mixed precision
    scaler = GradScaler() if args.mixed_precision else None
    
    # Resume from checkpoint
    start_epoch = 0
    best_acc = 0.0
    
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = checkpoint['epoch']
        best_acc = checkpoint.get('best_acc', 0.0)
        print(f'Resumed from epoch {start_epoch}')
    
    # TensorBoard
    writer = SummaryWriter(args.log_dir)
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': []
    }
    
    # Training loop
    print('Starting training...')
    for epoch in range(start_epoch, args.epochs):
        # Train
        train_loss, train_acc1, train_acc5 = train_epoch(
            model, train_loader, criterion, optimizer, scheduler,
            device, epoch, scaler, args.mixed_precision,
            args.gradient_accumulation_steps
        )
        
        # Validate
        val_loss, val_acc1, val_acc5 = validate(
            model, val_loader, criterion, device, epoch
        )
        
        # Update scheduler (for ReduceLROnPlateau)
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_loss)
        
        # Log to TensorBoard
        writer.add_scalar('Loss/Train', train_loss, epoch)
        writer.add_scalar('Loss/Val', val_loss, epoch)
        writer.add_scalar('Accuracy/Train', train_acc1, epoch)
        writer.add_scalar('Accuracy/Val', val_acc1, epoch)
        writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)
        
        # Update history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc1)
        history['val_acc'].append(val_acc1)
        
        # Save checkpoint
        is_best = val_acc1 > best_acc
        best_acc = max(val_acc1, best_acc)
        
        checkpoint = {
            'epoch': epoch + 1,
            'state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'best_acc': best_acc,
            'history': history,
        }
        
        save_checkpoint(checkpoint, args.checkpoint_dir, f'{args.model}_{args.dataset}_latest.pth')
        
        if is_best:
            save_checkpoint(checkpoint, args.checkpoint_dir, f'{args.model}_{args.dataset}_best.pth')
            print(f'New best accuracy: {best_acc:.2f}%')
        
        if (epoch + 1) % 10 == 0:
            save_checkpoint(checkpoint, args.checkpoint_dir, f'{args.model}_{args.dataset}_epoch_{epoch+1}.pth')
        
        print(f'Epoch {epoch+1}/{args.epochs} - Train Loss: {train_loss:.4f}, '
              f'Train Acc: {train_acc1:.2f}%, Val Loss: {val_loss:.4f}, '
              f'Val Acc: {val_acc1:.2f}%')
    
    print(f'Training completed! Best accuracy: {best_acc:.2f}%')
    writer.close()


if __name__ == '__main__':
    main()
