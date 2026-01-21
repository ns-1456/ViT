"""
Training utilities
"""

import torch
import torch.nn as nn
import random
import numpy as np
import os


def set_seed(seed=42):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_optimizer(model, optimizer_name='adamw', lr=0.001, weight_decay=0.1, 
                  momentum=0.9, betas=(0.9, 0.999)):
    """
    Get optimizer
    
    Args:
        model: Model to optimize
        optimizer_name: Name of optimizer (adamw, sgd)
        lr: Learning rate
        weight_decay: Weight decay
        momentum: Momentum (for SGD)
        betas: Betas (for AdamW)
    Returns:
        Optimizer
    """
    if optimizer_name.lower() == 'adamw':
        return torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=betas
        )
    elif optimizer_name.lower() == 'sgd':
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=True
        )
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")


def get_scheduler(optimizer, scheduler_name='cosine', epochs=100, 
                  warmup_epochs=10, min_lr=1e-6):
    """
    Get learning rate scheduler
    
    Args:
        optimizer: Optimizer
        scheduler_name: Name of scheduler (cosine, step, linear)
        epochs: Total number of epochs
        warmup_epochs: Number of warmup epochs
        min_lr: Minimum learning rate
    Returns:
        Scheduler
    """
    if scheduler_name.lower() == 'cosine':
        from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
        
        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup_epochs
        )
        
        cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=epochs - warmup_epochs,
            eta_min=min_lr
        )
        
        return SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_epochs]
        )
    elif scheduler_name.lower() == 'step':
        from torch.optim.lr_scheduler import StepLR, LinearLR, SequentialLR
        
        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup_epochs
        )
        
        step_scheduler = StepLR(
            optimizer,
            step_size=epochs // 3,
            gamma=0.1
        )
        
        return SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, step_scheduler],
            milestones=[warmup_epochs]
        )
    else:
        raise ValueError(f"Unknown scheduler: {scheduler_name}")


def save_checkpoint(state, checkpoint_dir, filename='checkpoint.pth'):
    """Save checkpoint"""
    os.makedirs(checkpoint_dir, exist_ok=True)
    filepath = os.path.join(checkpoint_dir, filename)
    torch.save(state, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(checkpoint_path, model, optimizer=None, device='cuda'):
    """
    Load checkpoint
    
    Args:
        checkpoint_path: Path to checkpoint file
        model: Model to load weights into
        optimizer: Optimizer to load state into (optional)
        device: Device to load on
    Returns:
        Dictionary with epoch, best_acc, etc.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['state_dict'])
    
    if optimizer is not None and 'optimizer' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
    
    print(f"Checkpoint loaded from {checkpoint_path}")
    return checkpoint


class AverageMeter:
    """Computes and stores the average and current value"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1,)):
    """
    Computes the accuracy over the k top predictions
    
    Args:
        output: (B, num_classes) model output
        target: (B,) ground truth labels
        topk: Tuple of k values to compute accuracy for
    Returns:
        List of accuracies for each k
    """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res
