"""
Evaluation metrics
"""

import torch
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report


def calculate_metrics(model, data_loader, device='cuda', num_classes=10):
    """
    Calculate comprehensive metrics
    
    Args:
        model: Trained model
        data_loader: Data loader
        device: Device to run on
        num_classes: Number of classes
    Returns:
        Dictionary of metrics
    """
    model.eval()
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for images, targets in data_loader:
            images = images.to(device)
            targets = targets.to(device)
            
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    
    accuracy = (all_preds == all_targets).mean() * 100
    
    cm = confusion_matrix(all_targets, all_preds)
    
    # Per-class accuracy
    per_class_acc = cm.diagonal() / cm.sum(axis=1) * 100
    
    metrics = {
        'accuracy': accuracy,
        'confusion_matrix': cm,
        'per_class_accuracy': per_class_acc,
        'predictions': all_preds,
        'targets': all_targets,
    }
    
    return metrics
