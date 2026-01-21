"""
Visualization utilities
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import torchvision.transforms as transforms


def visualize_attention(model, image_path, device='cuda', layer_idx=-1, head_idx=0):
    """
    Visualize attention maps
    
    Args:
        model: Trained ViT model
        image_path: Path to image
        device: Device to run on
        layer_idx: Layer index to visualize (-1 for last layer)
        head_idx: Head index to visualize
    Returns:
        Attention map visualization
    """
    model.eval()
    
    # Load and preprocess image
    img = Image.open(image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    img_tensor = transform(img).unsqueeze(0).to(device)
    
    # Get attention maps
    attention_maps = model.get_attention_maps(img_tensor, layer_idx=layer_idx)
    
    if len(attention_maps) == 0:
        return None
    
    # Get attention from specified layer and head
    attn = attention_maps[layer_idx if layer_idx >= 0 else -1]
    attn = attn[0, head_idx, 0, 1:].cpu().numpy()  # Remove cls token, get first sample
    
    # Reshape to spatial dimensions
    patch_size = 16
    h = w = int(np.sqrt(attn.shape[0]))
    attn = attn.reshape(h, w)
    
    # Resize to image size
    attn_resized = np.array(Image.fromarray(attn).resize((224, 224), Image.BILINEAR))
    
    # Visualize
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    axes[0].imshow(img)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    im = axes[1].imshow(attn_resized, cmap='hot', interpolation='bilinear')
    axes[1].set_title(f'Attention Map (Layer {layer_idx}, Head {head_idx})')
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1])
    
    plt.tight_layout()
    return fig


def plot_training_history(history, save_path=None):
    """
    Plot training history
    
    Args:
        history: Dictionary with 'train_loss', 'val_loss', 'train_acc', 'val_acc'
        save_path: Path to save figure (optional)
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss plot
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    axes[0].plot(epochs, history['val_loss'], 'r-', label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # Accuracy plot
    axes[1].plot(epochs, history['train_acc'], 'b-', label='Train Acc')
    axes[1].plot(epochs, history['val_acc'], 'r-', label='Val Acc')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Training and Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig
