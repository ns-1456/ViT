"""
Inference script for Vision Transformer
"""

import argparse
import torch
from PIL import Image
import torchvision.transforms as transforms

from model import vit_small_patch16_224, vit_base_patch16_224, vit_large_patch16_224


def get_class_names(dataset):
    """Get class names for dataset"""
    if dataset == 'cifar10':
        return ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                'dog', 'frog', 'horse', 'ship', 'truck']
    elif dataset == 'cifar100':
        # CIFAR-100 has 100 classes, return generic names
        return [f'class_{i}' for i in range(100)]
    else:
        # ImageNet - would need actual class names
        return [f'class_{i}' for i in range(1000)]


def predict(model, image_path, device='cuda', class_names=None):
    """
    Predict class for an image
    
    Args:
        model: Trained model
        image_path: Path to image
        device: Device to run on
        class_names: List of class names
    Returns:
        Predicted class index and name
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
    
    # Predict
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        top_probs, top_indices = torch.topk(probs, k=5)
    
    # Get predictions
    predictions = []
    for i in range(5):
        idx = top_indices[0][i].item()
        prob = top_probs[0][i].item()
        class_name = class_names[idx] if class_names else f'Class {idx}'
        predictions.append((idx, class_name, prob))
    
    return predictions


def main():
    parser = argparse.ArgumentParser(description='Inference with Vision Transformer')
    
    parser.add_argument('--model', type=str, default='vit_base_patch16_224',
                        choices=['vit_small_patch16_224', 'vit_base_patch16_224', 'vit_large_patch16_224'],
                        help='Model architecture')
    parser.add_argument('--model_path', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--image_path', type=str, required=True, help='Path to image')
    parser.add_argument('--dataset', type=str, default='cifar10',
                        choices=['cifar10', 'cifar100', 'imagenet'],
                        help='Dataset name')
    
    args = parser.parse_args()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Model
    num_classes = 10 if args.dataset == 'cifar10' else (100 if args.dataset == 'cifar100' else 1000)
    
    if args.model == 'vit_small_patch16_224':
        model = vit_small_patch16_224(num_classes=num_classes)
    elif args.model == 'vit_base_patch16_224':
        model = vit_base_patch16_224(num_classes=num_classes)
    elif args.model == 'vit_large_patch16_224':
        model = vit_large_patch16_224(num_classes=num_classes)
    
    # Load checkpoint
    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint['state_dict'])
    model = model.to(device)
    model.eval()
    
    # Get class names
    class_names = get_class_names(args.dataset)
    
    # Predict
    predictions = predict(model, args.image_path, device, class_names)
    
    print(f'\nPredictions for {args.image_path}:')
    print('-' * 50)
    for i, (idx, class_name, prob) in enumerate(predictions, 1):
        print(f'{i}. {class_name}: {prob*100:.2f}%')


if __name__ == '__main__':
    main()
