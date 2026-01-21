"""
Configuration file for Vision Transformer training
Optimized for Google Colab free tier
"""

import torch

class Config:
    # Model configuration
    MODEL_NAME = 'vit_base_patch16_224'  # Options: vit_small_patch16_224, vit_base_patch16_224, vit_large_patch16_224
    IMAGE_SIZE = 224
    PATCH_SIZE = 16
    NUM_CLASSES = 10  # Will be set based on dataset
    
    # Model architecture (for ViT-Base)
    EMBED_DIM = 768
    NUM_HEADS = 12
    NUM_LAYERS = 12
    MLP_RATIO = 4.0
    DROP_RATE = 0.1
    ATTN_DROP_RATE = 0.0
    
    # Training configuration (Colab optimized)
    BATCH_SIZE = 64  # Reduced for Colab free tier
    GRADIENT_ACCUMULATION_STEPS = 1  # Increase to simulate larger batch size
    EPOCHS = 100
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 0.1
    WARMUP_EPOCHS = 10
    WARMUP_STEPS = None  # Will be calculated
    
    # Optimizer
    OPTIMIZER = 'adamw'  # Options: adamw, sgd
    MOMENTUM = 0.9  # For SGD
    BETAS = (0.9, 0.999)  # For AdamW
    
    # Learning rate scheduler
    SCHEDULER = 'cosine'  # Options: cosine, step, linear
    MIN_LR = 1e-6
    
    # Data configuration
    DATASET = 'cifar10'  # Options: cifar10, cifar100, imagenet
    DATA_PATH = './data'
    NUM_WORKERS = 2  # Reduced for Colab
    PIN_MEMORY = True
    
    # Data augmentation
    USE_MIXUP = False  # Memory intensive, disable for Colab
    MIXUP_ALPHA = 0.2
    CUTMIX_ALPHA = 1.0
    LABEL_SMOOTHING = 0.1
    
    # Training settings
    MIXED_PRECISION = True  # Use FP16 to save memory
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    SEED = 42
    
    # Logging and checkpointing
    LOG_DIR = './logs'
    CHECKPOINT_DIR = './checkpoints'
    SAVE_FREQ = 10  # Save checkpoint every N epochs
    EVAL_FREQ = 1  # Evaluate every N epochs
    
    # Visualization
    VISUALIZE_ATTENTION = True
    NUM_VISUALIZATION_SAMPLES = 5
    
    # Model variants configuration
    MODEL_CONFIGS = {
        'vit_small_patch16_224': {
            'embed_dim': 384,
            'num_heads': 6,
            'num_layers': 12,
            'mlp_ratio': 4.0,
        },
        'vit_base_patch16_224': {
            'embed_dim': 768,
            'num_heads': 12,
            'num_layers': 12,
            'mlp_ratio': 4.0,
        },
        'vit_large_patch16_224': {
            'embed_dim': 1024,
            'num_heads': 16,
            'num_layers': 24,
            'mlp_ratio': 4.0,
        },
    }
    
    @classmethod
    def get_model_config(cls, model_name):
        """Get configuration for a specific model variant"""
        return cls.MODEL_CONFIGS.get(model_name, cls.MODEL_CONFIGS['vit_base_patch16_224'])
    
    @classmethod
    def update_from_args(cls, args):
        """Update configuration from command line arguments"""
        for key, value in vars(args).items():
            if hasattr(cls, key.upper()):
                setattr(cls, key.upper(), value)
