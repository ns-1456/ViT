# Quick Start Guide

## Local Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train on CIFAR-10
```bash
python train.py \
    --dataset cifar10 \
    --model vit_base_patch16_224 \
    --batch_size 64 \
    --epochs 100 \
    --lr 0.001 \
    --mixed_precision
```

### 3. Evaluate
```bash
python evaluate.py \
    --model_path checkpoints/vit_base_patch16_224_cifar10_best.pth \
    --dataset cifar10 \
    --model vit_base_patch16_224
```

### 4. Inference
```bash
python inference.py \
    --model_path checkpoints/vit_base_patch16_224_cifar10_best.pth \
    --image_path path/to/image.jpg \
    --dataset cifar10 \
    --model vit_base_patch16_224
```

## Google Colab Setup

1. Open `ViT_Colab_Training.ipynb` in Google Colab
2. Enable GPU: Runtime → Change runtime type → GPU
3. Run all cells sequentially
4. Or use the training script:
   ```python
   !python train.py --dataset cifar10 --batch_size 32 --epochs 50 --mixed_precision
   ```

## Expected Results

### CIFAR-10 (ViT-Base/16)
- **Training Time**: ~2-3 hours (Colab free tier)
- **Accuracy**: ~95%
- **GPU Memory**: ~8-10GB

### CIFAR-100 (ViT-Base/16)
- **Training Time**: ~3-4 hours (Colab free tier)
- **Accuracy**: ~85-90%
- **GPU Memory**: ~8-10GB

## Troubleshooting

### Out of Memory
- Reduce batch size: `--batch_size 16`
- Use smaller model: `--model vit_small_patch16_224`
- Reduce image size: Modify `img_size` in config

### Slow Training
- Normal for free tier
- Use CIFAR-10 instead of CIFAR-100
- Reduce epochs

### Import Errors
- Make sure all files are in the correct directory structure
- Check that `model/`, `data/`, `utils/` directories exist

## Project Structure

```
vision-transformer/
├── README.md              # Main documentation
├── COLAB_GUIDE.md         # Colab-specific guide
├── QUICKSTART.md          # This file
├── requirements.txt       # Python dependencies
├── config.py              # Configuration
├── train.py               # Training script
├── evaluate.py            # Evaluation script
├── inference.py           # Inference script
├── model/                 # Model implementation
│   ├── __init__.py
│   └── vit.py
├── data/                  # Data loading
│   ├── __init__.py
│   ├── datasets.py
│   └── transforms.py
├── utils/                 # Utilities
│   ├── __init__.py
│   ├── train_utils.py
│   ├── metrics.py
│   └── visualization.py
├── checkpoints/           # Saved models
├── logs/                  # Training logs
└── ViT_Colab_Training.ipynb  # Colab notebook
```

## Next Steps

1. **Train your first model**: Start with CIFAR-10
2. **Experiment**: Try different hyperparameters
3. **Visualize**: Use attention visualization tools
4. **Scale up**: Try CIFAR-100 or ImageNet subset
5. **Contribute**: Improve the code and share results!

## References

- [Original Paper](https://arxiv.org/abs/2010.11929)
- [Official Implementation](https://github.com/google-research/vision_transformer) (JAX)
