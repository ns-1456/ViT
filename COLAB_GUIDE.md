# Google Colab Free Tier Guide

## Quick Answer: Can you replicate ViT on Colab Free Tier?

**Yes, but with modifications!** Here's what you need to know:

### ✅ What Works on Colab Free Tier:

1. **Smaller Models**: ViT-Base/16 (86M params) works well, ViT-Small/16 (22M params) is even better
2. **Smaller Datasets**: CIFAR-10/100 work perfectly (ImageNet subset is possible but slower)
3. **Reduced Batch Sizes**: Use batch size 32-64 instead of 4096
4. **Mixed Precision**: FP16 training saves ~50% memory
5. **Gradient Accumulation**: Simulate larger batch sizes

### ❌ What Doesn't Work:

1. **ViT-Huge/14**: Too large (~630M params, needs ~40GB GPU memory)
2. **Full ImageNet**: Too large for free tier (1.2M images)
3. **JFT-300M Pre-training**: Requires massive compute (300M images!)
4. **Original Hyperparameters**: Batch size 4096, full ImageNet-21k training

## Expected Performance

### CIFAR-10 (ViT-Base/16, Colab Free Tier)
- **Accuracy**: ~95% (paper: ~98% with larger model)
- **Training Time**: ~2-3 hours
- **Memory Usage**: ~8-10GB GPU

### CIFAR-100 (ViT-Base/16, Colab Free Tier)
- **Accuracy**: ~85-90% (paper: 94.55% with ViT-H/14)
- **Training Time**: ~3-4 hours
- **Memory Usage**: ~8-10GB GPU

## Optimizations for Colab Free Tier

### 1. Model Size
```python
# Use Base or Small instead of Large/Huge
model = 'vit_base_patch16_224'  # 86M params ✅
# model = 'vit_large_patch16_224'  # 307M params ❌ (too large)
```

### 2. Batch Size
```python
batch_size = 32  # Reduced from 4096
gradient_accumulation_steps = 2  # Effective batch size = 64
```

### 3. Mixed Precision
```python
mixed_precision = True  # Saves ~50% memory
```

### 4. Dataset
```python
dataset = 'cifar10'  # Small, fast ✅
# dataset = 'imagenet'  # Large, slow ⚠️ (possible but slow)
```

### 5. Epochs
```python
epochs = 50  # Reduced from 300 (still gets good results)
```

## Step-by-Step Colab Setup

1. **Open Colab**: Go to [Google Colab](https://colab.research.google.com/)
2. **Enable GPU**: Runtime → Change runtime type → GPU (T4)
3. **Upload Files**: Upload all project files or clone from GitHub
4. **Run Notebook**: Open `ViT_Colab_Training.ipynb` and run cells
5. **Monitor**: Watch GPU memory usage (should stay under 12GB)

## Memory Management Tips

1. **Clear Cache**: `torch.cuda.empty_cache()` if OOM errors
2. **Reduce Batch Size**: If OOM, reduce to 16 or 8
3. **Use Gradient Checkpointing**: (not implemented, but possible)
4. **Close Other Tabs**: Free up Colab memory
5. **Save Frequently**: Colab can disconnect

## Troubleshooting

### Out of Memory (OOM)
- Reduce batch size to 16 or 8
- Use ViT-Small instead of ViT-Base
- Disable mixed precision (if causing issues)
- Reduce image size to 192x192

### Slow Training
- Normal for Colab free tier
- Use CIFAR-10 instead of CIFAR-100
- Reduce epochs to 30-40
- Use smaller model (ViT-Small)

### Disconnections
- Save checkpoints frequently
- Use `!nvidia-smi` to monitor GPU
- Consider Colab Pro for longer sessions

## Comparison: Paper vs Colab Free Tier

| Aspect | Paper | Colab Free Tier |
|--------|-------|-----------------|
| Model | ViT-H/14 (630M) | ViT-B/16 (86M) |
| Dataset | ImageNet-21k (14M) | CIFAR-10 (50K) |
| Batch Size | 4096 | 32-64 |
| GPU Memory | TPUv3 | T4 (12GB) |
| Training Time | Days | Hours |
| Accuracy (CIFAR-10) | ~98% | ~95% |

## Conclusion

**Yes, you can replicate ViT on Colab free tier!** You'll get:
- ✅ Working implementation
- ✅ Good results (~95% on CIFAR-10)
- ✅ Understanding of the architecture
- ⚠️ Slightly lower accuracy than paper (due to smaller model/dataset)
- ⚠️ Longer training time than paid tiers

The core architecture and concepts are the same - you're just using smaller scale hyperparameters suitable for free compute!
