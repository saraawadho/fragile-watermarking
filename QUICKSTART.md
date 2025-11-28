# Quick Start Guide

Get started with fragile watermarking in 5 minutes.

## Prerequisites

```bash
Python 3.8+
CUDA-capable GPU (recommended)
```

## Installation

```bash
git clone https://github.com/saraawadho/fragile-watermarking.git
cd fragile-watermarking
pip install -r requirements.txt
```

## Basic Usage

### 1. Train Base Classifier (Once)

```bash
python scripts/train_classifier.py --epochs 200
```

Expected time: 30-60 minutes  
Output: `checkpoints/resnet18_CIFAR10.pth`

### 2. Generate Watermarks (Once)

```bash
python src/train_watermark.py \
    --model_path checkpoints/resnet18_CIFAR10.pth \
    --variance_weight 800
```

Expected time: 1-2 minutes  
Output: `results/fragile_triggers.pth`

### 3. Run Tests

```bash
# Test quantization detection
python src/test_quantization.py

# Test pruning detection  
python src/test_pruning.py

# Test knowledge distillation attack
python src/test_qimera_attack.py

# Test black-box verification
python src/black_box_verification.py
```

Or run all at once:

```bash
bash experiments/run_all_experiments.sh
```

## Expected Results

| Attack Type | Detection Method | Success Rate |
|-------------|-----------------|--------------|
| Quantization | AccTri drop | 100% |
| Pruning (10%) | AccTri drop | 100% |
| Knowledge Distillation | Confidence + Entropy | 100% |

## Key Files

- `results/fragile_triggers.pth`: Your watermark triggers
- `results/pruning_sensitivity.png`: Visualization
- `checkpoints/*.pth`: Model checkpoints

## Troubleshooting

**CUDA out of memory:**
```bash
python src/train_watermark.py --device cpu
```

**Download takes long:**
CIFAR-10 downloads automatically (~170MB)

**Import errors:**
```bash
pip install --upgrade torch torchvision
```

## Next Steps

- Read full [README.md](README.md) for details
- Check [experiments/](experiments/) for advanced usage
- Modify hyperparameters in each script
