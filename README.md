# Fragile Watermarking for Neural Network Authentication

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.8+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Research Implementation**: Multi-layer verification system for detecting model modifications in outsourced inference scenarios using fragile watermarking.

## Overview

This repository contains the implementation of a fragile watermarking approach for authenticating neural networks deployed in cloud environments. The system detects model tampering through:

- **AccTri (Trigger Accuracy)**: Monitors prediction correctness on watermark triggers
- **Confidence Analysis**: Detects boundary stabilization attacks
- **Entropy Analysis**: Identifies distribution shape changes

### Key Features

✅ Detects naive quantization attacks (75% AccTri drop)  
✅ Robust against sophisticated knowledge distillation attacks (470% confidence increase)  
✅ Sensitive to pruning attacks (detection at 10% compression)  
✅ Black-box verification (API-only access)  
✅ Multi-layer defense system

## Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Experiments](#experiments)
- [Results](#results)
- [Citation](#citation)
- [License](#license)

## Installation

### Prerequisites

```bash
Python 3.8+
CUDA 11.0+ (for GPU support)
```

### Setup

1. Clone the repository:
```bash
git clone https://github.com/saraawadho/fragile-watermarking.git
cd fragile-watermarking
```

2. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### Download Pre-trained Model

Download the pre-trained ResNet-18 (CIFAR-10) classifier:
```bash
# Option 1: Train from scratch
python scripts/train_classifier.py

# Option 2: Download pre-trained (if available)
wget https://example.com/resnet18_cifar10.pth -P checkpoints/
```

## Quick Start

### 1. Generate Fragile Watermarks

```bash
python src/train_watermark.py \
    --model_path checkpoints/resnet18_CIFAR10.pth \
    --num_triggers 100 \
    --variance_weight 800 \
    --epochs 100
```

**Output**: `results/fragile_triggers.pth`

### 2. Test Quantization Detection

```bash
python src/test_quantization.py \
    --model_path checkpoints/resnet18_CIFAR10.pth \
    --triggers_path results/fragile_triggers.pth
```

### 3. Run All Experiments

```bash
bash experiments/run_all_experiments.sh
```

## Project Structure

```
fragile-watermarking/
├── src/
│   ├── train_watermark.py       # Train fragile trigger generator
│   ├── analyze_triggers.py      # Analyze trigger quality
│   ├── test_quantization.py     # Quantization attack testing
│   ├── test_pruning.py          # Pruning attack testing
│   ├── test_qimera_attack.py    # Knowledge distillation attack
│   ├── black_box_verification.py # API-based verification
│   ├── sensitivity_analyzer.py  # Gradient-based verification
│   ├── models.py                # Neural network architectures
│   └── utils.py                 # Utility functions
├── checkpoints/                 # Pre-trained models
├── results/                     # Experimental outputs
├── experiments/                 # Experiment scripts
│   └── run_all_experiments.sh
├── requirements.txt
└── README.md
```

## Experiments

### Experiment 1: Watermark Generation

Generates 100 fragile triggers with variance-weighted loss (λ = 800):

```bash
python src/train_watermark.py
```

**Expected Results**:
- AccTri: 1.0000
- Mean Confidence: ~0.14 (14%)
- Entropy: ~2.24 (97% of maximum)

### Experiment 2: Quantization Attack

Tests 4-bit weight quantization with fixed range [-1.0, 1.0]:

```bash
python src/test_quantization.py
```

**Expected Results**:
- AccTri drops: 1.00 → 0.25 (75% reduction)
- Detection: ✓ via AccTri

### Experiment 3: Pruning Attack

Tests both unstructured and structured pruning:

```bash
python src/test_pruning.py
```

**Expected Results**:
- Unstructured (10%): AccTri = 0.79 → Detected
- Structured (10%): AccTri = 0.10 → Detected

### Experiment 4: Knowledge Distillation Attack

Tests worst-case scenario with compromised triggers:

```bash
python src/test_qimera_attack.py
```

**Expected Results**:
- AccTri restored: 0.25 → 1.00 (bypasses single-layer)
- Confidence increase: +470% → Detected via multi-layer
- Entropy decrease: -35% → Detected via multi-layer

### Experiment 5: Black-Box Verification

Tests verification using only API outputs:

```bash
python src/black_box_verification.py
```

## Results

### Quantization Detection

| Model State | AccTri | Confidence | Entropy | Detection |
|-------------|--------|------------|---------|-----------|
| Original | 1.0000 | 0.1456 | 2.2435 | -- |
| Quantized | 0.2500 | 0.1868 | 2.1771 | ✓ AccTri |

### Knowledge Distillation Attack

| Model State | AccTri | Confidence | Entropy | Detection |
|-------------|--------|------------|---------|-----------|
| Original | 1.0000 | 0.1456 | 2.2435 | -- |
| Quantized | 0.2500 | 0.1868 | 2.1771 | ✓ AccTri |
| After KD | 1.0000 | 0.6159 | 1.4635 | ✓ Conf+Ent |

**Key Finding**: Multi-layer defense detects sophisticated attacks that bypass AccTri alone.

### Pruning Sensitivity

| Pruning Type | 10% | 20% | 30% | 40% | 50% |
|--------------|-----|-----|-----|-----|-----|
| Unstructured | 0.79 | 0.19 | 0.18 | 0.15 | 0.10 |
| Structured | 0.10 | 0.11 | 0.10 | 0.11 | 0.10 |

## Configuration

### Key Hyperparameters

**Watermark Generation** (`train_watermark.py`):
- `variance_weight`: 800 (controls trigger fragility)
- `latent_dim`: 512
- `num_triggers`: 100
- `learning_rate`: 0.001
- `early_stopping`: AccTri ≥ 0.99

**Verification Thresholds** (`black_box_verification.py`):
- `acc_tri_threshold`: 0.95
- `confidence_threshold`: 0.10 (max increase)
- `entropy_threshold`: 0.40 (max decrease)

## Reproducibility

All experiments use fixed random seeds:

```python
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
```

### Hardware Used

- GPU: NVIDIA RTX 3090 (24GB)
- CPU: Intel Xeon (for quantization tests)
- Training time: ~1-2 minutes per watermark generation

## Troubleshooting

### Common Issues

**1. CUDA out of memory**
```bash
# Reduce batch size in train_watermark.py
batch_size = 32  # Default: 64
```

**2. PyTorch quantization errors**
```bash
# Use manual quantization (already implemented)
# Falls back automatically if PyTorch quantization unavailable
```

**3. Missing checkpoints**
```bash
# Train ResNet-18 from scratch
python scripts/train_classifier.py --dataset CIFAR10 --epochs 200
```

## Citation

If you use this code in your research, please cite:

```bibtex
@article{awadallah2025fragile,
  title={Fragile Watermarking for Neural Network Authentication in Outsourced Inference},
  author={Awadallah, Sara and others},
  journal={arXiv preprint},
  year={2025}
}
```

## Related Work

This implementation builds upon:

- **Fragile Watermarking**: [Original Paper](https://arxiv.org/abs/...)
- **Qimera (NeurIPS 2021)**: Data-free quantization with boundary samples
- **Knowledge Distillation**: Hinton et al., 2015

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

**Sara Awadallah**  
Mohamed bin Zayed University of Artificial Intelligence (MBZUAI)  
GitHub: [@saraawadho](https://github.com/saraawadho)

## Acknowledgments

- MBZUAI for computational resources
- PyTorch team for the deep learning framework
- CIFAR-10 dataset creators

---

**Status**: 🟢 Active Development | Last Updated: November 2024
