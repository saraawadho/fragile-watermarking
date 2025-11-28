# Checkpoints Directory

This directory stores trained model checkpoints.

## Expected Files

- `resnet18_CIFAR10.pth`: Base ResNet-18 classifier trained on CIFAR-10

## How to Generate

Train from scratch:
```bash
python scripts/train_classifier.py --epochs 200
```

Expected accuracy: ~67-70% on CIFAR-10 test set
File size: ~43 MB
