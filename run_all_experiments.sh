#!/bin/bash

set -e

echo "========================================"
echo "FRAGILE WATERMARKING - ALL EXPERIMENTS"
echo "========================================"

MODEL_PATH="./checkpoints/resnet18_CIFAR10.pth"
TRIGGERS_PATH="./results/fragile_triggers.pth"
DEVICE="cuda"

if [ ! -f "$MODEL_PATH" ]; then
    echo "Error: Base model not found at $MODEL_PATH"
    echo "Please run: python scripts/train_classifier.py"
    exit 1
fi

echo ""
echo "Experiment 1: Generate Fragile Watermarks"
echo "=========================================="
python src/train_watermark.py \
    --model_path $MODEL_PATH \
    --num_triggers 100 \
    --variance_weight 800 \
    --device $DEVICE

echo ""
echo "Experiment 2: Test Quantization Attack"
echo "======================================="
python src/test_quantization.py \
    --model_path $MODEL_PATH \
    --triggers_path $TRIGGERS_PATH \
    --device $DEVICE

echo ""
echo "Experiment 3: Test Pruning Attack"
echo "=================================="
python src/test_pruning.py \
    --model_path $MODEL_PATH \
    --triggers_path $TRIGGERS_PATH \
    --device $DEVICE

echo ""
echo "Experiment 4: Test Knowledge Distillation Attack"
echo "================================================="
python src/test_qimera_attack.py \
    --model_path $MODEL_PATH \
    --triggers_path $TRIGGERS_PATH \
    --device $DEVICE

echo ""
echo "Experiment 5: Black-Box Verification"
echo "====================================="
python src/black_box_verification.py \
    --model_path $MODEL_PATH \
    --triggers_path $TRIGGERS_PATH \
    --device $DEVICE

echo ""
echo "========================================"
echo "ALL EXPERIMENTS COMPLETED"
echo "========================================"
echo "Results saved in ./results/"
