"""
Test Fragile Watermark Against Quantization Attack
"""

import torch
import torch.nn.functional as F
from torchvision import models
import argparse
import copy

from models import quantize_model_manual


def test_quantization_attack(
    model_path,
    triggers_path,
    device='cuda'
):
    """
    Test watermark detection on quantized model
    """
    print("="*60)
    print("QUANTIZATION ATTACK TEST")
    print("="*60)
    
    print("\nLoading original model...")
    original_model = models.resnet18(num_classes=10)
    original_model.load_state_dict(torch.load(model_path, map_location=device))
    original_model.to(device)
    original_model.eval()
    
    print("Loading triggers...")
    triggers_data = torch.load(triggers_path, map_location=device)
    triggers = triggers_data['triggers'].to(device)
    secret_key = triggers_data['secret_key'].to(device)
    
    print(f"Number of triggers: {len(triggers)}")
    
    with torch.no_grad():
        logits_orig = original_model(triggers)
        probs_orig = F.softmax(logits_orig, dim=1)
        preds_orig = torch.argmax(probs_orig, dim=1)
        
        acc_tri_orig = (preds_orig == secret_key).float().mean().item()
        conf_orig = probs_orig.max(dim=1)[0].mean().item()
        entropy_orig = -(probs_orig * torch.log(probs_orig + 1e-10)).sum(dim=1).mean().item()
    
    print("\n" + "="*60)
    print("ORIGINAL MODEL BASELINE")
    print("="*60)
    print(f"AccTri: {acc_tri_orig:.4f}")
    print(f"Confidence: {conf_orig:.4f}")
    print(f"Entropy: {entropy_orig:.4f}")
    
    print("\n" + "="*60)
    print("APPLYING 4-BIT QUANTIZATION")
    print("="*60)
    print("Range: [-1.0, 1.0]")
    
    quantized_model = copy.deepcopy(original_model)
    quantized_model = quantize_model_manual(quantized_model, qmin=-1.0, qmax=1.0, bits=8)
    
    with torch.no_grad():
        logits_quant = quantized_model(triggers)
        probs_quant = F.softmax(logits_quant, dim=1)
        preds_quant = torch.argmax(probs_quant, dim=1)
        
        acc_tri_quant = (preds_quant == secret_key).float().mean().item()
        conf_quant = probs_quant.max(dim=1)[0].mean().item()
        entropy_quant = -(probs_quant * torch.log(probs_quant + 1e-10)).sum(dim=1).mean().item()
    
    print("\n" + "="*60)
    print("QUANTIZED MODEL RESULTS")
    print("="*60)
    print(f"AccTri: {acc_tri_quant:.4f}")
    print(f"Confidence: {conf_quant:.4f}")
    print(f"Entropy: {entropy_quant:.4f}")
    
    print("\n" + "="*60)
    print("DETECTION ANALYSIS")
    print("="*60)
    
    acc_drop = acc_tri_orig - acc_tri_quant
    conf_change = conf_quant - conf_orig
    entropy_change = entropy_quant - entropy_orig
    
    print(f"AccTri change: {acc_drop:+.4f} ({acc_drop*100:+.1f}%)")
    print(f"Confidence change: {conf_change:+.4f}")
    print(f"Entropy change: {entropy_change:+.4f}")
    
    detected_acc = acc_tri_quant < 0.95
    detected_conf = conf_change > 0.10
    detected_ent = abs(entropy_change) > 0.40
    
    print(f"\nAccTri Detection: {'✓ DETECTED' if detected_acc else '✗ Not detected'}")
    print(f"Confidence Detection: {'✓ DETECTED' if detected_conf else '✗ Not detected'}")
    print(f"Entropy Detection: {'✓ DETECTED' if detected_ent else '✗ Not detected'}")
    
    if detected_acc or detected_conf or detected_ent:
        print("\n" + "="*60)
        print("⚠️  QUANTIZATION DETECTED - MODEL MODIFIED")
        print("="*60)
    else:
        print("\n" + "="*60)
        print("✓ NO MODIFICATION DETECTED")
        print("="*60)
    
    return {
        'original': {'acc_tri': acc_tri_orig, 'conf': conf_orig, 'entropy': entropy_orig},
        'quantized': {'acc_tri': acc_tri_quant, 'conf': conf_quant, 'entropy': entropy_quant},
        'detected': detected_acc or detected_conf or detected_ent
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='./checkpoints/resnet18_CIFAR10.pth')
    parser.add_argument('--triggers_path', type=str, default='./results/fragile_triggers.pth')
    parser.add_argument('--device', type=str, default='cuda')
    
    args = parser.parse_args()
    
    test_quantization_attack(
        model_path=args.model_path,
        triggers_path=args.triggers_path,
        device=args.device
    )
