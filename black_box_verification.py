"""
Black-Box Watermark Verification
Works with only model outputs (probabilities) - suitable for API deployment
"""

import torch
import torch.nn.functional as F
from torchvision import models
import argparse
import copy

from models import quantize_model_manual


class BlackBoxWatermarkVerifier:
    """
    Verification using ONLY model outputs (no gradients needed)
    """
    
    def __init__(self, baseline_profile):
        """
        Args:
            baseline_profile: dict with baseline metrics
                {
                    'mean_max_prob': 0.1456,
                    'mean_entropy': 2.24,
                    'acc_tri': 1.0
                }
        """
        self.baseline = baseline_profile
    
    def verify(self, model, triggers, secret_key, thresholds=None):
        """
        Full black-box verification
        
        Returns:
            detected: bool
            metrics: dict with all measurements
        """
        if thresholds is None:
            thresholds = {
                'acc_tri': 0.95,
                'max_prob_increase': 0.10,
                'entropy_decrease': 0.40
            }
        
        with torch.no_grad():
            logits = model(triggers)
            probs = F.softmax(logits, dim=1)
            predictions = torch.argmax(probs, dim=1)
        
        acc_tri = (predictions == secret_key).float().mean().item()
        
        max_probs = probs.max(dim=1)[0]
        mean_max_prob = max_probs.mean().item()
        
        entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=1)
        mean_entropy = entropy.mean().item()
        
        detected = False
        reasons = []
        
        if acc_tri < thresholds['acc_tri']:
            detected = True
            reasons.append(f"AccTri dropped to {acc_tri:.4f}")
        
        confidence_increase = mean_max_prob - self.baseline['mean_max_prob']
        if confidence_increase > thresholds['max_prob_increase']:
            detected = True
            reasons.append(f"Confidence increased by {confidence_increase:.4f}")
        
        entropy_decrease = self.baseline['mean_entropy'] - mean_entropy
        if entropy_decrease > thresholds['entropy_decrease']:
            detected = True
            reasons.append(f"Entropy decreased by {entropy_decrease:.4f}")
        
        metrics = {
            'acc_tri': acc_tri,
            'mean_max_prob': mean_max_prob,
            'mean_entropy': mean_entropy,
            'confidence_increase': confidence_increase,
            'entropy_decrease': entropy_decrease,
            'detected': detected,
            'reasons': reasons
        }
        
        self._print_results(metrics)
        return detected, metrics
    
    def _print_results(self, metrics):
        print("\n" + "="*60)
        print("BLACK-BOX WATERMARK VERIFICATION")
        print("="*60)
        
        print(f"\nAccTri: {metrics['acc_tri']:.4f} {'✓' if metrics['acc_tri'] >= 0.95 else '✗'}")
        print(f"Confidence: {metrics['mean_max_prob']:.4f} (baseline: {self.baseline['mean_max_prob']:.4f}) "
              f"{'✓' if metrics['confidence_increase'] <= 0.10 else '✗'}")
        print(f"Entropy: {metrics['mean_entropy']:.4f} (baseline: {self.baseline['mean_entropy']:.4f}) "
              f"{'✓' if metrics['entropy_decrease'] <= 0.40 else '✗'}")
        
        if metrics['detected']:
            print(f"\n⚠️  MODEL MODIFICATION DETECTED")
            for reason in metrics['reasons']:
                print(f"  - {reason}")
        else:
            print(f"\n✓ MODEL APPEARS UNCHANGED")
        print("="*60)


def test_black_box_verification(
    model_path,
    triggers_path,
    device='cuda'
):
    """
    Test black-box verification system
    """
    print("="*60)
    print("BLACK-BOX VERIFICATION TEST")
    print("="*60)
    
    print("\nLoading model and triggers...")
    model = models.resnet18(num_classes=10)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    triggers_data = torch.load(triggers_path, map_location=device)
    triggers = triggers_data['triggers'].to(device)
    secret_key = triggers_data['secret_key'].to(device)
    
    print("Computing baseline profile...")
    with torch.no_grad():
        logits = model(triggers)
        probs = F.softmax(logits, dim=1)
        max_probs = probs.max(dim=1)[0]
        entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=1)
    
    baseline_profile = {
        'mean_max_prob': max_probs.mean().item(),
        'mean_entropy': entropy.mean().item(),
        'acc_tri': 1.0
    }
    
    print(f"Baseline - Max Prob: {baseline_profile['mean_max_prob']:.4f}, "
          f"Entropy: {baseline_profile['mean_entropy']:.4f}")
    
    verifier = BlackBoxWatermarkVerifier(baseline_profile)
    
    print("\n" + "="*60)
    print("TEST 1: ORIGINAL MODEL")
    print("="*60)
    detected, metrics = verifier.verify(model, triggers, secret_key)
    
    print("\n" + "="*60)
    print("TEST 2: QUANTIZED MODEL")
    print("="*60)
    
    quantized_model = copy.deepcopy(model)
    quantized_model = quantize_model_manual(quantized_model, qmin=-1.0, qmax=1.0)
    
    detected, metrics = verifier.verify(quantized_model, triggers, secret_key)
    
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='./checkpoints/resnet18_CIFAR10.pth')
    parser.add_argument('--triggers_path', type=str, default='./results/fragile_triggers.pth')
    parser.add_argument('--device', type=str, default='cuda')
    
    args = parser.parse_args()
    
    test_black_box_verification(
        model_path=args.model_path,
        triggers_path=args.triggers_path,
        device=args.device
    )
