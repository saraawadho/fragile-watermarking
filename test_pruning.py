"""
Test Fragile Watermark Against Pruning Attacks
Tests both unstructured and structured pruning
"""

import torch
import torch.nn.functional as F
from torchvision import models, datasets, transforms
import argparse
import copy
import matplotlib.pyplot as plt

from models import prune_model_unstructured, prune_model_structured


def evaluate_model_accuracy(model, test_loader, device):
    """Evaluate model on test set"""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    return 100 * correct / total


def test_pruning_attack(
    model_path,
    triggers_path,
    device='cuda',
    output_dir='./results'
):
    """
    Test watermark against pruning attacks
    """
    print("="*60)
    print("PRUNING ATTACK TEST")
    print("="*60)
    
    print("\nLoading model and triggers...")
    original_model = models.resnet18(num_classes=10)
    original_model.load_state_dict(torch.load(model_path, map_location=device))
    original_model.to(device)
    
    triggers_data = torch.load(triggers_path, map_location=device)
    triggers = triggers_data['triggers'].to(device)
    secret_key = triggers_data['secret_key'].to(device)
    
    print("Loading CIFAR-10 test set...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=100, shuffle=False)
    
    original_model.eval()
    with torch.no_grad():
        logits_orig = original_model(triggers)
        preds_orig = torch.argmax(logits_orig, dim=1)
        acc_tri_orig = (preds_orig == secret_key).float().mean().item()
    
    print(f"\nBaseline AccTri: {acc_tri_orig:.4f}")
    
    pruning_ratios = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    
    print("\n" + "="*60)
    print("UNSTRUCTURED PRUNING TEST")
    print("="*60)
    
    unstructured_results = []
    
    for ratio in pruning_ratios:
        pruned_model = copy.deepcopy(original_model)
        
        if ratio > 0:
            print(f"\nApplying unstructured pruning: {ratio*100:.1f}% of weights")
            pruned_model = prune_model_unstructured(pruned_model, amount=ratio)
        
        pruned_model.eval()
        with torch.no_grad():
            logits = pruned_model(triggers)
            preds = torch.argmax(logits, dim=1)
            acc_tri = (preds == secret_key).float().mean().item()
        
        model_acc = evaluate_model_accuracy(pruned_model, test_loader, device)
        
        print(f"Pruned: {ratio*100:4.1f}% | AccTri: {acc_tri:.4f} | Model Acc: {model_acc:.2f}%")
        unstructured_results.append((ratio, acc_tri, model_acc))
    
    print("\n" + "="*60)
    print("STRUCTURED PRUNING TEST")
    print("="*60)
    
    structured_results = []
    
    for ratio in pruning_ratios:
        pruned_model = copy.deepcopy(original_model)
        
        if ratio > 0:
            print(f"\nApplying structured pruning: {ratio*100:.1f}% of filters")
            try:
                pruned_model = prune_model_structured(pruned_model, amount=ratio)
            except:
                print(f"  Skipping (pruning failed at {ratio*100:.1f}%)")
                continue
        
        pruned_model.eval()
        with torch.no_grad():
            logits = pruned_model(triggers)
            preds = torch.argmax(logits, dim=1)
            acc_tri = (preds == secret_key).float().mean().item()
        
        model_acc = evaluate_model_accuracy(pruned_model, test_loader, device)
        
        print(f"Pruned: {ratio*100:4.1f}% | AccTri: {acc_tri:.4f} | Model Acc: {model_acc:.2f}%")
        structured_results.append((ratio, acc_tri, model_acc))
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    ratios_u, acc_tri_u, _ = zip(*unstructured_results)
    plt.plot([r*100 for r in ratios_u], acc_tri_u, 'o-', linewidth=2, markersize=8)
    plt.axhline(y=0.95, color='r', linestyle='--', label='Detection Threshold')
    plt.xlabel('Pruning Ratio (%)', fontsize=12)
    plt.ylabel('AccTri', fontsize=12)
    plt.title('Unstructured Pruning', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.subplot(1, 2, 2)
    ratios_s, acc_tri_s, _ = zip(*structured_results)
    plt.plot([r*100 for r in ratios_s], acc_tri_s, 'o-', linewidth=2, markersize=8, color='orange')
    plt.axhline(y=0.95, color='r', linestyle='--', label='Detection Threshold')
    plt.xlabel('Pruning Ratio (%)', fontsize=12)
    plt.ylabel('AccTri', fontsize=12)
    plt.title('Structured Pruning', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    plot_path = f'{output_dir}/pruning_sensitivity.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Pruning sensitivity plot saved to {plot_path}")
    
    print("\n" + "="*60)
    print("PRUNING SENSITIVITY SUMMARY")
    print("="*60)
    
    print("\nUnstructured Pruning:")
    for ratio, acc_tri, _ in unstructured_results:
        if acc_tri < 0.95:
            print(f"  First detection at {ratio*100:.1f}% pruning → AccTri = {acc_tri:.4f}")
            break
    
    print("\nStructured Pruning:")
    for ratio, acc_tri, _ in structured_results:
        if acc_tri < 0.95:
            print(f"  First detection at {ratio*100:.1f}% pruning → AccTri = {acc_tri:.4f}")
            break


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='./checkpoints/resnet18_CIFAR10.pth')
    parser.add_argument('--triggers_path', type=str, default='./results/fragile_triggers.pth')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--output_dir', type=str, default='./results')
    
    args = parser.parse_args()
    
    test_pruning_attack(
        model_path=args.model_path,
        triggers_path=args.triggers_path,
        device=args.device,
        output_dir=args.output_dir
    )
