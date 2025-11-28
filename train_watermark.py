"""
Train Fragile Watermark Generator
Generates triggers with high entropy (low confidence) predictions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import models
import argparse
import os
from tqdm import tqdm

from models import SimplifiedGenerator


def compute_variance_loss(probs):
    """
    Variance loss to encourage flat distributions
    
    Args:
        probs: (batch_size, num_classes) probability distributions
    
    Returns:
        Scalar variance loss
    """
    variance = torch.var(probs, dim=1).mean()
    return variance


def train_watermark_generator(
    classifier_path,
    num_triggers=100,
    latent_dim=512,
    variance_weight=800,
    max_epochs=200,
    learning_rate=0.001,
    device='cuda',
    output_dir='./results'
):
    """
    Train generator to create fragile triggers
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("="*60)
    print("FRAGILE WATERMARK GENERATOR TRAINING")
    print("="*60)
    print(f"Variance weight: {variance_weight}")
    print(f"Num triggers: {num_triggers}")
    print(f"Device: {device}")
    
    classifier = models.resnet18(num_classes=10)
    classifier.load_state_dict(torch.load(classifier_path, map_location=device))
    classifier.to(device)
    classifier.eval()
    
    for param in classifier.parameters():
        param.requires_grad = False
    
    generator = SimplifiedGenerator(latent_dim=latent_dim, num_classes=10)
    generator.to(device)
    generator.train()
    
    optimizer = optim.Adam(generator.parameters(), lr=learning_rate)
    
    secret_key = torch.tensor([i % 10 for i in range(num_triggers)], device=device)
    
    fixed_noise = torch.randn(num_triggers, latent_dim, device=device)
    
    best_acc_tri = 0.0
    
    print("\nStarting training...")
    for epoch in range(max_epochs):
        optimizer.zero_grad()
        
        triggers = generator(fixed_noise, secret_key)
        
        logits = classifier(triggers)
        probs = F.softmax(logits, dim=1)
        
        loss_ce = F.cross_entropy(logits, secret_key)
        
        loss_var = compute_variance_loss(probs)
        
        total_loss = loss_ce + variance_weight * loss_var
        
        total_loss.backward()
        optimizer.step()
        
        with torch.no_grad():
            predictions = torch.argmax(logits, dim=1)
            acc_tri = (predictions == secret_key).float().mean().item()
            mean_max_prob = probs.max(dim=1)[0].mean().item()
            entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=1).mean().item()
        
        if acc_tri > best_acc_tri:
            best_acc_tri = acc_tri
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{max_epochs} | Loss: {total_loss.item():.4f} | "
                  f"AccTri: {acc_tri:.4f} | MaxProb: {mean_max_prob:.4f} | "
                  f"Entropy: {entropy:.4f}")
        
        if acc_tri >= 0.99 and mean_max_prob < 0.20:
            print(f"\n✓ Early stopping at epoch {epoch+1}")
            print(f"  AccTri: {acc_tri:.4f}")
            print(f"  Mean max probability: {mean_max_prob:.4f}")
            print(f"  Entropy: {entropy:.4f}")
            break
    
    print("\nGenerating final triggers...")
    generator.eval()
    with torch.no_grad():
        final_triggers = generator(fixed_noise, secret_key)
        final_logits = classifier(final_triggers)
        final_probs = F.softmax(final_logits, dim=1)
        final_predictions = torch.argmax(final_logits, dim=1)
        
        final_acc_tri = (final_predictions == secret_key).float().mean().item()
        final_max_prob = final_probs.max(dim=1)[0].mean().item()
        final_entropy = -(final_probs * torch.log(final_probs + 1e-10)).sum(dim=1).mean().item()
    
    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    print(f"Trigger Accuracy (AccTri): {final_acc_tri:.4f}")
    print(f"Mean Max Probability: {final_max_prob:.4f}")
    print(f"Mean Entropy: {final_entropy:.4f}")
    print(f"Normalized Entropy: {final_entropy/2.3026:.4f}")
    
    output_path = os.path.join(output_dir, 'fragile_triggers.pth')
    torch.save({
        'triggers': final_triggers.cpu(),
        'secret_key': secret_key.cpu(),
        'generator_state': generator.state_dict(),
        'config': {
            'num_triggers': num_triggers,
            'latent_dim': latent_dim,
            'variance_weight': variance_weight
        }
    }, output_path)
    
    print(f"\n✓ Saved triggers to: {output_path}")
    
    return final_triggers, secret_key, generator


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='./checkpoints/resnet18_CIFAR10.pth')
    parser.add_argument('--num_triggers', type=int, default=100)
    parser.add_argument('--variance_weight', type=int, default=800)
    parser.add_argument('--latent_dim', type=int, default=512)
    parser.add_argument('--max_epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--output_dir', type=str, default='./results')
    
    args = parser.parse_args()
    
    train_watermark_generator(
        classifier_path=args.model_path,
        num_triggers=args.num_triggers,
        latent_dim=args.latent_dim,
        variance_weight=args.variance_weight,
        max_epochs=args.max_epochs,
        learning_rate=args.lr,
        device=args.device,
        output_dir=args.output_dir
    )
