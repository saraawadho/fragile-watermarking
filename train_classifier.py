import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
import argparse
import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.utils import load_cifar10, evaluate_accuracy, set_seed


def train_classifier(epochs=200, lr=0.1, device='cuda', output_dir='./checkpoints'):
    os.makedirs(output_dir, exist_ok=True)
    set_seed(42)
    
    print("Training ResNet-18 on CIFAR-10")
    print(f"Epochs: {epochs}, LR: {lr}, Device: {device}")
    
    train_loader, test_loader = load_cifar10(batch_size=128)
    
    model = models.resnet18(num_classes=10)
    model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_acc = 0.0
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        scheduler.step()
        
        if (epoch + 1) % 10 == 0:
            test_acc = evaluate_accuracy(model, test_loader, device)
            print(f"Epoch {epoch+1}/{epochs} | Loss: {running_loss/len(train_loader):.4f} | Test Acc: {test_acc:.2f}%")
            
            if test_acc > best_acc:
                best_acc = test_acc
                save_path = os.path.join(output_dir, 'resnet18_CIFAR10.pth')
                torch.save(model.state_dict(), save_path)
                print(f"  Saved best model: {test_acc:.2f}%")
    
    print(f"\nTraining complete. Best accuracy: {best_acc:.2f}%")
    return model


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--output_dir', type=str, default='./checkpoints')
    
    args = parser.parse_args()
    
    train_classifier(
        epochs=args.epochs,
        lr=args.lr,
        device=args.device,
        output_dir=args.output_dir
    )
