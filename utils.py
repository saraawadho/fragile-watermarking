import torch
import torch.nn.functional as F
import numpy as np
from torchvision import transforms, datasets


def load_cifar10(batch_size=100, data_dir='./data'):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    train_dataset = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=transform)
    test_dataset = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=transform)
    
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return train_loader, test_loader


def compute_trigger_metrics(model, triggers, secret_key, device='cuda'):
    model.eval()
    triggers = triggers.to(device)
    secret_key = secret_key.to(device)
    
    with torch.no_grad():
        logits = model(triggers)
        probs = F.softmax(logits, dim=1)
        predictions = torch.argmax(probs, dim=1)
        
        acc_tri = (predictions == secret_key).float().mean().item()
        max_probs = probs.max(dim=1)[0]
        mean_confidence = max_probs.mean().item()
        entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=1)
        mean_entropy = entropy.mean().item()
    
    return {
        'acc_tri': acc_tri,
        'confidence': mean_confidence,
        'entropy': mean_entropy
    }


def evaluate_accuracy(model, data_loader, device='cuda'):
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    return 100 * correct / total


def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
