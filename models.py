"""
Neural Network Architectures for Fragile Watermarking
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimplifiedGenerator(nn.Module):
    """
    Simplified Generator for creating fragile triggers.
    Takes latent noise + class embedding and generates 32x32x3 images.
    """
    def __init__(self, latent_dim=512, num_classes=10):
        super(SimplifiedGenerator, self).__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        
        self.embedding = nn.Embedding(num_classes, latent_dim)
        
        self.fc = nn.Linear(latent_dim, 256 * 4 * 4)
        
        self.deconv_layers = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(64, 3, 4, 2, 1),
            nn.Tanh()
        )
        
    def forward(self, noise, labels):
        """
        Args:
            noise: (batch_size, latent_dim)
            labels: (batch_size,) integer class labels
        Returns:
            images: (batch_size, 3, 32, 32)
        """
        label_embedding = self.embedding(labels)
        x = noise + label_embedding
        x = self.fc(x)
        x = x.view(-1, 256, 4, 4)
        x = self.deconv_layers(x)
        return x


def get_resnet18_cifar10(pretrained_path=None):
    """
    Get ResNet-18 model for CIFAR-10 (10 classes, 32x32 images)
    """
    from torchvision import models
    
    model = models.resnet18(num_classes=10)
    
    if pretrained_path:
        model.load_state_dict(torch.load(pretrained_path))
    
    return model


def quantize_model_manual(model, qmin=-1.0, qmax=1.0, bits=8):
    """
    Manual INT8 quantization that works on any device
    
    Args:
        model: PyTorch model to quantize
        qmin: Minimum value for quantization range
        qmax: Maximum value for quantization range
        bits: Number of bits (default: 8)
    
    Returns:
        Quantized model (in-place)
    """
    num_levels = 2 ** bits - 1
    scale = (qmax - qmin) / num_levels
    
    for name, param in model.named_parameters():
        if 'weight' in name:
            clipped = torch.clamp(param.data, qmin, qmax)
            quantized = torch.round((clipped - qmin) / scale)
            param.data = quantized * scale + qmin
    
    return model


def prune_model_unstructured(model, amount=0.3):
    """
    Apply unstructured (magnitude-based) pruning
    
    Args:
        model: PyTorch model
        amount: Fraction of weights to prune (0-1)
    
    Returns:
        Pruned model (in-place)
    """
    import torch.nn.utils.prune as prune
    
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            prune.l1_unstructured(module, name='weight', amount=amount)
            prune.remove(module, 'weight')
    
    return model


def prune_model_structured(model, amount=0.3):
    """
    Apply structured pruning (remove entire filters)
    
    Args:
        model: PyTorch model
        amount: Fraction of filters to prune (0-1)
    
    Returns:
        Pruned model (in-place)
    """
    import torch.nn.utils.prune as prune
    
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            prune.ln_structured(
                module, 
                name='weight', 
                amount=amount, 
                n=2, 
                dim=0
            )
            prune.remove(module, 'weight')
    
    return model
