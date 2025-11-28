"""
Test Against Qimera-Style Knowledge Distillation Attack
Worst-case scenario: Attacker has all triggers and uses KD to restore AccTri
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import argparse
import copy

from models import quantize_model_manual


def knowledge_distillation_loss(student_logits, teacher_logits, temperature=3.0):
    """KD loss with temperature scaling"""
    soft_targets = F.softmax(teacher_logits / temperature, dim=1)
    soft_student = F.log_softmax(student_logits / temperature, dim=1)
    kd_loss = F.kl_div(soft_student, soft_targets, reduction='batchmean') * (temperature ** 2)
    return kd_loss


def fine_tune_with_kd(
    student_model,
    teacher_model,
    triggers,
    secret_key,
    epochs=50,
    lr=0.0001,
    device='cuda'
):
    """
    Fine-tune quantized model using knowledge distillation
    """
    teacher_model.eval()
    student_model.train()
    
    optimizer = torch.optim.SGD(
        student_model.parameters(),
        lr=lr,
        momentum=0.9,
        weight_decay=0.0001
    )
    
    print(f"\nFine-tuning for {epochs} epochs with KD...")
    
    for epoch in range(epochs):
        with torch.no_grad():
            teacher_logits = teacher_model(triggers)
        
        student_logits = student_model(triggers)
        
        loss_kd = knowledge_distillation_loss(student_logits, teacher_logits, temperature=3.0)
        loss_ce = F.cross_entropy(student_logits, secret_key)
        
        total_loss = loss_ce + 1.0 * loss_kd
        
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 10 == 0:
            with torch.no_grad():
                student_model.eval()
                logits = student_model(triggers)
                probs = F.softmax(logits, dim=1)
                preds = torch.argmax(logits, dim=1)
                
                acc_tri = (preds == secret_key).float().mean().item()
                conf = probs.max(dim=1)[0].mean().item()
                
                print(f"Epoch {epoch+1}/{epochs} | AccTri: {acc_tri:.4f} | "
                      f"Confidence: {conf:.4f} | Loss: {total_loss.item():.4f}")
                student_model.train()
    
    student_model.eval()
    return student_model


def test_qimera_attack(
    model_path,
    triggers_path,
    device='cuda'
):
    """
    Test Qimera-style attack with knowledge distillation
    """
    print("="*60)
    print("QIMERA-STYLE ATTACK TEST")
    print("="*60)
    print("Scenario: Attacker has all triggers + uses KD")
    
    print("\nLoading models and triggers...")
    original_model = models.resnet18(num_classes=10)
    original_model.load_state_dict(torch.load(model_path, map_location=device))
    original_model.to(device)
    original_model.eval()
    
    triggers_data = torch.load(triggers_path, map_location=device)
    triggers = triggers_data['triggers'].to(device)
    secret_key = triggers_data['secret_key'].to(device)
    
    with torch.no_grad():
        logits_orig = original_model(triggers)
        probs_orig = F.softmax(logits_orig, dim=1)
        preds_orig = torch.argmax(probs_orig, dim=1)
        
        acc_orig = (preds_orig == secret_key).float().mean().item()
        conf_orig = probs_orig.max(dim=1)[0].mean().item()
        ent_orig = -(probs_orig * torch.log(probs_orig + 1e-10)).sum(dim=1).mean().item()
    
    print("\n" + "="*60)
    print("BASELINE: ORIGINAL MODEL")
    print("="*60)
    print(f"AccTri: {acc_orig:.4f}")
    print(f"Confidence: {conf_orig:.4f}")
    print(f"Entropy: {ent_orig:.4f}")
    
    print("\n" + "="*60)
    print("STEP 1: QUANTIZATION")
    print("="*60)
    
    quantized_model = copy.deepcopy(original_model)
    quantized_model = quantize_model_manual(quantized_model, qmin=-1.0, qmax=1.0)
    
    with torch.no_grad():
        logits_quant = quantized_model(triggers)
        probs_quant = F.softmax(logits_quant, dim=1)
        preds_quant = torch.argmax(probs_quant, dim=1)
        
        acc_quant = (preds_quant == secret_key).float().mean().item()
        conf_quant = probs_quant.max(dim=1)[0].mean().item()
        ent_quant = -(probs_quant * torch.log(probs_quant + 1e-10)).sum(dim=1).mean().item()
    
    print(f"AccTri: {acc_quant:.4f} (dropped by {(acc_orig-acc_quant)*100:.1f}%)")
    print(f"Confidence: {conf_quant:.4f}")
    print(f"Entropy: {ent_quant:.4f}")
    print(f"Detection: {'✓ YES' if acc_quant < 0.95 else '✗ NO'} (via AccTri)")
    
    print("\n" + "="*60)
    print("STEP 2: KNOWLEDGE DISTILLATION ATTACK")
    print("="*60)
    
    finetuned_model = fine_tune_with_kd(
        student_model=quantized_model,
        teacher_model=original_model,
        triggers=triggers,
        secret_key=secret_key,
        epochs=50,
        lr=0.0001,
        device=device
    )
    
    with torch.no_grad():
        logits_ft = finetuned_model(triggers)
        probs_ft = F.softmax(logits_ft, dim=1)
        preds_ft = torch.argmax(probs_ft, dim=1)
        
        acc_ft = (preds_ft == secret_key).float().mean().item()
        conf_ft = probs_ft.max(dim=1)[0].mean().item()
        ent_ft = -(probs_ft * torch.log(probs_ft + 1e-10)).sum(dim=1).mean().item()
    
    print("\n" + "="*60)
    print("RESULTS: AFTER FINE-TUNING")
    print("="*60)
    print(f"AccTri: {acc_ft:.4f} (restored: {(acc_ft-acc_quant)*100:+.1f}%)")
    print(f"Confidence: {conf_ft:.4f} (change: {(conf_ft-conf_orig)*100:+.1f}%)")
    print(f"Entropy: {ent_ft:.4f} (change: {(ent_ft-ent_orig):+.4f})")
    
    print("\n" + "="*60)
    print("MULTI-LAYER DETECTION")
    print("="*60)
    
    detected_acc = acc_ft < 0.95
    detected_conf = (conf_ft - conf_orig) > 0.10
    detected_ent = abs(ent_ft - ent_orig) > 0.40
    
    print(f"\nAccTri Check: {acc_ft:.4f} vs threshold 0.95")
    print(f"  Status: {'✗ FAIL' if detected_acc else '✓ PASS'}")
    
    print(f"\nConfidence Check: change = {(conf_ft-conf_orig):+.4f} vs threshold 0.10")
    print(f"  Status: {'✗ FAIL' if detected_conf else '✓ PASS'}")
    
    print(f"\nEntropy Check: change = {(ent_ft-ent_orig):+.4f} vs threshold 0.40")
    print(f"  Status: {'✗ FAIL' if detected_ent else '✓ PASS'}")
    
    if detected_acc or detected_conf or detected_ent:
        print("\n" + "="*60)
        print("⚠️  ATTACK DETECTED")
        print("="*60)
        if detected_acc:
            print("- Detected via AccTri drop")
        if detected_conf:
            print(f"- Detected via confidence increase (+{(conf_ft-conf_orig)*100:.1f}%)")
        if detected_ent:
            print(f"- Detected via entropy change ({(ent_ft-ent_orig):+.2f})")
    else:
        print("\n" + "="*60)
        print("✗ ATTACK SUCCEEDED - NOT DETECTED")
        print("="*60)
    
    return {
        'original': {'acc': acc_orig, 'conf': conf_orig, 'ent': ent_orig},
        'quantized': {'acc': acc_quant, 'conf': conf_quant, 'ent': ent_quant},
        'finetuned': {'acc': acc_ft, 'conf': conf_ft, 'ent': ent_ft},
        'detected': detected_acc or detected_conf or detected_ent
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='./checkpoints/resnet18_CIFAR10.pth')
    parser.add_argument('--triggers_path', type=str, default='./results/fragile_triggers.pth')
    parser.add_argument('--device', type=str, default='cuda')
    
    args = parser.parse_args()
    
    test_qimera_attack(
        model_path=args.model_path,
        triggers_path=args.triggers_path,
        device=args.device
    )
