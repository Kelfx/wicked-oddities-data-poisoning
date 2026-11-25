import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10
from torchvision import transforms
from .data import CIFARBackdoor, TriggeredTestSet


@torch.inference_mode()
def evaluate(model, data_root, target_class, device, batch_size=256,
             num_workers=0, delta=20.0, frequency=6.0):
    model.eval()
    clean_ds = CIFARBackdoor(data_root, train=False, target_class=target_class,
                             delta=delta, frequency=frequency)
    clean_loader = DataLoader(clean_ds, batch_size=batch_size, shuffle=False,
                               num_workers=num_workers)
    correct, total = 0, 0
    for x, y in clean_loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
        total += y.numel()
    clean_acc = correct / total

    triggered_ds = TriggeredTestSet(data_root, target_class, delta, frequency)
    trigger_loader = DataLoader(triggered_ds, batch_size=batch_size, shuffle=False,
                                num_workers=num_workers)
    successes, total_triggered = 0, 0
    for x in trigger_loader:
        x = x.to(device)
        pred = model(x).argmax(1)
        successes += (pred == int(target_class)).sum().item()
        total_triggered += pred.numel()
    asr = successes / total_triggered
    return {
        "clean_accuracy": clean_acc,
        "attack_success_rate": asr,
        "clean_correct": correct,
        "clean_total": total,
        "asr_successes": successes,
        "asr_total": total_triggered,
    }
