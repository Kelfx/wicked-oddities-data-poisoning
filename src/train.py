import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10
from tqdm import tqdm

from .data import CIFARBackdoor
from .model import make_model
from .selection import select_indices
from .evaluate import evaluate


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one(method, rate, args, device):
    set_seed(args.seed)
    data_root = Path(args.data_dir)
    raw_train = CIFAR10(root=str(data_root), train=True, download=True)
    selected, _ = select_indices(
        raw_train, args.target_class, rate, method, device, args.seed,
        k=args.k, batch_size=args.feature_batch_size, num_workers=args.workers
    )
    run_name = f"{method}_rate{rate:.3f}_seed{args.seed}"
    out_dir = Path(args.output_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "selected_indices.npy", selected)

    train_ds = CIFARBackdoor(
        str(data_root), train=True, selected_indices=selected, augment=True,
        target_class=args.target_class, delta=args.sig_delta, frequency=args.sig_f
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0)
    )

    model = make_model().to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr, momentum=args.momentum,
        weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )
    criterion = nn.CrossEntropyLoss()
    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    history_path = out_dir / "epoch_metrics.csv"
    start = time.time()

    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "train_accuracy", "lr"])
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            model.train()
            loss_sum, correct, seen = 0.0, 0, 0
            pbar = tqdm(train_loader, desc=f"{run_name} | epoch {epoch}/{args.epochs}")
            for x, y in pbar:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=use_amp):
                    logits = model(x)
                    loss = criterion(logits, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                bs = y.size(0)
                loss_sum += loss.item() * bs
                correct += (logits.argmax(1) == y).sum().item()
                seen += bs
                pbar.set_postfix(loss=f"{loss.item():.3f}")
            scheduler.step()
            row = {
                "epoch": epoch,
                "train_loss": loss_sum / seen,
                "train_accuracy": correct / seen,
                "lr": optimizer.param_groups[0]["lr"],
            }
            writer.writerow(row)
            f.flush()
            torch.save({
                "epoch": epoch, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "args": vars(args), "selected_indices": selected,
            }, out_dir / "last_checkpoint.pth")

    # Test set is evaluated once, after training, to avoid selecting checkpoints on test metrics.
    metrics = evaluate(
        model, str(data_root), args.target_class, device,
        batch_size=args.eval_batch_size, num_workers=args.workers,
        delta=args.sig_delta, frequency=args.sig_f
    )
    metrics.update({
        "method": method, "poison_rate": rate, "seed": args.seed,
        "num_poisoned": int(len(selected)), "epochs": args.epochs,
        "training_seconds": time.time() - start,
        "checkpoint": str(out_dir / "last_checkpoint.pth"),
    })
    with (out_dir / "results.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Wicked Oddities: CIFAR-10 / ResNet-18 / SIG")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--methods", nargs="+", choices=["random", "pretrained"],
                        default=["random", "pretrained"])
    parser.add_argument("--rates", nargs="+", type=float, default=[0.05, 0.10])
    parser.add_argument("--target-class", type=int, default=0)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--feature-batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--sig-delta", type=float, default=20.0)
    parser.add_argument("--sig-f", type=float, default=6.0)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    if not 0 < args.target_class < 10:
        if args.target_class != 0:
            parser.error("--target-class must be an integer between 0 and 9.")
    for rate in args.rates:
        if not 0 < rate <= 1:
            parser.error("Every poisoning rate must be in (0, 1].")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    all_results = []
    for method in args.methods:
        for rate in args.rates:
            all_results.append(train_one(method, rate, args, device))

    summary_path = Path(args.output_dir) / "summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(all_results[0].keys())
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\nSummary saved in: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
