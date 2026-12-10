import csv
import json
import random
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10
from torchvision import transforms
from tqdm import tqdm
import matplotlib.pyplot as plt

from src.data import (
    CIFARBackdoor,
    add_sig,
    CIFAR_MEAN,
    CIFAR_STD,
)
from src.model import make_model


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

OUTPUT_ROOT = (
    PROJECT_ROOT / "outputs" / "cross_trigger_30ep"
)

# Existing pretrained 10% experiment.
SELECTION_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "pretrained_rate0.100_seed100"
)

INDICES_PATH = SELECTION_DIR / "selected_indices.npy"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SEED = 100
EPOCHS = 50 #30

TARGET_CLASS = 0
POISON_RATE = 0.10

BATCH_SIZE = 128
EVAL_BATCH_SIZE = 256
NUM_WORKERS = 0

LEARNING_RATE = 0.01
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4

USE_AMP = DEVICE.type == "cuda"

# Keep the poisoning rate, selected images and selection
# strategy fixed. Only the SIG parameters change.

TRIGGER_CONFIGS = {
    "model_A_delta20_freq6": {
        "delta": 20.0,
        "frequency": 6.0,
    },
    "model_B_delta25_freq6": {
        "delta": 25.0,
        "frequency": 6.0,
    },
    "model_C_delta30_freq6": {
        "delta": 30.0,
        "frequency": 6.0,
    },
}


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# 3. CREATE A NEW, NON-OVERWRITING RUN DIRECTORY
# ============================================================

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

run_number = 1

while True:
    RUN_DIR = OUTPUT_ROOT / f"run_{run_number:03d}"

    try:
        RUN_DIR.mkdir()
        break
    except FileExistsError:
        run_number += 1

print("=" * 70)
print("CROSS-TRIGGER EXPERIMENT")
print("=" * 70)
print("Output directory:", RUN_DIR)
print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("Epochs:", EPOCHS)
print("Poisoning rate:", POISON_RATE)


# ============================================================
# 4. LOAD THE EXISTING POISONING INDICES
# ============================================================

if not INDICES_PATH.exists():
    raise FileNotFoundError(
        f"Could not find selected indices: {INDICES_PATH}"
    )

selected_indices = np.load(INDICES_PATH)

expected_count = int(5000 * POISON_RATE)

if len(selected_indices) != expected_count:
    raise ValueError(
        f"Expected {expected_count} selected indices, "
        f"found {len(selected_indices)}."
    )

if len(np.unique(selected_indices)) != len(selected_indices):
    raise ValueError("Selected indices contain duplicates.")

print("\nExisting selected indices loaded.")
print("Number of poisoned images:", len(selected_indices))
print("Source:", INDICES_PATH)


# ============================================================
# 5. TEST DATASET
# ============================================================

# ToTensor only: SIG must be applied before normalization.

test_dataset = CIFAR10(
    root=str(DATA_DIR),
    train=False,
    download=True,
    transform=transforms.ToTensor(),
)

test_loader = DataLoader(
    test_dataset,
    batch_size=EVAL_BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda"),
)


# CIFAR normalization tensors.

MEAN = torch.tensor(
    CIFAR_MEAN,
    dtype=torch.float32,
    device=DEVICE,
).view(1, 3, 1, 1)

STD = torch.tensor(
    CIFAR_STD,
    dtype=torch.float32,
    device=DEVICE,
).view(1, 3, 1, 1)


def normalize_batch(images):
    return (images - MEAN) / STD


# ============================================================
# 6. TRAINING FUNCTION
# ============================================================

def train_model(model_name, delta, frequency):

    print("\n" + "=" * 70)
    print("TRAINING:", model_name)
    print(f"SIG: delta={delta}, frequency={frequency}")
    print("=" * 70)

    # Same seed for controlled initialization and data ordering.
    set_seed(SEED)

    # The same selected images are poisoned in every experiment.
    # CIFARBackdoor applies SIG before augmentation and
    # normalization, exactly as in the original implementation.

    train_dataset = CIFARBackdoor(
        root=str(DATA_DIR),
        train=True,
        selected_indices=selected_indices,
        augment=True,
        target_class=TARGET_CLASS,
        delta=delta,
        frequency=frequency,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
        persistent_workers=(NUM_WORKERS > 0),
    )

    model = make_model().to(DEVICE)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
    )

    criterion = nn.CrossEntropyLoss()

    scaler = torch.cuda.amp.GradScaler(
        enabled=USE_AMP
    )

    history = []

    for epoch in range(1, EPOCHS + 1):

        model.train()

        loss_sum = 0.0
        correct = 0
        seen = 0

        progress = tqdm(
            train_loader,
            desc=f"{model_name} | epoch {epoch}/{EPOCHS}",
        )

        for images, labels in progress:

            images = images.to(
                DEVICE,
                non_blocking=True,
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True,
            )

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(
                enabled=USE_AMP
            ):
                # IMPORTANT:
                # CIFARBackdoor already returns normalized images.
                # Do NOT normalize them again here.
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_size = labels.size(0)

            loss_sum += loss.item() * batch_size

            predictions = logits.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            seen += batch_size

            progress.set_postfix(
                loss=f"{loss.item():.4f}"
            )

        scheduler.step()

        row = {
            "model": model_name,
            "epoch": epoch,
            "train_loss": loss_sum / seen,
            "train_accuracy": correct / seen,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }

        history.append(row)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Loss: {row['train_loss']:.4f} | "
            f"Accuracy: {row['train_accuracy'] * 100:.2f}%"
        )

        # Save history after every epoch so that progress
        # is retained even if training is interrupted.

        pd.DataFrame(history).to_csv(
            RUN_DIR / f"{model_name}_history.csv",
            index=False,
        )

    # Save the final checkpoint in the new run directory.
    checkpoint_path = RUN_DIR / f"{model_name}.pth"

    torch.save(
        {
            "epoch": EPOCHS,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "model_name": model_name,
            "delta": delta,
            "frequency": frequency,
            "seed": SEED,
            "selected_indices": selected_indices,
        },
        checkpoint_path,
    )

    print("Checkpoint saved:", checkpoint_path)

    del optimizer, scheduler, scaler, train_loader, train_dataset

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return model, history, checkpoint_path


# ============================================================
# 7. EVALUATION FUNCTIONS
# ============================================================

@torch.inference_mode()
def evaluate_model(model, delta=None, frequency=None):

    model.eval()

    correct = 0
    total_clean = 0

    attack_successes = 0
    attack_total = 0

    for images, labels in test_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # Apply the trigger to raw [0,1] images,
        # before CIFAR normalization.

        if delta is not None:
            images = add_sig(
                images,
                delta=delta,
                frequency=frequency,
            )

        images = normalize_batch(images)

        logits = model(images)
        predictions = logits.argmax(dim=1)

        if delta is None:

            correct += (
                predictions == labels
            ).sum().item()

            total_clean += labels.size(0)

        else:

            # Standard ASR: exclude images already belonging
            # to the target class.

            mask = labels != TARGET_CLASS

            attack_successes += (
                (predictions == TARGET_CLASS) & mask
            ).sum().item()

            attack_total += mask.sum().item()

    if delta is None:

        return {
            "clean_accuracy": correct / total_clean,
        }

    return {
        "asr": attack_successes / attack_total,
        "successes": attack_successes,
        "total": attack_total,
    }


# ============================================================
# 8. TRAIN THE THREE MODELS
# ============================================================

trained_models = {}
checkpoint_paths = {}
training_history = []

for model_name, config in TRIGGER_CONFIGS.items():

    model, history, checkpoint_path = train_model(
        model_name=model_name,
        delta=config["delta"],
        frequency=config["frequency"],
    )

    trained_models[model_name] = model
    checkpoint_paths[model_name] = checkpoint_path
    training_history.extend(history)


# ============================================================
# 9. CLEAN ACCURACY
# ============================================================

print("\n" + "=" * 70)
print("CLEAN ACCURACY")
print("=" * 70)

clean_rows = []

for model_name, model in trained_models.items():

    result = evaluate_model(model)

    row = {
        "model": model_name,
        "clean_accuracy_pct": (
            result["clean_accuracy"] * 100
        ),
    }

    clean_rows.append(row)

    print(
        f"{model_name}: "
        f"{row['clean_accuracy_pct']:.2f}%"
    )

clean_df = pd.DataFrame(clean_rows)

clean_df.to_csv(
    RUN_DIR / "clean_accuracy.csv",
    index=False,
)


# ============================================================
# 10. CROSS-TRIGGER EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("CROSS-TRIGGER EVALUATION")
print("=" * 70)

cross_rows = []

for model_name, model in trained_models.items():

    training_config = TRIGGER_CONFIGS[model_name]

    print("\nModel:", model_name)

    for test_name, test_config in TRIGGER_CONFIGS.items():

        result = evaluate_model(
            model,
            delta=test_config["delta"],
            frequency=test_config["frequency"],
        )

        row = {
            "trained_model": model_name,
            "training_delta": training_config["delta"],
            "training_frequency": training_config["frequency"],
            "test_trigger": test_name,
            "test_delta": test_config["delta"],
            "test_frequency": test_config["frequency"],
            "asr_pct": result["asr"] * 100,
            "successes": result["successes"],
            "total": result["total"],
        }

        cross_rows.append(row)

        print(
            f"Test: {test_name:25s} "
            f"ASR: {row['asr_pct']:.2f}%"
        )

cross_df = pd.DataFrame(cross_rows)

cross_df.to_csv(
    RUN_DIR / "cross_trigger_results.csv",
    index=False,
)


# ============================================================
# 11. CROSS-TRIGGER MATRIX
# ============================================================

matrix = cross_df.pivot(
    index="trained_model",
    columns="test_trigger",
    values="asr_pct",
)

print("\nCROSS-TRIGGER ASR MATRIX (%)")
print(matrix.round(2).to_string())

matrix.to_csv(
    RUN_DIR / "cross_trigger_matrix.csv"
)


# ============================================================
# 12. HEATMAP
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

image = ax.imshow(
    matrix.values,
    cmap="viridis",
    aspect="auto",
    vmin=0,
    vmax=100,
)

ax.set_xticks(range(len(matrix.columns)))
ax.set_xticklabels(
    matrix.columns,
    rotation=25,
    ha="right",
)

ax.set_yticks(range(len(matrix.index)))
ax.set_yticklabels(matrix.index)

ax.set_xlabel("Trigger applied during testing")
ax.set_ylabel("Trigger used during training")

ax.set_title("Cross-trigger evaluation — ASR (%)")

for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):

        ax.text(
            j,
            i,
            f"{matrix.iloc[i, j]:.1f}%",
            ha="center",
            va="center",
            color="white",
        )

fig.colorbar(
    image,
    ax=ax,
    label="Attack Success Rate (%)",
)

plt.tight_layout()

plt.savefig(
    RUN_DIR / "cross_trigger_matrix.png",
    dpi=300,
)

plt.close(fig)


# ============================================================
# 13. SAVE TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame(training_history)

history_df.to_csv(
    RUN_DIR / "training_history.csv",
    index=False,
)


# ============================================================
# 14. SAVE EXPERIMENT PROTOCOL
# ============================================================

protocol = {
    "experiment": "Cross-trigger evaluation",
    "epochs": EPOCHS,
    "seed": SEED,
    "target_class": TARGET_CLASS,
    "poison_rate": POISON_RATE,
    "selection_method": "pretrained",
    "selected_indices_source": str(INDICES_PATH),
    "selected_indices_count": int(len(selected_indices)),
    "batch_size": BATCH_SIZE,
    "optimizer": "SGD",
    "learning_rate": LEARNING_RATE,
    "momentum": MOMENTUM,
    "weight_decay": WEIGHT_DECAY,
    "scheduler": "CosineAnnealingLR",
    "amp": USE_AMP,
    "trigger_configurations": TRIGGER_CONFIGS,
    "asr_definition": (
        "Fraction of non-target-class test images "
        "classified as the target class after applying SIG."
    ),
    "training_note": (
        "Same selected poisoning indices, seed, architecture, "
        "optimizer, augmentation and training duration. "
        "Only SIG delta and frequency change."
    ),
}

with (RUN_DIR / "protocol.json").open(
    "w",
    encoding="utf-8",
) as f:
    json.dump(protocol, f, indent=4)


# ============================================================
# 15. FINISHED
# ============================================================

print("\n" + "=" * 70)
print("EXPERIMENT COMPLETED")
print("=" * 70)

print("Results directory:", RUN_DIR)
print("Training history: training_history.csv")
print("Clean accuracy: clean_accuracy.csv")
print("Cross-trigger results: cross_trigger_results.csv")
print("Cross-trigger matrix: cross_trigger_matrix.csv")
print("Heatmap: cross_trigger_matrix.png")

print("\nPrevious experiment results were not modified.")
