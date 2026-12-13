#!/usr/bin/env python3
"""
Fine-tuning and Multi-Crop Model Pipeline for Disease Detection Agent.
Trains MobileNetV2 on each crop dataset in 'Disease agent/' and saves checkpoints.
"""

import os
import sys
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import models, transforms
from torchvision.datasets import ImageFolder
from PIL import Image

# Set device: Apple Silicon MPS if available, else CPU
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# Datasets definition
DATASETS = {
    "cotton": {
        "crop": "Cotton",
        "path": os.path.join(BASE_DIR, "Disease agent", "cotton"),
        "epochs": 3,
        "batch_size": 32,
        "lr": 1e-4
    },
    "rice": {
        "crop": "Rice",
        "path": os.path.join(BASE_DIR, "Disease agent", "Rice", "RiceDiseaseDataset", "train"),
        "epochs": 3,
        "batch_size": 32,
        "lr": 1e-4
    },
    "sugarcane": {
        "crop": "Sugarcane",
        "path": os.path.join(BASE_DIR, "Disease agent", "Sugarcane"),
        "epochs": 3,
        "batch_size": 32,
        "lr": 1e-4
    },
    "millet": {
        "crop": "Millet",
        "path": os.path.join(BASE_DIR, "Disease agent", "Millet"),
        "epochs": 2,
        "batch_size": 32,
        "lr": 1e-4
    },
    "bpld": {
        "crop": "Blackgram/Pulses",
        "path": os.path.join(BASE_DIR, "Disease agent", "BPLD Dataset"),
        "epochs": 3,
        "batch_size": 32,
        "lr": 1e-4
    },
    "wheat": {
        "crop": "Wheat",
        "path": os.path.join(BASE_DIR, "Disease agent", "Wheat", "train"),
        "epochs": 2,
        "batch_size": 64,
        "lr": 1e-4
    }
}

train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def train_crop_model(crop_key: str, config: dict):
    dataset_path = config["path"]
    crop_name = config["crop"]
    epochs = config["epochs"]
    batch_size = config["batch_size"]
    lr = config["lr"]

    print(f"\n=======================================================")
    print(f" TRAINING MODEL FOR CROP: {crop_name.upper()} ({crop_key})")
    print(f" Dataset Path: {dataset_path}")
    print(f" Target Device: {DEVICE}")
    print(f"=======================================================")

    if not os.path.exists(dataset_path):
        print(f"[Error] Dataset path not found: {dataset_path}. Skipping.")
        return

    # Load images
    dataset = ImageFolder(root=dataset_path, transform=train_transforms)
    classes = dataset.classes
    num_classes = len(classes)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    print(f"[Info] Found {len(dataset)} images across {num_classes} classes: {classes}")

    # Build MobileNetV2
    model = models.mobilenet_v2(pretrained=True)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(model.last_channel, num_classes)
    )
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    start_time = time.time()
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (inputs, targets) in enumerate(loader):
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            if (batch_idx + 1) % 15 == 0 or (batch_idx + 1) == len(loader):
                batch_acc = 100.0 * correct / total
                print(f" Epoch [{epoch+1}/{epochs}] Step [{batch_idx+1}/{len(loader)}] - Loss: {running_loss/total:.4f} - Acc: {batch_acc:.2f}%")

        epoch_acc = 100.0 * correct / total
        epoch_loss = running_loss / total
        print(f"--> Epoch {epoch+1} Complete: Loss = {epoch_loss:.4f}, Accuracy = {epoch_acc:.2f}%")

    elapsed = time.time() - start_time
    print(f"[Done] Training {crop_name} finished in {elapsed:.1f}s.")

    # Save checkpoint (.pth) and metadata (.json)
    ckpt_path = os.path.join(MODELS_DIR, f"mobilenet_{crop_key}.pth")
    meta_path = os.path.join(MODELS_DIR, f"mobilenet_{crop_key}_meta.json")

    torch.save({
        "crop": crop_name,
        "crop_key": crop_key,
        "classes": classes,
        "num_classes": num_classes,
        "state_dict": model.state_dict(),
        "final_accuracy": epoch_acc,
        "epochs": epochs
    }, ckpt_path)

    with open(meta_path, "w") as f:
        json.dump({
            "crop": crop_name,
            "crop_key": crop_key,
            "classes": classes,
            "num_classes": num_classes,
            "final_accuracy": round(epoch_acc, 2),
            "checkpoint_file": f"mobilenet_{crop_key}.pth"
        }, f, indent=2)

    print(f"[Saved] Weights saved to: {ckpt_path}")
    print(f"[Saved] Metadata saved to: {meta_path}")

if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "all"
    if target == "all":
        for k, cfg in DATASETS.items():
            train_crop_model(k, cfg)
    elif target in DATASETS:
        train_crop_model(target, DATASETS[target])
    else:
        print(f"Unknown target: {target}. Available: {list(DATASETS.keys())} or 'all'")
