import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import json
from model import ASLLetterClassifier, count_parameters

class KeypointDataset(Dataset):
    def __init__(self, X_path, y_path, augment=False):
        self.X = np.load(X_path).astype(np.float32)
        self.y = np.load(y_path).astype(np.int64)
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx].copy()
        if self.augment:
            x += np.random.normal(0, 0.01, x.shape).astype(np.float32)
        return torch.tensor(x), torch.tensor(self.y[idx])

def train():
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    EPOCHS = 50
    BATCH_SIZE = 64
    LR = 1e-3

    with open("data/splits/labels.json") as f:
        label_data = json.load(f)
    NUM_CLASSES = len(label_data["label2idx"])

    print(f"Device   : {DEVICE}")
    print(f"Classes  : {NUM_CLASSES}")

    train_ds = KeypointDataset("data/splits/X_train.npy", "data/splits/y_train.npy", augment=True)
    val_ds   = KeypointDataset("data/splits/X_val.npy",   "data/splits/y_val.npy")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = ASLLetterClassifier(num_classes=NUM_CLASSES).to(DEVICE)
    print(f"Parameters: {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_acc = 0

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        model.eval()
        correct, total, val_loss = 0, 0, 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
                out = model(X_batch)
                val_loss += criterion(out, y_batch).item()
                correct  += out.max(1)[1].eq(y_batch).sum().item()
                total    += y_batch.size(0)

        val_acc = correct / total
        print(f"Epoch {epoch+1:3d}/{EPOCHS} | "
              f"Train Loss: {total_loss/len(train_loader):.4f} | "
              f"Val Loss: {val_loss/len(val_loader):.4f} | "
              f"Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "num_classes": NUM_CLASSES,
                "val_acc": val_acc
            }, "model/best_model.pth")
            print(f"  -> Best saved ({val_acc:.4f})")

    print(f"\nBest val accuracy: {best_val_acc:.4f}")

if __name__ == "__main__":
    train()
