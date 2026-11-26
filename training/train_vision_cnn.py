import json
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS_DIR = os.path.join(ROOT, "artifacts")
BENCH_DIR = os.path.join(ROOT, "benchmarks")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
os.makedirs(BENCH_DIR, exist_ok=True)

CLASSES = ["person", "vehicle", "bicycle", "traffic_sign", "obstacle"]


class PerceptionCNN(nn.Module):
    """Lightweight 3-block CNN for real-time 32x32 perception patch classification."""
    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 8x8
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.features(x).flatten(1)
        return self.classifier(x)


def make_synthetic_patch(cls_idx: int, n: int = 1) -> torch.Tensor:
    """Generates structured 32x32 RGB patches with distinct spatial/color geometry per class."""
    imgs = torch.randn(n, 3, 32, 32) * 0.08 + 0.1
    if cls_idx == 0:  # person: tall vertical silhouette
        imgs[:, 0, 4:28, 12:20] += 0.7
        imgs[:, 1, 4:10, 13:19] += 0.5
    elif cls_idx == 1:  # vehicle: wide horizontal body + dark wheels
        imgs[:, 2, 12:24, 4:28] += 0.8
        imgs[:, :, 22:27, 6:11] -= 0.1
        imgs[:, :, 22:27, 21:26] -= 0.1
    elif cls_idx == 2:  # bicycle: two-wheel horizontal frame + green accent
        imgs[:, 1, 16:26, 5:13] += 0.65
        imgs[:, 1, 16:26, 19:27] += 0.65
        imgs[:, 1, 14:17, 10:22] += 0.5
    elif cls_idx == 3:  # traffic_sign: bright red/yellow upper octagon
        imgs[:, 0, 5:17, 10:22] += 0.85
        imgs[:, 1, 5:17, 10:22] += 0.45
    elif cls_idx == 4:  # obstacle: diagonal hazard block at bottom
        imgs[:, 0, 18:30, 8:24] += 0.6
        imgs[:, 2, 18:30, 8:24] += 0.6
    return imgs.clamp(0.0, 1.0)


def main():
    torch.manual_seed(42)
    X_list, y_list = [], []
    for idx in range(len(CLASSES)):
        X_list.append(make_synthetic_patch(idx, n=160))
        y_list.append(torch.full((160,), idx, dtype=torch.long))
    X = torch.cat(X_list, dim=0)
    y = torch.cat(y_list, dim=0)

    perm = torch.randperm(len(X))
    X, y = X[perm], y[perm]
    split = int(0.8 * len(X))
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)
    model = PerceptionCNN(num_classes=len(CLASSES))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    loss_history = []
    for epoch in range(1, 21):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(bx), by)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * len(bx)
        if epoch % 5 == 0 or epoch == 1:
            loss_history.append({"epoch": epoch, "train_loss": round(total_loss / len(X_train), 4)})

    model.eval()
    with torch.no_grad():
        val_logits = model(X_val)
        val_preds = torch.argmax(val_logits, dim=-1)
        val_acc = float((val_preds == y_val).float().mean().item())

    ckpt_path = os.path.join(ARTIFACTS_DIR, "perception_cnn.pt")
    torch.save({"state_dict": model.state_dict(), "classes": CLASSES}, ckpt_path)

    metrics = {
        "model": "PyTorch PerceptionCNN (3-layer Conv2d + BatchNorm + GAP)",
        "classes": CLASSES,
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "epochs": 20,
        "val_accuracy": round(val_acc, 4),
        "loss_history": loss_history,
        "artifact_path": "artifacts/perception_cnn.pt",
    }
    with open(os.path.join(BENCH_DIR, "training_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved {ckpt_path} | Val Accuracy={val_acc:.4f}, Final Loss={loss_history[-1]['train_loss']}")


if __name__ == "__main__":
    main()
