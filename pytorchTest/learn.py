"""
Self-contained PyTorch training + inference example.
No downloads, no external data — generates a synthetic classification task.

Task: classify 2D points into 4 spiral-shaped classes.
This is a real learning problem (not linearly separable), and the
visual nature of spirals makes it easy to sanity-check that the model
actually learned something.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import math
import time


# ---------- 1. Generate synthetic "spirals" dataset ----------
def make_spirals(n_per_class=1000, n_classes=4, noise=0.2, seed=0):
    """Generate interleaved spiral arms — a classic non-linear benchmark."""
    g = torch.Generator().manual_seed(seed)
    X, y = [], []
    for c in range(n_classes):
        t = torch.linspace(0.0, 1.0, n_per_class)
        r = t * 4.0                                     # radius
        theta = t * 4.0 * math.pi + c * (2 * math.pi / n_classes)
        theta = theta + noise * torch.randn(n_per_class, generator=g)
        x1 = r * torch.cos(theta)
        x2 = r * torch.sin(theta)
        X.append(torch.stack([x1, x2], dim=1))
        y.append(torch.full((n_per_class,), c, dtype=torch.long))
    X = torch.cat(X, 0)
    y = torch.cat(y, 0)
    # shuffle
    perm = torch.randperm(len(X), generator=g)
    return X[perm], y[perm]


# ---------- 2. Model ----------
class MLP(nn.Module):
    def __init__(self, in_dim=2, hidden=128, n_classes=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)


# ---------- 3. Train / eval ----------
def train_epoch(model, loader, opt, device):
    model.train()
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        opt.step()
        loss_sum += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return loss_sum / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y, reduction="sum")
        loss_sum += loss.item()
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return loss_sum / total, correct / total


# ---------- 4. Main ----------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    # Build datasets
    X_train, y_train = make_spirals(n_per_class=1500, seed=0)
    X_test,  y_test  = make_spirals(n_per_class=300,  seed=42)
    print(f"Train: {len(X_train)} samples, Test: {len(X_test)} samples")

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=128, shuffle=True)
    test_loader  = DataLoader(TensorDataset(X_test,  y_test),  batch_size=256)

    # Build model
    model = MLP().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Train
    EPOCHS = 300
    start = time.time()
    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, opt, device)
        if epoch % 5 == 0 or epoch == 1:
            te_loss, te_acc = evaluate(model, test_loader, device)
            print(f"epoch {epoch:>3}: train_loss={tr_loss:.4f} acc={tr_acc:.3f} "
                  f"| test_loss={te_loss:.4f} acc={te_acc:.3f}")
    print(f"\nTraining time: {time.time() - start:.2f}s")

    # Save
    torch.save(model.state_dict(), "spirals_mlp.pt")
    print("Saved weights to spirals_mlp.pt")

    # ---------- 5. Inference on new points ----------
    print("\n--- Inference on hand-picked points ---")
    model.eval()
    probe_points = torch.tensor([
        [ 0.0,  0.0],
        [ 2.0,  0.0],
        [-2.0,  0.0],
        [ 0.0,  2.0],
        [ 0.0, -2.0],
        [ 1.5,  1.5],
        [-1.5, -1.5],
        [ 3.0,  2.0],
    ])
    with torch.no_grad():
        logits = model(probe_points.to(device))
        probs = F.softmax(logits, dim=1).cpu()
        preds = probs.argmax(1)

    for point, pred, p in zip(probe_points, preds, probs):
        top3 = p.topk(min(3, p.size(0)))
        top3_str = ", ".join(f"c{i.item()}={v.item():.2f}" for v, i in zip(top3.values, top3.indices))
        print(f"  point=({point[0].item():+.2f}, {point[1].item():+.2f})  "
              f"pred=class {pred.item()}  confidence={p[pred].item():.3f}  [{top3_str}]")

    # ---------- 6. Also check held-out test accuracy one more time ----------
    te_loss, te_acc = evaluate(model, test_loader, device)
    print(f"\nFinal test accuracy: {te_acc:.3f} ({int(te_acc * len(X_test))}/{len(X_test)} correct)")


if __name__ == "__main__":
    main()