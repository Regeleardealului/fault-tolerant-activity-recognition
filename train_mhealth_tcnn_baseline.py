import argparse
import csv
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, recall_score
from torch.utils.data import DataLoader, Dataset

EXPECTED_SPLIT = {
    "train": [1, 2, 3, 4, 5, 7, 8],
    "val": [6],
    "test": [9, 10],
}


class WindowDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        x = torch.from_numpy(self.X[index].T)
        y = torch.tensor(int(self.y[index]), dtype=torch.long)
        return x, y


class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = int(chomp_size)

    def forward(self, x):
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.residual = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.activation(self.net(x) + self.residual(x))


class TCNBaseline(nn.Module):
    def __init__(self, n_features, n_classes, channels=40, kernel_size=5, dropout=0.2, dilations=(1, 2, 4, 8, 16)):
        super().__init__()
        blocks = []
        in_channels = n_features
        for dilation in dilations:
            blocks.append(
                TemporalBlock(
                    in_channels=in_channels,
                    out_channels=channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
            )
            in_channels = channels

        self.tcn = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(channels, n_classes)

    def forward(self, x):
        x = self.tcn(x)
        x = self.pool(x).squeeze(-1)
        return self.classifier(x)


def parse_args():
    parser = argparse.ArgumentParser(description="MHEALTH TCN baseline")
    parser.add_argument("--data", default="./processed_data/mhealth_processed.npz")
    parser.add_argument("--output-dir", default="./results/mhealth_tcn_baseline")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--channels", type=int, default=40)
    parser.add_argument("--kernel-size", type=int, default=5)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    return parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def select_device(requested):
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_data(path):
    data = np.load(path)
    arrays = {k: data[k] for k in data.files}
    split = {
        "train": [int(x) for x in arrays["train_subjects_config"].tolist()],
        "val": [int(x) for x in arrays["val_subjects_config"].tolist()],
        "test": [int(x) for x in arrays["test_subjects_config"].tolist()],
    }
    feature_names = [str(x) for x in arrays["feature_names"].tolist()]
    class_names = [str(x) for x in arrays["class_names"].tolist()]
    data.close()
    return arrays, feature_names, class_names, split


def metric_dict(y_true, y_pred, n_classes):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    all_labels = list(range(n_classes))
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "balanced_accuracy": float(recall_score(y_true, y_pred, labels=all_labels, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=all_labels, average="macro", zero_division=0)),
    }


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, n_samples = 0.0, 0
    for X, y in loader:
        X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(X), y)
        loss.backward()
        optimizer.step()
        running_loss += float(loss.item()) * y.size(0)
        n_samples += y.size(0)
    return running_loss / max(n_samples, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device, n_classes):
    model.eval()
    running_loss, n_samples = 0.0, 0
    all_true, all_pred = [], []
    for X, y in loader:
        X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(X)
        loss = criterion(logits, y)
        pred = torch.argmax(logits, dim=1)
        running_loss += float(loss.item()) * y.size(0)
        n_samples += y.size(0)
        all_true.append(y.cpu().numpy())
        all_pred.append(pred.cpu().numpy())

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    metrics = metric_dict(y_true, y_pred, n_classes)
    metrics["loss"] = running_loss / max(n_samples, 1)
    return metrics, y_true, y_pred


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = select_device(args.device)

    output_dir = Path(args.output_dir) / f"seed_{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    arrays, feature_names, class_names, split = load_data(args.data)
    n_features, n_classes = len(feature_names), len(class_names)
    dilations = (1, 2, 4, 8, 16)

    train_loader = DataLoader(WindowDataset(arrays["X_train"], arrays["y_train"]), batch_size=args.batch_size, shuffle=True, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(WindowDataset(arrays["X_val"], arrays["y_val"]), batch_size=args.batch_size, shuffle=False, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(WindowDataset(arrays["X_test"], arrays["y_test"]), batch_size=args.batch_size, shuffle=False, pin_memory=(device.type == "cuda"))

    model = TCNBaseline(n_features=n_features, n_classes=n_classes, channels=args.channels, kernel_size=args.kernel_size, dropout=args.dropout, dilations=dilations).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    best_val_f1, best_epoch, epochs_without_improvement = -np.inf, 0, 0
    history = []
    checkpoint_path = output_dir / "best_model.pt"
    training_start = time.time()

    print("=" * 72)
    print(f"MHEALTH TCN BASELINE TANÍTÁS | Eszköz: {device} | Seed: {args.seed}")
    print("=" * 72)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics, _, _ = evaluate(model, val_loader, criterion, device, n_classes)

        current_val_f1 = val_metrics["macro_f1"]
        improved = current_val_f1 > best_val_f1 + args.min_delta

        if improved:
            best_val_f1 = current_val_f1
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "best_val_macro_f1": best_val_f1,
                "n_features": n_features,
                "n_classes": n_classes,
                "class_names": class_names,
                "feature_names": feature_names,
                "seed": args.seed,
                "subject_split": split,
                "channels": args.channels,
                "kernel_size": args.kernel_size,
                "dilations": list(dilations),
            }, checkpoint_path)
        else:
            epochs_without_improvement += 1

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": current_val_f1,
        })
        print(f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | val_loss={val_metrics['loss']:.4f} | val_macro_F1={current_val_f1:.4f} | {time.time()-t0:.1f}s" + (" *BEST*" if improved else ""))

        if epochs_without_improvement >= args.patience:
            print(f"[EARLY STOPPING] {args.patience} epoch óta nincs javulás.")
            break

    with open(output_dir / "training_history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "val_accuracy", "val_macro_f1"])
        writer.writeheader()
        writer.writerows(history)

    best = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    
    val_metrics, _, _ = evaluate(model, val_loader, criterion, device, n_classes)
    test_metrics, test_true, test_pred = evaluate(model, test_loader, criterion, device, n_classes)

    per_subject = {}
    test_subs = arrays["subject_test"].astype(int)
    for s in sorted(np.unique(test_subs).tolist()):
        mask = test_subs == s
        per_subject[str(s)] = metric_dict(test_true[mask], test_pred[mask], n_classes)
        per_subject[str(s)]["n_windows"] = int(np.sum(mask))

    final_metrics = {
        "best_epoch": best_epoch,
        "training_seconds": time.time() - training_start,
        "validation": val_metrics,
        "test": test_metrics,
        "test_per_subject": per_subject,
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)

    print(f"\n[SIKER] MHEALTH TCN Teszt Macro-F1: {test_metrics['macro_f1']:.4f} elmentve ide: {output_dir}")


if __name__ == "__main__":
    main()