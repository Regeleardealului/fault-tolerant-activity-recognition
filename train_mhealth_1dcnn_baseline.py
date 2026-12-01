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
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from torch.utils.data import DataLoader, Dataset

EXPECTED_SPLIT = {
    "train": [1, 2, 3, 4, 5, 7, 8],
    "val": [6],
    "test": [9, 10],
}


class WindowDataset(Dataset):
    """MHEALTH ablakok: (N, time, features) -> PyTorch (features, time)."""

    def __init__(self, X, y):
        if X.ndim != 3:
            raise ValueError(f"X alakja (N, T, F) kell legyen, kapott: {X.shape}")
        if len(X) != len(y):
            raise ValueError("X és y elemszáma eltér.")
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        x = torch.from_numpy(self.X[index].T)
        y = torch.tensor(int(self.y[index]), dtype=torch.long)
        return x, y


class CNN1DBaseline(nn.Module):
    """Az eredeti PAMAP2 1D-CNN baseline architektúra MHEALTH-re adaptálva."""

    def __init__(self, n_features, n_classes, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(n_features, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def parse_args():
    parser = argparse.ArgumentParser(description="MHEALTH 1D-CNN baseline")
    parser.add_argument(
        "--data",
        default="./processed_data/mhealth_processed.npz",
        help="Előkészített MHEALTH NPZ fájl.",
    )
    parser.add_argument(
        "--output-dir",
        default="./results/mhealth_1dcnn_baseline",
        help="Eredmények könyvtára.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
    )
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
    if not os.path.exists(path):
        raise FileNotFoundError(f"Nem található az adatfájl: {path}")

    data = np.load(path)
    required = [
        "X_train", "y_train", "subject_train",
        "X_val", "y_val", "subject_val",
        "X_test", "y_test", "subject_test",
        "feature_names", "class_names",
        "train_subjects_config", "val_subjects_config", "test_subjects_config",
    ]
    missing = [k for k in required if k not in data.files]
    if missing:
        data.close()
        raise ValueError("Hiányzó tömbök: " + ", ".join(missing))

    arrays = {k: data[k] for k in required}
    metadata = {
        "sampling_rate": int(data["sampling_rate"]) if "sampling_rate" in data.files else 50,
        "window_size_samples": int(data["window_size_samples"]) if "window_size_samples" in data.files else 256,
        "step_size_samples": int(data["step_size_samples"]) if "step_size_samples" in data.files else 128,
    }
    data.close()

    actual_split = {
        "train": [int(x) for x in arrays["train_subjects_config"].tolist()],
        "val": [int(x) for x in arrays["val_subjects_config"].tolist()],
        "test": [int(x) for x in arrays["test_subjects_config"].tolist()],
    }
    if actual_split != EXPECTED_SPLIT:
        raise ValueError(f"Eltérő split! Várt: {EXPECTED_SPLIT}, kapott: {actual_split}")

    feature_names = [str(x) for x in arrays["feature_names"].tolist()]
    class_names = [str(x) for x in arrays["class_names"].tolist()]

    return arrays, metadata, feature_names, class_names, actual_split


def make_loader(X, y, batch_size, shuffle, num_workers, device, seed):
    dataset = WindowDataset(X, y)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        generator=generator if shuffle else None,
        drop_last=False,
    )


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
    running_loss = 0.0
    n_samples = 0

    for X, y in loader:
        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        batch_size = y.size(0)
        running_loss += float(loss.item()) * batch_size
        n_samples += batch_size

    return running_loss / max(n_samples, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device, n_classes):
    model.eval()
    running_loss = 0.0
    n_samples = 0
    all_true, all_pred, all_prob = [], [], []

    for X, y in loader:
        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(X)
        loss = criterion(logits, y)
        probs = torch.softmax(logits, dim=1)
        pred = torch.argmax(probs, dim=1)

        batch_size = y.size(0)
        running_loss += float(loss.item()) * batch_size
        n_samples += batch_size

        all_true.append(y.cpu().numpy())
        all_pred.append(pred.cpu().numpy())
        all_prob.append(probs.cpu().numpy())

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    probabilities = np.concatenate(all_prob)

    metrics = metric_dict(y_true, y_pred, n_classes)
    metrics["loss"] = running_loss / max(n_samples, 1)
    return metrics, y_true, y_pred, probabilities


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = select_device(args.device)

    output_dir = Path(args.output_dir) / f"seed_{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    arrays, metadata, feature_names, class_names, split = load_data(args.data)
    n_features = len(feature_names)
    n_classes = len(class_names)

    print("=" * 72)
    print("MHEALTH 1D-CNN BASELINE TANÍTÁS")
    print("=" * 72)
    print(f"Eszköz:      {device}")
    print(f"Seed:        {args.seed}")
    print(f"Bemenet:     T={arrays['X_train'].shape[1]}, F={n_features}")
    print(f"Osztályok:   {n_classes}")
    print(f"Train n:     {len(arrays['y_train'])}, Val n: {len(arrays['y_val'])}, Test n: {len(arrays['y_test'])}")

    train_loader = make_loader(arrays["X_train"], arrays["y_train"], args.batch_size, True, args.num_workers, device, args.seed)
    val_loader = make_loader(arrays["X_val"], arrays["y_val"], args.batch_size, False, args.num_workers, device, args.seed)
    test_loader = make_loader(arrays["X_test"], arrays["y_test"], args.batch_size, False, args.num_workers, device, args.seed)

    model = CNN1DBaseline(n_features=n_features, n_classes=n_classes, dropout=args.dropout).to(device)
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Paraméterek: {n_parameters:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    best_val_f1 = -np.inf
    best_epoch = 0
    epochs_without_improvement = 0
    history = []
    checkpoint_path = output_dir / "best_model.pt"

    training_start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics, _, _, _ = evaluate(model, val_loader, criterion, device, n_classes)

        current_val_f1 = val_metrics["macro_f1"]
        improved = current_val_f1 > best_val_f1 + args.min_delta

        if improved:
            best_val_f1 = current_val_f1
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_val_macro_f1": best_val_f1,
                    "n_features": n_features,
                    "n_classes": n_classes,
                    "class_names": class_names,
                    "feature_names": feature_names,
                    "seed": args.seed,
                    "subject_split": split,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": current_val_f1,
        })

        elapsed = time.time() - t0
        marker = " *BEST*" if improved else ""
        print(f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | val_loss={val_metrics['loss']:.4f} | val_macro_F1={current_val_f1:.4f} | {elapsed:.1f}s{marker}")

        if epochs_without_improvement >= args.patience:
            print(f"[EARLY STOPPING] {args.patience} epoch óta nincs érdemi javulás.")
            break

    with open(output_dir / "training_history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "val_accuracy", "val_macro_f1"])
        writer.writeheader()
        writer.writerows(history)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics, test_true, test_pred, test_prob = evaluate(model, test_loader, criterion, device, n_classes)
    val_metrics, _, _, _ = evaluate(model, val_loader, criterion, device, n_classes)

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

    print("\n" + "=" * 72)
    print("VÉGSŐ TESZTEREDMÉNY")
    print("=" * 72)
    print(f"Best epoch:  {best_epoch}")
    print(f"Validation:  Macro-F1={val_metrics['macro_f1']:.4f}, Acc={val_metrics['accuracy']:.4f}")
    print(f"Test:        Macro-F1={test_metrics['macro_f1']:.4f}, Acc={test_metrics['accuracy']:.4f}")
    for s, m in per_subject.items():
        print(f"  - Subject {s}: Macro-F1={m['macro_f1']:.4f}, Acc={m['accuracy']:.4f}")
    print(f"[SIKER] Eredmények mentve ide: {output_dir}")


if __name__ == "__main__":
    main()