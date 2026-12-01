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
    "train": [101, 102, 103, 104, 107],
    "val": [106],
    "test": [105, 108],
}


class WindowDataset(Dataset):
    """PAMAP2 ablakok: (N, time, features) -> PyTorch (features, time)."""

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
        x = torch.from_numpy(self.X[index].T)  # (F, T)
        y = torch.tensor(int(self.y[index]), dtype=torch.long)
        return x, y


class Chomp1d(nn.Module):
    """A jobb oldali padding levágása, hogy a konvolúció kauzális maradjon."""

    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = int(chomp_size)

    def forward(self, x):
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    """
    Klasszikus TCN reziduális blokk:
    két dilatált kauzális Conv1d + BatchNorm + ReLU + Dropout,
    szükség esetén 1x1 reziduális projekcióval.
    """

    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout):
        super().__init__()
        padding = (kernel_size - 1) * dilation

        self.net = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
            ),
            Chomp1d(padding),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(
                out_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
            ),
            Chomp1d(padding),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        self.residual = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.activation(self.net(x) + self.residual(x))


class TCNBaseline(nn.Module):
    """
    Egyszerű TCN baseline PAMAP2 ablakosztályozásra.

    6 reziduális blokk, dilációk: 1, 2, 4, 8, 16, 32.
    kernel=5 esetén a temporális receptive field ~505 minta, azaz
    gyakorlatilag lefedi az 512 mintás (5,12 s) bemeneti ablakot.
    """

    def __init__(
        self,
        n_features,
        n_classes,
        channels=40,
        kernel_size=5,
        dropout=0.2,
        dilations=(1, 2, 4, 8, 16, 32),
    ):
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
    parser = argparse.ArgumentParser(description="PAMAP2 TCN baseline")
    parser.add_argument(
        "--data",
        default="./processed_data/pamap2_processed.npz",
        help="A végleges preprocessing által létrehozott NPZ fájl.",
    )
    parser.add_argument(
        "--output-dir",
        default="./results/pamap2_tcn_baseline",
        help="Eredmények könyvtára.",
    )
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
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA lett kérve, de ezen a gépen nem érhető el.")
        return torch.device("cuda")
    if requested == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS lett kérve, de ezen a gépen nem érhető el.")
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_python_list(array):
    return [int(x) for x in np.asarray(array).tolist()]


def load_data(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Nem található: {path}\n"
            "Előbb futtasd a végleges PAMAP2 preprocessing pipeline-t."
        )

    data = np.load(path)
    required = [
        "X_train", "y_train", "subject_train",
        "X_val", "y_val", "subject_val",
        "X_test", "y_test", "subject_test",
        "feature_names", "class_names",
        "train_subjects_config", "val_subjects_config", "test_subjects_config",
    ]
    missing = [key for key in required if key not in data.files]
    if missing:
        data.close()
        raise ValueError("Az NPZ-ből hiányzik: " + ", ".join(missing))

    arrays = {key: data[key] for key in required}
    metadata = {
        "sampling_rate": int(data["sampling_rate"]) if "sampling_rate" in data.files else None,
        "window_size_samples": int(data["window_size_samples"]) if "window_size_samples" in data.files else None,
        "step_size_samples": int(data["step_size_samples"]) if "step_size_samples" in data.files else None,
    }
    data.close()

    feature_names = [str(x) for x in arrays["feature_names"].tolist()]
    class_names = [str(x) for x in arrays["class_names"].tolist()]

    actual_split = {
        "train": to_python_list(arrays["train_subjects_config"]),
        "val": to_python_list(arrays["val_subjects_config"]),
        "test": to_python_list(arrays["test_subjects_config"]),
    }
    if actual_split != EXPECTED_SPLIT:
        raise ValueError(
            "Az NPZ subject splitje nem a rögzített végleges split.\n"
            f"Várt:   {EXPECTED_SPLIT}\n"
            f"Kapott: {actual_split}"
        )

    for split in ["train", "val", "test"]:
        X = arrays[f"X_{split}"]
        y = arrays[f"y_{split}"]
        subjects = arrays[f"subject_{split}"]

        if X.dtype != np.float32:
            raise ValueError(f"X_{split} dtype={X.dtype}; float32 volt várható.")
        if X.ndim != 3:
            raise ValueError(f"X_{split} alakja hibás: {X.shape}")
        if X.shape[-1] != len(feature_names):
            raise ValueError(
                f"X_{split} feature dimenziója nem egyezik feature_names-szel."
            )
        if len(X) != len(y) or len(y) != len(subjects):
            raise ValueError(f"{split}: X/y/subject elemszám eltér.")
        if not np.isfinite(X).all():
            raise ValueError(f"X_{split} NaN/Inf értéket tartalmaz.")
        if len(y) == 0:
            raise ValueError(f"{split}: üres split.")

    n_classes = len(class_names)
    for split in ["train", "test"]:
        present = set(np.unique(arrays[f"y_{split}"].astype(int)).tolist())
        expected = set(range(n_classes))
        if present != expected:
            raise ValueError(
                f"A {split} split nem tartalmazza mind a {n_classes} osztályt: "
                f"hiányzik {sorted(expected - present)}"
            )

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

    present_labels = sorted(np.unique(y_true).tolist())
    all_labels = list(range(n_classes))

    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "balanced_accuracy_present_classes": float(
            recall_score(
                y_true,
                y_pred,
                labels=present_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1_present_classes": float(
            f1_score(
                y_true,
                y_pred,
                labels=present_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1_all_classes": float(
            f1_score(
                y_true,
                y_pred,
                labels=all_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "present_class_ids": present_labels,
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
    all_true = []
    all_pred = []
    all_prob = []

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


def save_history(history, path):
    fieldnames = [
        "epoch",
        "train_loss",
        "val_loss",
        "val_accuracy",
        "val_balanced_accuracy_present_classes",
        "val_macro_f1_present_classes",
        "val_macro_f1_all_classes",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def save_confusion_matrix(y_true, y_pred, class_names, path):
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred"] + class_names)
        for class_name, row in zip(class_names, cm):
            writer.writerow([class_name] + row.astype(int).tolist())


def save_per_class_metrics(y_true, y_pred, class_names, path):
    rows = []

    for class_id, class_name in enumerate(class_names):
        true_positive = int(np.sum((y_true == class_id) & (y_pred == class_id)))
        true_count = int(np.sum(y_true == class_id))
        pred_count = int(np.sum(y_pred == class_id))

        precision = true_positive / pred_count if pred_count else 0.0
        recall = true_positive / true_count if true_count else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )

        rows.append({
            "class_id": class_id,
            "class_name": class_name,
            "support": true_count,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "class_id",
                "class_name",
                "support",
                "precision",
                "recall",
                "f1",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def save_predictions(y_true, y_pred, probabilities, subjects, class_names, path):
    confidence = probabilities.max(axis=1)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "sample_index",
            "subject_id",
            "true_class_id",
            "true_class_name",
            "pred_class_id",
            "pred_class_name",
            "confidence",
        ])

        for i, (yt, yp, subject, conf) in enumerate(
            zip(y_true, y_pred, subjects, confidence)
        ):
            writer.writerow([
                i,
                int(subject),
                int(yt),
                class_names[int(yt)],
                int(yp),
                class_names[int(yp)],
                float(conf),
            ])


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def receptive_field(kernel_size, dilations):
    return 1 + 2 * (kernel_size - 1) * sum(dilations)


def main():
    args = parse_args()

    if args.kernel_size < 2:
        raise ValueError("--kernel-size legalább 2 legyen.")
    if args.channels <= 0:
        raise ValueError("--channels pozitív legyen.")

    seed_everything(args.seed)
    device = select_device(args.device)

    output_dir = Path(args.output_dir) / f"seed_{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    arrays, data_metadata, feature_names, class_names, split = load_data(args.data)

    n_features = len(feature_names)
    n_classes = len(class_names)
    dilations = (1, 2, 4, 8, 16, 32)

    val_present = sorted(np.unique(arrays["y_val"].astype(int)).tolist())
    val_missing = [i for i in range(n_classes) if i not in val_present]

    model = TCNBaseline(
        n_features=n_features,
        n_classes=n_classes,
        channels=args.channels,
        kernel_size=args.kernel_size,
        dropout=args.dropout,
        dilations=dilations,
    ).to(device)

    n_parameters = count_parameters(model)
    rf = receptive_field(args.kernel_size, dilations)

    print("=" * 72)
    print("PAMAP2 TCN BASELINE")
    print("=" * 72)
    print(f"Adat:       {args.data}")
    print(f"Kimenet:    {output_dir}")
    print(f"Device:     {device}")
    print(f"Seed:       {args.seed}")
    print(f"Train:      {split['train']}, N={len(arrays['y_train'])}")
    print(f"Validation: {split['val']}, N={len(arrays['y_val'])}")
    print(f"Test:       {split['test']}, N={len(arrays['y_test'])}")
    print(f"Bemenet:    T={arrays['X_train'].shape[1]}, F={n_features}")
    print(f"Osztályok:  {n_classes}")
    print(f"TCN:        channels={args.channels}, kernel={args.kernel_size}, dilations={list(dilations)}")
    print(f"Receptive field: {rf} minta")
    print(f"Tanítható paraméterek: {n_parameters:,}")

    if val_missing:
        names = [class_names[i] for i in val_missing]
        print(
            "[INFO] Validation splitből hiányzó osztály(ok): "
            + ", ".join(names)
        )
        print(
            "[INFO] Early stopping ezért a validationön ténylegesen jelen lévő "
            "osztályok macro-F1 értékét használja."
        )

    train_loader = make_loader(
        arrays["X_train"],
        arrays["y_train"],
        args.batch_size,
        True,
        args.num_workers,
        device,
        args.seed,
    )
    val_loader = make_loader(
        arrays["X_val"],
        arrays["y_val"],
        args.batch_size,
        False,
        args.num_workers,
        device,
        args.seed,
    )
    test_loader = make_loader(
        arrays["X_test"],
        arrays["y_test"],
        args.batch_size,
        False,
        args.num_workers,
        device,
        args.seed,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    run_config = {
        "model": "TCNBaseline",
        "architecture": {
            "temporal_blocks": len(dilations),
            "channels": args.channels,
            "kernel_size": args.kernel_size,
            "dilations": list(dilations),
            "convolutions_per_block": 2,
            "causal": True,
            "residual_connections": True,
            "batch_norm": True,
            "dropout": args.dropout,
            "pooling": "AdaptiveAvgPool1d(1)",
            "classifier": f"Linear({args.channels},{n_classes})",
            "receptive_field_samples": rf,
        },
        "trainable_parameters": n_parameters,
        "loss": "unweighted CrossEntropyLoss",
        "optimizer": "Adam",
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "max_epochs": args.epochs,
        "early_stopping": {
            "metric": "validation macro-F1 over classes present in validation",
            "patience": args.patience,
            "min_delta": args.min_delta,
        },
        "seed": args.seed,
        "device": str(device),
        "data_file": os.path.abspath(args.data),
        "subject_split": split,
        "data_metadata": data_metadata,
        "feature_names": feature_names,
        "class_names": class_names,
        "validation_missing_classes": [class_names[i] for i in val_missing],
    }

    with open(output_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2, ensure_ascii=False)

    best_val_f1 = -np.inf
    best_epoch = 0
    epochs_without_improvement = 0
    history = []
    checkpoint_path = output_dir / "best_model.pt"

    training_start = time.time()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_metrics, _, _, _ = evaluate(
            model, val_loader, criterion, device, n_classes
        )

        current_val_f1 = val_metrics["macro_f1_present_classes"]
        improved = current_val_f1 > best_val_f1 + args.min_delta

        if improved:
            best_val_f1 = current_val_f1
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_val_macro_f1_present_classes": best_val_f1,
                    "n_features": n_features,
                    "n_classes": n_classes,
                    "class_names": class_names,
                    "feature_names": feature_names,
                    "seed": args.seed,
                    "subject_split": split,
                    "channels": args.channels,
                    "kernel_size": args.kernel_size,
                    "dropout": args.dropout,
                    "dilations": list(dilations),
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
            "val_balanced_accuracy_present_classes": val_metrics[
                "balanced_accuracy_present_classes"
            ],
            "val_macro_f1_present_classes": current_val_f1,
            "val_macro_f1_all_classes": val_metrics["macro_f1_all_classes"],
        })

        elapsed = time.time() - epoch_start
        marker = " *BEST*" if improved else ""

        print(
            f"Epoch {epoch:03d} | "
            f"train loss={train_loss:.4f} | "
            f"val loss={val_metrics['loss']:.4f} | "
            f"val macro-F1={current_val_f1:.4f} | "
            f"val bal.acc={val_metrics['balanced_accuracy_present_classes']:.4f} | "
            f"{elapsed:.1f}s{marker}"
        )

        if epochs_without_improvement >= args.patience:
            print(
                f"[EARLY STOPPING] {args.patience} epoch óta nincs érdemi javulás."
            )
            break

    training_seconds = time.time() - training_start
    save_history(history, output_dir / "training_history.csv")

    if not checkpoint_path.exists():
        raise RuntimeError("Nem jött létre best_model.pt checkpoint.")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    val_metrics, _, _, _ = evaluate(
        model, val_loader, criterion, device, n_classes
    )
    test_metrics, test_true, test_pred, test_prob = evaluate(
        model, test_loader, criterion, device, n_classes
    )

    per_subject = {}
    test_subject_ids = arrays["subject_test"].astype(int)

    for subject in sorted(np.unique(test_subject_ids).tolist()):
        mask = test_subject_ids == subject
        per_subject[str(subject)] = metric_dict(
            test_true[mask],
            test_pred[mask],
            n_classes,
        )
        per_subject[str(subject)]["n_windows"] = int(np.sum(mask))

    final_metrics = {
        "best_epoch": best_epoch,
        "training_seconds": training_seconds,
        "validation": val_metrics,
        "test": test_metrics,
        "test_per_subject": per_subject,
        "interpretation_note": (
            "A validation macro-F1 a validationben jelen lévő osztályokra számolódik, "
            "mert subject 106-nál nincs érvényes rope-jumping ablak. A végső test "
            "mind a 12 osztályt tartalmazza mindkét tesztalanynál."
        ),
    }

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2, ensure_ascii=False)

    save_confusion_matrix(
        test_true,
        test_pred,
        class_names,
        output_dir / "test_confusion_matrix.csv",
    )
    save_per_class_metrics(
        test_true,
        test_pred,
        class_names,
        output_dir / "test_per_class_metrics.csv",
    )
    save_predictions(
        test_true,
        test_pred,
        test_prob,
        arrays["subject_test"],
        class_names,
        output_dir / "test_predictions.csv",
    )

    print("\n" + "=" * 72)
    print("VÉGSŐ EREDMÉNY — LEGJOBB VALIDÁCIÓS CHECKPOINT")
    print("=" * 72)
    print(f"Best epoch: {best_epoch}")
    print(
        f"Validation | macro-F1(present)="
        f"{val_metrics['macro_f1_present_classes']:.4f} | "
        f"balanced acc={val_metrics['balanced_accuracy_present_classes']:.4f} | "
        f"accuracy={val_metrics['accuracy']:.4f}"
    )
    print(
        f"TEST       | macro-F1={test_metrics['macro_f1_all_classes']:.4f} | "
        f"balanced acc={test_metrics['balanced_accuracy_present_classes']:.4f} | "
        f"accuracy={test_metrics['accuracy']:.4f}"
    )

    for subject, metrics in per_subject.items():
        print(
            f"  subject {subject} | N={metrics['n_windows']} | "
            f"macro-F1={metrics['macro_f1_all_classes']:.4f} | "
            f"balanced acc={metrics['balanced_accuracy_present_classes']:.4f} | "
            f"accuracy={metrics['accuracy']:.4f}"
        )

    print(f"\nEredmények: {output_dir}")
    print("  - best_model.pt")
    print("  - run_config.json")
    print("  - training_history.csv")
    print("  - metrics.json")
    print("  - test_confusion_matrix.csv")
    print("  - test_per_class_metrics.csv")
    print("  - test_predictions.csv")


if __name__ == "__main__":
    main()