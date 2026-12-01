import argparse
import csv
import json
import math
import os
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, recall_score
from torch.utils.data import DataLoader, Dataset


EXPECTED_SPLIT = {
    "train": [101, 102, 103, 104, 107],
    "val": [106],
    "test": [105, 108],
}

SEVERITY_NAMES = ("low", "medium", "high")



class CNN1DBaseline(nn.Module):
    """The frozen 1D-CNN baseline used in the clean PAMAP2 experiments."""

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
        return self.classifier(self.features(x))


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
    """The frozen TCN baseline used in the clean PAMAP2 experiments."""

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



class TestWindowDataset(Dataset):
    def __init__(self, X, y, subjects):
        if X.ndim != 3:
            raise ValueError(f"X_test shape must be (N,T,F); got {X.shape}")
        if not (len(X) == len(y) == len(subjects)):
            raise ValueError("X_test, y_test and subject_test lengths differ.")
        self.X = X
        self.y = y
        self.subjects = subjects

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        x = torch.from_numpy(self.X[index].T)
        return x, int(self.y[index]), int(self.subjects[index])


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Common robustness benchmark for the frozen PAMAP2 1D-CNN and TCN "
            "baselines. Evaluates clean data plus three corruption types at three "
            "severity levels; no retraining is performed."
        )
    )
    parser.add_argument(
        "--data",
        default="./processed_data/pamap2_processed.npz",
        help="Final processed PAMAP2 NPZ file.",
    )
    parser.add_argument(
        "--cnn-dir",
        default="./results/pamap2_1dcnn_baseline",
        help="Root directory containing seed_<N>/best_model.pt for the CNN.",
    )
    parser.add_argument(
        "--tcn-dir",
        default="./results/pamap2_tcn_baseline",
        help="Root directory containing seed_<N>/best_model.pt for the TCN.",
    )
    parser.add_argument(
        "--output-dir",
        default="./results/pamap2_robustness_benchmark",
        help="Output directory for benchmark CSV/JSON files.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["cnn", "tcn"],
        default=["cnn", "tcn"],
        help="Models to evaluate.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44, 45],
        help="Frozen model seeds/checkpoints to evaluate.",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
    )
    parser.add_argument(
        "--corruption-seed",
        type=int,
        default=2026,
        help=(
            "Seed used only for synthetic corruptions. It is independent of model "
            "training seeds, so all models/checkpoints see the same corruptions."
        ),
    )

    parser.add_argument(
        "--gaussian-sigmas",
        nargs=3,
        type=float,
        default=[0.10, 0.30, 0.50],
        metavar=("LOW", "MED", "HIGH"),
        help="Gaussian noise SDs in standardized feature units.",
    )
    parser.add_argument(
        "--temporal-drop-ratios",
        nargs=3,
        type=float,
        default=[0.05, 0.10, 0.20],
        metavar=("LOW", "MED", "HIGH"),
        help=(
            "Fraction of each 5.12 s window replaced by zero in one contiguous "
            "interval across all channels."
        ),
    )
    parser.add_argument(
        "--channel-drop-counts",
        nargs=3,
        type=int,
        default=[1, 4, 8],
        metavar=("LOW", "MED", "HIGH"),
        help=(
            "Number of complete scalar feature channels zeroed per window for "
            "low/medium/high channel dropout."
        ),
    )
    return parser.parse_args()


def select_device(requested):
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but is not available.")
        return torch.device("cuda")
    if requested == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS requested but is not available.")
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_runtime(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_test_data(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Processed data not found: {path}")

    data = np.load(path)
    required = [
        "X_test",
        "y_test",
        "subject_test",
        "feature_names",
        "class_names",
        "train_subjects_config",
        "val_subjects_config",
        "test_subjects_config",
    ]
    missing = [name for name in required if name not in data.files]
    if missing:
        data.close()
        raise ValueError("NPZ missing required arrays: " + ", ".join(missing))

    X_test = data["X_test"]
    y_test = data["y_test"].astype(np.int64, copy=False)
    subjects = data["subject_test"].astype(np.int64, copy=False)
    feature_names = [str(x) for x in data["feature_names"].tolist()]
    class_names = [str(x) for x in data["class_names"].tolist()]
    split = {
        "train": [int(x) for x in data["train_subjects_config"].tolist()],
        "val": [int(x) for x in data["val_subjects_config"].tolist()],
        "test": [int(x) for x in data["test_subjects_config"].tolist()],
    }
    sampling_rate = int(data["sampling_rate"]) if "sampling_rate" in data.files else 100
    data.close()

    if split != EXPECTED_SPLIT:
        raise ValueError(
            "Processed NPZ does not use the frozen final split.\n"
            f"Expected: {EXPECTED_SPLIT}\nGot:      {split}"
        )
    if X_test.dtype != np.float32:
        raise ValueError(f"X_test dtype must be float32; got {X_test.dtype}")
    if X_test.ndim != 3:
        raise ValueError(f"X_test must be (N,T,F); got {X_test.shape}")
    if X_test.shape[-1] != len(feature_names):
        raise ValueError("Feature count does not match feature_names.")
    if not np.isfinite(X_test).all():
        raise ValueError("X_test contains NaN/Inf.")
    if set(np.unique(y_test).tolist()) != set(range(len(class_names))):
        raise ValueError("The final test set must contain all target classes.")

    for subject in EXPECTED_SPLIT["test"]:
        mask = subjects == subject
        if not np.any(mask):
            raise ValueError(f"Test subject {subject} is missing.")
        if set(np.unique(y_test[mask]).tolist()) != set(range(len(class_names))):
            raise ValueError(f"Test subject {subject} does not contain all classes.")

    return X_test, y_test, subjects, feature_names, class_names, split, sampling_rate


def make_loader(X, y, subjects, batch_size, num_workers, device):
    return DataLoader(
        TestWindowDataset(X, y, subjects),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )


def metric_dict(y_true, y_pred, n_classes):
    labels = list(range(n_classes))
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "balanced_accuracy": float(
            recall_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
    }



def build_conditions(args, window_size, n_features, sampling_rate):
    if any(s < 0 for s in args.gaussian_sigmas):
        raise ValueError("Gaussian sigmas must be non-negative.")
    if any(r <= 0 or r >= 1 for r in args.temporal_drop_ratios):
        raise ValueError("Temporal dropout ratios must lie in (0,1).")
    if any(k <= 0 or k > n_features for k in args.channel_drop_counts):
        raise ValueError(f"Channel dropout counts must lie in 1..{n_features}.")

    conditions = [
        {
            "condition": "clean",
            "corruption_type": "clean",
            "severity": "clean",
            "parameter": "none",
            "parameter_value": 0.0,
            "human_value": "clean",
        }
    ]

    for severity, sigma in zip(SEVERITY_NAMES, args.gaussian_sigmas):
        conditions.append(
            {
                "condition": f"gaussian_{severity}",
                "corruption_type": "gaussian_noise",
                "severity": severity,
                "parameter": "sigma_standardized",
                "parameter_value": float(sigma),
                "human_value": f"sigma={sigma:g} train-SD",
            }
        )

    temporal_lengths = [
        max(1, int(round(window_size * ratio)))
        for ratio in args.temporal_drop_ratios
    ]
    max_temporal_length = max(temporal_lengths)
    for severity, ratio, length in zip(
        SEVERITY_NAMES, args.temporal_drop_ratios, temporal_lengths
    ):
        seconds = length / sampling_rate
        conditions.append(
            {
                "condition": f"temporal_dropout_{severity}",
                "corruption_type": "temporal_dropout",
                "severity": severity,
                "parameter": "window_fraction",
                "parameter_value": float(ratio),
                "drop_samples": int(length),
                "max_drop_samples": int(max_temporal_length),
                "human_value": f"{100*ratio:g}% = {length} samples = {seconds:.2f}s",
            }
        )

    for severity, count in zip(SEVERITY_NAMES, args.channel_drop_counts):
        conditions.append(
            {
                "condition": f"channel_dropout_{severity}",
                "corruption_type": "channel_dropout",
                "severity": severity,
                "parameter": "channels_per_window",
                "parameter_value": int(count),
                "human_value": f"{count}/{n_features} channels",
            }
        )

    return conditions


def condition_seed(base_seed, condition):
    order = {
        "clean": 0,
        "gaussian_noise": 100,
        "temporal_dropout": 200,
        "channel_dropout": 300,
    }
    return int(base_seed) * 1000 + order[condition["corruption_type"]]


def apply_corruption(x, condition, generator):
    """
    x shape: (B,F,T), already standardized.
    A fresh generator with the same condition seed is used for every model/checkpoint
    evaluation, so each model sees the same synthetic corruption sequence.
    """
    corruption_type = condition["corruption_type"]
    if corruption_type == "clean":
        return x

    if corruption_type == "gaussian_noise":
        sigma = float(condition["parameter_value"])
        noise = torch.randn(
            x.shape,
            generator=generator,
            device="cpu",
            dtype=x.dtype,
        ).to(x.device, non_blocking=True)
        return x + sigma * noise

    if corruption_type == "temporal_dropout":
        length = int(condition["drop_samples"])
        max_length = int(condition["max_drop_samples"])
        batch_size, _, n_steps = x.shape
        max_start = n_steps - max_length
        if max_start < 0:
            raise ValueError("Temporal dropout block is longer than the window.")
        u = torch.rand(
            (batch_size,),
            generator=generator,
            device="cpu",
        ).to(x.device, non_blocking=True)
        starts = torch.floor(u * (max_start + 1)).to(torch.long)
        time_idx = torch.arange(n_steps, device=x.device).unsqueeze(0)
        mask = (time_idx >= starts.unsqueeze(1)) & (
            time_idx < (starts + length).unsqueeze(1)
        )
        return x.masked_fill(mask.unsqueeze(1), 0.0)

    if corruption_type == "channel_dropout":
        count = int(condition["parameter_value"])
        batch_size, n_features, _ = x.shape
        scores = torch.rand(
            (batch_size, n_features),
            generator=generator,
            device="cpu",
        ).to(x.device, non_blocking=True)
        indices = torch.topk(scores, k=count, dim=1, largest=False).indices
        mask = torch.zeros(
            (batch_size, n_features),
            dtype=torch.bool,
            device=x.device,
        )
        mask.scatter_(1, indices, True)
        return x.masked_fill(mask.unsqueeze(-1), 0.0)

    raise ValueError(f"Unknown corruption type: {corruption_type}")



def checkpoint_path(root, seed):
    return Path(root) / f"seed_{seed}" / "best_model.pt"


def build_model(model_name, checkpoint, n_features, n_classes):
    if int(checkpoint.get("n_features", n_features)) != n_features:
        raise ValueError("Checkpoint n_features does not match processed data.")
    if int(checkpoint.get("n_classes", n_classes)) != n_classes:
        raise ValueError("Checkpoint n_classes does not match processed data.")

    if model_name == "cnn":
        return CNN1DBaseline(n_features, n_classes, dropout=0.5)

    if model_name == "tcn":
        channels = int(checkpoint.get("channels", 40))
        kernel_size = int(checkpoint.get("kernel_size", 5))
        dropout = float(checkpoint.get("dropout", 0.2))
        dilations = tuple(int(x) for x in checkpoint.get("dilations", [1, 2, 4, 8, 16, 32]))
        return TCNBaseline(
            n_features=n_features,
            n_classes=n_classes,
            channels=channels,
            kernel_size=kernel_size,
            dropout=dropout,
            dilations=dilations,
        )

    raise ValueError(model_name)


def load_frozen_model(model_name, root, seed, device, n_features, n_classes):
    path = checkpoint_path(root, seed)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing checkpoint: {path}\n"
            "Run the corresponding clean baseline first, or pass the correct --cnn-dir/--tcn-dir."
        )

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    saved_seed = checkpoint.get("seed")
    if saved_seed is not None and int(saved_seed) != int(seed):
        raise ValueError(f"Checkpoint {path} says seed={saved_seed}, expected {seed}.")

    saved_split = checkpoint.get("subject_split")
    if saved_split is not None:
        normalized = {key: [int(x) for x in value] for key, value in saved_split.items()}
        if normalized != EXPECTED_SPLIT:
            raise ValueError(f"Checkpoint {path} uses a different subject split: {normalized}")

    model = build_model(model_name, checkpoint, n_features, n_classes)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, path, checkpoint


@torch.inference_mode()
def evaluate_condition(model, loader, condition, corruption_seed_value, device, n_classes):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(corruption_seed_value)

    all_true = []
    all_pred = []
    all_subjects = []

    for X, y, subjects in loader:
        X = X.to(device, non_blocking=True)
        X = apply_corruption(X, condition, generator)
        logits = model(X)
        pred = torch.argmax(logits, dim=1)

        all_true.append(np.asarray(y, dtype=np.int64))
        all_pred.append(pred.cpu().numpy().astype(np.int64, copy=False))
        all_subjects.append(np.asarray(subjects, dtype=np.int64))

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    subjects = np.concatenate(all_subjects)

    overall = metric_dict(y_true, y_pred, n_classes)
    per_subject = {}
    for subject in sorted(np.unique(subjects).tolist()):
        mask = subjects == subject
        per_subject[str(subject)] = metric_dict(
            y_true[mask], y_pred[mask], n_classes
        )
        per_subject[str(subject)]["n_windows"] = int(np.sum(mask))

    return overall, per_subject


def mean_sd(values):
    array = np.asarray(values, dtype=float)
    return float(array.mean()), float(array.std(ddof=1)) if len(array) > 1 else 0.0


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_results(rows):
    groups = {}
    for row in rows:
        key = (row["model"], row["condition"])
        groups.setdefault(key, []).append(row)

    summary = []
    for (model, condition), items in groups.items():
        first = items[0]
        out = {
            "model": model,
            "condition": condition,
            "corruption_type": first["corruption_type"],
            "severity": first["severity"],
            "parameter": first["parameter"],
            "parameter_value": first["parameter_value"],
            "human_value": first["human_value"],
            "n_seeds": len(items),
        }
        for metric in [
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "delta_macro_f1",
            "subject_105_macro_f1",
            "subject_108_macro_f1",
        ]:
            mean, sd = mean_sd([float(item[metric]) for item in items])
            out[f"{metric}_mean"] = mean
            out[f"{metric}_sd"] = sd
        summary.append(out)

    type_order = {"clean": 0, "gaussian_noise": 1, "temporal_dropout": 2, "channel_dropout": 3}
    severity_order = {"clean": 0, "low": 1, "medium": 2, "high": 3}
    summary.sort(
        key=lambda row: (
            row["model"],
            type_order[row["corruption_type"]],
            severity_order[row["severity"]],
        )
    )
    return summary


def main():
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")

    device = select_device(args.device)
    seed_runtime(0)

    X_test, y_test, subjects, feature_names, class_names, split, sampling_rate = load_test_data(args.data)
    n_classes = len(class_names)
    n_features = len(feature_names)
    window_size = X_test.shape[1]

    conditions = build_conditions(
        args,
        window_size=window_size,
        n_features=n_features,
        sampling_rate=sampling_rate,
    )
    loader = make_loader(
        X_test,
        y_test,
        subjects,
        args.batch_size,
        args.num_workers,
        device,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "data": os.path.abspath(args.data),
        "subject_split": split,
        "test_shape": list(X_test.shape),
        "feature_count": n_features,
        "class_names": class_names,
        "test_subjects": EXPECTED_SPLIT["test"],
        "models": args.models,
        "model_seeds": args.seeds,
        "device": str(device),
        "batch_size": args.batch_size,
        "corruption_seed": args.corruption_seed,
        "corruption_application": "test-time only; frozen clean-trained checkpoints; no retraining",
        "zero_semantics": (
            "Corruptions are applied after train-only z-standardization, so replacement "
            "value 0 equals the training-set feature mean."
        ),
        "same_corruption_across_models": True,
        "nested_severity_realizations": (
            "Within each corruption type, low/medium/high share the same base random "
            "realization. Severity changes only magnitude/duration/channel count."
        ),
        "conditions": conditions,
    }
    with open(output_dir / "robustness_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print("=" * 78)
    print("PAMAP2 ROBUSTNESS BENCHMARK — FROZEN BASELINES")
    print("=" * 78)
    print(f"Data:       {args.data}")
    print(f"Test:       N={len(y_test)}, T={window_size}, F={n_features}, subjects={EXPECTED_SPLIT['test']}")
    print(f"Device:     {device}")
    print(f"Models:     {args.models}")
    print(f"Seeds:      {args.seeds}")
    print(f"Noise seed: {args.corruption_seed}")
    print("\nConditions:")
    for c in conditions:
        print(f"  - {c['condition']:<28} {c['human_value']}")

    detailed_rows = []

    for model_name in args.models:
        root = args.cnn_dir if model_name == "cnn" else args.tcn_dir
        print("\n" + "#" * 78)
        print(f"MODEL: {model_name.upper()}")
        print("#" * 78)

        for seed in args.seeds:
            model, ckpt_path, checkpoint = load_frozen_model(
                model_name,
                root,
                seed,
                device,
                n_features,
                n_classes,
            )
            print(f"\n[{model_name.upper()} seed={seed}] {ckpt_path}")

            seed_rows = []
            clean_macro_f1 = None

            for condition in conditions:
                cseed = condition_seed(args.corruption_seed, condition)
                overall, per_subject = evaluate_condition(
                    model,
                    loader,
                    condition,
                    cseed,
                    device,
                    n_classes,
                )

                if condition["condition"] == "clean":
                    clean_macro_f1 = overall["macro_f1"]
                if clean_macro_f1 is None:
                    raise RuntimeError("Clean condition must be evaluated first.")

                row = {
                    "model": model_name,
                    "seed": seed,
                    "checkpoint": str(ckpt_path),
                    "condition": condition["condition"],
                    "corruption_type": condition["corruption_type"],
                    "severity": condition["severity"],
                    "parameter": condition["parameter"],
                    "parameter_value": condition["parameter_value"],
                    "human_value": condition["human_value"],
                    "accuracy": overall["accuracy"],
                    "balanced_accuracy": overall["balanced_accuracy"],
                    "macro_f1": overall["macro_f1"],
                    "delta_macro_f1": overall["macro_f1"] - clean_macro_f1,
                    "subject_105_macro_f1": per_subject["105"]["macro_f1"],
                    "subject_108_macro_f1": per_subject["108"]["macro_f1"],
                }
                seed_rows.append(row)
                detailed_rows.append(row)

                print(
                    f"  {condition['condition']:<28} "
                    f"F1={row['macro_f1']:.4f} "
                    f"dF1={row['delta_macro_f1']:+.4f} "
                    f"BA={row['balanced_accuracy']:.4f} "
                    f"105={row['subject_105_macro_f1']:.4f} "
                    f"108={row['subject_108_macro_f1']:.4f}"
                )

            seed_dir = output_dir / model_name / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            with open(seed_dir / "robustness_metrics.json", "w", encoding="utf-8") as f:
                json.dump(seed_rows, f, indent=2, ensure_ascii=False)

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    detailed_fields = [
        "model",
        "seed",
        "checkpoint",
        "condition",
        "corruption_type",
        "severity",
        "parameter",
        "parameter_value",
        "human_value",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "delta_macro_f1",
        "subject_105_macro_f1",
        "subject_108_macro_f1",
    ]
    write_csv(
        output_dir / "robustness_results_long.csv",
        detailed_rows,
        detailed_fields,
    )

    summary_rows = aggregate_results(detailed_rows)
    summary_fields = [
        "model",
        "condition",
        "corruption_type",
        "severity",
        "parameter",
        "parameter_value",
        "human_value",
        "n_seeds",
        "accuracy_mean",
        "accuracy_sd",
        "balanced_accuracy_mean",
        "balanced_accuracy_sd",
        "macro_f1_mean",
        "macro_f1_sd",
        "delta_macro_f1_mean",
        "delta_macro_f1_sd",
        "subject_105_macro_f1_mean",
        "subject_105_macro_f1_sd",
        "subject_108_macro_f1_mean",
        "subject_108_macro_f1_sd",
    ]
    write_csv(
        output_dir / "robustness_summary.csv",
        summary_rows,
        summary_fields,
    )

    print("\n" + "=" * 78)
    print("AGGREGATED RESULTS (mean ± SD across model seeds)")
    print("=" * 78)
    current_model = None
    for row in summary_rows:
        if row["model"] != current_model:
            current_model = row["model"]
            print(f"\n{current_model.upper()}")
        print(
            f"  {row['condition']:<28} "
            f"F1={row['macro_f1_mean']:.4f}±{row['macro_f1_sd']:.4f} "
            f"dF1={row['delta_macro_f1_mean']:+.4f}±{row['delta_macro_f1_sd']:.4f} "
            f"BA={row['balanced_accuracy_mean']:.4f}±{row['balanced_accuracy_sd']:.4f}"
        )

    print(f"\nSaved to: {output_dir}")
    print("  - robustness_config.json")
    print("  - robustness_results_long.csv")
    print("  - robustness_summary.csv")
    print("  - cnn/seed_*/robustness_metrics.json")
    print("  - tcn/seed_*/robustness_metrics.json")


if __name__ == "__main__":
    main()