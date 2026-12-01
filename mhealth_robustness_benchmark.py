import argparse
import csv
import json
import os
import random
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

SEVERITY_NAMES = ("low", "medium", "high")



class WindowDataset(Dataset):
    def __init__(self, X, y, subjects):
        self.X = X
        self.y = y
        self.subjects = subjects

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        x = torch.from_numpy(self.X[index].T) 
        y = int(self.y[index])
        s = int(self.subjects[index])
        return x, y, s



class CNN1DBaseline(nn.Module):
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
            blocks.append(TemporalBlock(in_channels, channels, kernel_size, dilation, dropout))
            in_channels = channels
        self.tcn = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(channels, n_classes)

    def forward(self, x):
        x = self.tcn(x)
        x = self.pool(x).squeeze(-1)
        return self.classifier(x)



def build_conditions(window_size, n_features, sampling_rate):
    gaussian_sigmas = [0.10, 0.30, 0.50]
    temporal_ratios = [0.05, 0.10, 0.20]
    channel_counts = [1, 2, 5]

    conditions = [{
        "condition": "clean",
        "corruption_type": "clean",
        "severity": "clean",
        "parameter_value": 0.0,
        "human_value": "clean",
    }]

    for severity, sigma in zip(SEVERITY_NAMES, gaussian_sigmas):
        conditions.append({
            "condition": f"gaussian_{severity}",
            "corruption_type": "gaussian_noise",
            "severity": severity,
            "parameter_value": float(sigma),
            "human_value": f"sigma={sigma:g} train-SD",
        })

    lengths = [max(1, int(round(window_size * r))) for r in temporal_ratios]
    max_len = max(lengths)
    for severity, ratio, length in zip(SEVERITY_NAMES, temporal_ratios, lengths):
        conditions.append({
            "condition": f"temporal_dropout_{severity}",
            "corruption_type": "temporal_dropout",
            "severity": severity,
            "parameter_value": float(ratio),
            "drop_samples": int(length),
            "max_drop_samples": int(max_len),
            "human_value": f"{100*ratio:g}% = {length} samples = {length/sampling_rate:.2f}s",
        })

    for severity, count in zip(SEVERITY_NAMES, channel_counts):
        conditions.append({
            "condition": f"channel_dropout_{severity}",
            "corruption_type": "channel_dropout",
            "severity": severity,
            "parameter_value": int(count),
            "human_value": f"{count}/{n_features} channels",
        })

    return conditions


def condition_seed(base_seed, condition):
    offsets = {"clean": 0, "gaussian_noise": 100, "temporal_dropout": 200, "channel_dropout": 300}
    return int(base_seed) * 1000 + offsets[condition["corruption_type"]]


def apply_corruption(x, condition, generator):
    c_type = condition["corruption_type"]
    if c_type == "clean":
        return x

    if c_type == "gaussian_noise":
        sigma = float(condition["parameter_value"])
        noise = torch.randn(x.shape, generator=generator, device="cpu", dtype=x.dtype).to(x.device)
        return x + sigma * noise

    if c_type == "temporal_dropout":
        length = int(condition["drop_samples"])
        max_length = int(condition["max_drop_samples"])
        batch_size, _, n_steps = x.shape
        max_start = n_steps - max_length
        u = torch.rand((batch_size,), generator=generator, device="cpu").to(x.device)
        starts = torch.floor(u * (max_start + 1)).to(torch.long)
        time_idx = torch.arange(n_steps, device=x.device).unsqueeze(0)
        time_mask = (time_idx >= starts.unsqueeze(1)) & (time_idx < (starts + length).unsqueeze(1))
        return x.masked_fill(time_mask.unsqueeze(1), 0.0)

    if c_type == "channel_dropout":
        count = int(condition["parameter_value"])
        batch_size, n_features, _ = x.shape
        scores = torch.rand((batch_size, n_features), generator=generator, device="cpu").to(x.device)
        indices = torch.topk(scores, k=count, dim=1, largest=False).indices
        mask = torch.zeros((batch_size, n_features), dtype=torch.bool, device=x.device)
        mask.scatter_(1, indices, True)
        return x.masked_fill(mask.unsqueeze(-1), 0.0)

    raise ValueError(f"Ismeretlen perturbáció: {c_type}")


def metric_dict(y_true, y_pred, n_classes):
    labels = list(range(n_classes))
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "balanced_accuracy": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
    }



@torch.no_grad()
def evaluate_condition(model, loader, condition, cseed, device, n_classes):
    model.eval()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(cseed)

    all_true, all_pred, all_sub = [], [], []
    for X, y, subjects in loader:
        X = X.to(device)
        X_corrupt = apply_corruption(X, condition, gen)
        logits = model(X_corrupt)
        pred = torch.argmax(logits, dim=1)

        all_true.append(y.numpy())
        all_pred.append(pred.cpu().numpy())
        all_sub.append(subjects.numpy())

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    subjects = np.concatenate(all_sub)

    overall = metric_dict(y_true, y_pred, n_classes)
    per_sub = {}
    for s in sorted(np.unique(subjects).tolist()):
        mask = subjects == s
        per_sub[str(s)] = metric_dict(y_true[mask], y_pred[mask], n_classes)

    return overall, per_sub


def main():
    parser = argparse.ArgumentParser(description="MHEALTH Robustness Benchmark")
    parser.add_argument("--model-type", choices=["1dcnn", "tcn"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data", default="./processed_data/mhealth_processed.npz")
    parser.add_argument("--corruption-seed", type=int, default=2026)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")

    base_dir = Path(f"./results/mhealth_{args.model_type}_baseline/seed_{args.seed}")
    ckpt_path = base_dir / "best_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint nem található: {ckpt_path}")

    data = np.load(args.data)
    X_test, y_test, sub_test = data["X_test"], data["y_test"], data["subject_test"]
    n_features = X_test.shape[-1]
    window_size = X_test.shape[1]
    sampling_rate = int(data["sampling_rate"]) if "sampling_rate" in data.files else 50
    class_names = [str(x) for x in data["class_names"].tolist()]
    n_classes = len(class_names)
    data.close()

    test_loader = DataLoader(WindowDataset(X_test, y_test, sub_test), batch_size=128, shuffle=False)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if args.model_type == "1dcnn":
        model = CNN1DBaseline(n_features, n_classes, dropout=0.5)
    else:
        model = TCNBaseline(n_features, n_classes, channels=40, kernel_size=5, dropout=0.2, dilations=(1, 2, 4, 8, 16))

    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    conditions = build_conditions(window_size, n_features, sampling_rate)

    results = []
    print("=" * 80)
    print(f"MHEALTH ROBUSTNESS BENCHMARK | Modell: {args.model_type.upper()} | Seed: {args.seed}")
    print("=" * 80)
    print(f"{'Környezet':<26} | {'Macro-F1':<10} | {'Pontosság':<10} | {'Sub 9 F1':<10} | {'Sub 10 F1':<10}")
    print("-" * 80)

    for cond in conditions:
        cseed = condition_seed(args.corruption_seed, cond)
        overall, per_sub = evaluate_condition(model, test_loader, cond, cseed, device, n_classes)

        row = {
            "condition": cond["condition"],
            "corruption_type": cond["corruption_type"],
            "severity": cond["severity"],
            "macro_f1": overall["macro_f1"],
            "accuracy": overall["accuracy"],
            "sub_9_macro_f1": per_sub["9"]["macro_f1"],
            "sub_10_macro_f1": per_sub["10"]["macro_f1"],
        }
        results.append(row)
        print(f"{cond['condition']:<26} | {row['macro_f1']:<10.4f} | {row['accuracy']:<10.4f} | {row['sub_9_macro_f1']:<10.4f} | {row['sub_10_macro_f1']:<10.4f}")

    out_csv = base_dir / "robustness_benchmark.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("-" * 80)
    print(f"[KÉSZ] Eredmények mentve: {out_csv}\n")


if __name__ == "__main__":
    main()