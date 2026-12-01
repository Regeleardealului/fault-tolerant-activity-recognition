import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path
import torch.nn.functional as F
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



class LightweightCrossChannelGate(nn.Module):
    """
    Pehelykönnyű megbízhatósági kapu:
    - 6 csatornaszintű leíróból lokális reprezentációt képez (hidden_dim=16)
    - Csatornák feletti átlagolással (pooling) egy globális kontextusvektort hoz létre
    - A lokális és a globális kontextust összefűzve határozza meg a csatorna megbízhatóságát
    - Paraméterszám: ~2,000 (az alap CNN kevesebb mint 2%-a)
    """
    def __init__(self, n_features, hidden=16):
        super().__init__()
        self.n_features = int(n_features)
        
        self.local_encoder = nn.Sequential(
            nn.Linear(6, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True)
        )
        
        self.global_transform = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True)
        )
        
        self.decision_head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1)
        )
        
        self.channel_bias = nn.Parameter(torch.zeros(n_features))
        
        nn.init.zeros_(self.decision_head[-1].weight)
        nn.init.constant_(self.decision_head[-1].bias, 3.5)

    def extract_rich_descriptors(self, x):
        mean_abs = x.abs().mean(dim=-1)
        std = x.std(dim=-1, unbiased=False)
        
        if x.shape[-1] > 1:
            diff = (x[:, :, 1:] - x[:, :, :-1]).abs().mean(dim=-1)
        else:
            diff = torch.zeros_like(mean_abs)
            
        zero_ratio = (x.abs() < 1e-7).float().mean(dim=-1)
        max_val = x.abs().max(dim=-1).values
        energy = (x ** 2).mean(dim=-1)
        
        return torch.stack([mean_abs, std, diff, zero_ratio, max_val, energy], dim=-1)

    def forward(self, x):
        B, F_dim, _ = x.shape
        
        desc = self.extract_rich_descriptors(x)
        local_repr = self.local_encoder(desc)
        
        global_summary = local_repr.mean(dim=1)
        global_ctx = self.global_transform(global_summary)
        
        global_ctx_expanded = global_ctx.unsqueeze(1).expand(-1, F_dim, -1)
        fused = torch.cat([local_repr, global_ctx_expanded], dim=-1)
        
        logits = self.decision_head(fused).squeeze(-1) + self.channel_bias.unsqueeze(0)
        return torch.sigmoid(logits)


class ReliabilityGatedCNN(nn.Module):
    def __init__(self, backbone, gate):
        super().__init__()
        self.backbone = backbone
        self.gate = gate

    def forward(self, x, return_weights=False):
        weights = self.gate(x)
        gated_x = x * weights.unsqueeze(-1)
        logits = self.backbone(gated_x)
        if return_weights:
            return logits, weights
        return logits



class WindowDataset(Dataset):
    def __init__(self, X, y, subjects):
        if X.ndim != 3:
            raise ValueError(f"X must be (N,T,F); got {X.shape}")
        self.X = X
        self.y = y
        self.subjects = subjects

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return (
            torch.from_numpy(self.X[index].T),
            int(self.y[index]),
            int(self.subjects[index]),
        )


def build_conditions(window_size, n_features, sampling_rate):
    gaussian_sigmas = [0.10, 0.30, 0.50]
    temporal_ratios = [0.05, 0.10, 0.20]
    channel_counts = [1, 4, 8]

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


def reliability_target_for_condition(x, condition, channel_mask=None):
    batch_size, n_features, _ = x.shape
    corruption_type = condition["corruption_type"]

    if corruption_type == "clean":
        return torch.ones((batch_size, n_features), device=x.device, dtype=x.dtype)

    if corruption_type == "gaussian_noise":
        sigma = float(condition["parameter_value"])
        value = 1.0 / (1.0 + 3.0 * (sigma ** 2))
        return torch.full((batch_size, n_features), value, device=x.device, dtype=x.dtype)

    if corruption_type == "temporal_dropout":
        ratio = float(condition["parameter_value"])
        return torch.full((batch_size, n_features), 1.0 - ratio, device=x.device, dtype=x.dtype)

    if corruption_type == "channel_dropout":
        if channel_mask is None:
            raise ValueError("channel_mask required")
        target = torch.ones((batch_size, n_features), device=x.device, dtype=x.dtype)
        target[channel_mask] = 0.0
        return target

    raise ValueError(corruption_type)


def apply_corruption(x, condition, generator, return_target=False):
    corruption_type = condition["corruption_type"]
    channel_mask = None

    if corruption_type == "clean":
        corrupted = x
    elif corruption_type == "gaussian_noise":
        sigma = float(condition["parameter_value"])
        noise = torch.randn(x.shape, generator=generator, device="cpu", dtype=x.dtype).to(x.device, non_blocking=True)
        corrupted = x + sigma * noise
    elif corruption_type == "temporal_dropout":
        length = int(condition["drop_samples"])
        max_length = int(condition["max_drop_samples"])
        batch_size, _, n_steps = x.shape
        max_start = n_steps - max_length
        u = torch.rand((batch_size,), generator=generator, device="cpu").to(x.device, non_blocking=True)
        starts = torch.floor(u * (max_start + 1)).to(torch.long)
        time_idx = torch.arange(n_steps, device=x.device).unsqueeze(0)
        time_mask = (time_idx >= starts.unsqueeze(1)) & (time_idx < (starts + length).unsqueeze(1))
        corrupted = x.masked_fill(time_mask.unsqueeze(1), 0.0)
    elif corruption_type == "channel_dropout":
        count = int(condition["parameter_value"])
        batch_size, n_features, _ = x.shape
        scores = torch.rand((batch_size, n_features), generator=generator, device="cpu").to(x.device, non_blocking=True)
        indices = torch.topk(scores, k=count, dim=1, largest=False).indices
        channel_mask = torch.zeros((batch_size, n_features), dtype=torch.bool, device=x.device)
        channel_mask.scatter_(1, indices, True)
        corrupted = x.masked_fill(channel_mask.unsqueeze(-1), 0.0)
    else:
        raise ValueError(corruption_type)

    if not return_target:
        return corrupted

    target = reliability_target_for_condition(corrupted, condition, channel_mask=channel_mask)
    return corrupted, target, channel_mask



def compute_balanced_reliability_loss(pred_weights, target_weights, channel_mask=None):
    """
    Ha van kiesett csatorna, a hibát 50-50%-ban számolja az épekre és a kiesettekre.
    Így a kevés sérült csatorna nem vész el a sok ép csatorna átlagában.
    """
    if channel_mask is not None and channel_mask.any():
        loss_dropped = F.mse_loss(pred_weights[channel_mask], target_weights[channel_mask])
        loss_intact = F.mse_loss(pred_weights[~channel_mask], target_weights[~channel_mask])
        return 0.5 * (loss_dropped + loss_intact)
    return F.mse_loss(pred_weights, target_weights)



def full_metric_dict(y_true, y_pred, n_classes):
    labels = list(range(n_classes))
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "balanced_accuracy": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
    }


def train_one_epoch(model, loader, optimizer, criterion, conditions, condition_rng, corruption_generator, clean_prob, aux_weight, device):
    model.backbone.eval()
    model.gate.train()

    total_loss, total_cls, total_aux, total_n, gate_sum = 0.0, 0.0, 0.0, 0, 0.0

    for X, y, _ in loader:
        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if condition_rng.random() < clean_prob:
            condition = conditions[0]
        else:
            c_type = condition_rng.choice(["gaussian_noise", "temporal_dropout", "channel_dropout"])
            candidates = [c for c in conditions if c["corruption_type"] == c_type]
            condition = condition_rng.choice(candidates)

        X_corrupt, reliability_target, channel_mask = apply_corruption(X, condition, corruption_generator, return_target=True)

        optimizer.zero_grad(set_to_none=True)
        logits, weights = model(X_corrupt, return_weights=True)

        cls_loss = criterion(logits, y)
        aux_loss = compute_balanced_reliability_loss(weights, reliability_target, channel_mask)
        
        loss = cls_loss + aux_weight * aux_loss

        loss.backward()
        optimizer.step()

        n = y.size(0)
        total_loss += float(loss.item()) * n
        total_cls += float(cls_loss.item()) * n
        total_aux += float(aux_loss.item()) * n
        gate_sum += float(weights.detach().mean().item()) * n
        total_n += n

    return {
        "loss": total_loss / max(total_n, 1),
        "classification_loss": total_cls / max(total_n, 1),
        "aux_reliability_loss": total_aux / max(total_n, 1),
        "mean_gate_weight": gate_sum / max(total_n, 1),
    }


@torch.inference_mode()
def evaluate_model(model, loader, condition, corruption_seed_value, device, n_classes, gated):
    model.eval()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(corruption_seed_value)

    all_true, all_pred, all_subjects = [], [], []
    gate_sum, gate_count = 0.0, 0
    dropped_sum, dropped_count = 0.0, 0
    intact_sum, intact_count = 0.0, 0

    for X, y, subjects in loader:
        X = X.to(device, non_blocking=True)
        X_corrupt, _, channel_mask = apply_corruption(X, condition, generator, return_target=True)

        if gated:
            logits, weights = model(X_corrupt, return_weights=True)
            gate_sum += float(weights.sum().item())
            gate_count += int(weights.numel())

            if channel_mask is not None:
                dropped = weights[channel_mask]
                intact = weights[~channel_mask]
                dropped_sum += float(dropped.sum().item())
                dropped_count += int(dropped.numel())
                intact_sum += float(intact.sum().item())
                intact_count += int(intact.numel())
        else:
            logits = model(X_corrupt)

        pred = torch.argmax(logits, dim=1)
        all_true.append(np.asarray(y, dtype=np.int64))
        all_pred.append(pred.cpu().numpy())
        all_subjects.append(np.asarray(subjects, dtype=np.int64))

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    subjects = np.concatenate(all_subjects)

    metrics = full_metric_dict(y_true, y_pred, n_classes)
    per_subject = {}
    for sub in sorted(np.unique(subjects).tolist()):
        mask = subjects == sub
        per_subject[str(sub)] = full_metric_dict(y_true[mask], y_pred[mask], n_classes)

    diagnostics = {
        "mean_gate_weight": "",
        "mean_dropped_channel_weight": "",
        "mean_intact_channel_weight": "",
        "dropped_minus_intact": "",
    }
    
    if gated and gate_count:
        diagnostics["mean_gate_weight"] = gate_sum / gate_count
        if dropped_count and intact_count:
            d_mean = dropped_sum / dropped_count
            i_mean = intact_sum / intact_count
            diagnostics["mean_dropped_channel_weight"] = d_mean
            diagnostics["mean_intact_channel_weight"] = i_mean
            diagnostics["dropped_minus_intact"] = d_mean - i_mean

    return metrics, per_subject, diagnostics


@torch.inference_mode()
def validation_selection_score(model, loader, conditions, base_corruption_seed, device):
    model.eval()
    scores = {}

    for condition in conditions:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(condition_seed(base_corruption_seed, condition))

        all_true, all_pred = [], []
        for X, y, _ in loader:
            X = X.to(device, non_blocking=True)
            X_corrupt = apply_corruption(X, condition, generator)
            logits = model(X_corrupt)
            pred = torch.argmax(logits, dim=1)
            all_true.append(np.asarray(y, dtype=np.int64))
            all_pred.append(pred.cpu().numpy())

        y_true = np.concatenate(all_true)
        y_pred = np.concatenate(all_pred)
        
        labels = sorted(np.unique(y_true).tolist())
        scores[condition["condition"]] = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))

    return float(np.mean(list(scores.values()))), scores


def save_csv(rows, path):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)



def parse_args():
    parser = argparse.ArgumentParser(description="PAMAP2 Controlled Lightweight Reliability Gate")
    parser.add_argument("--data", default="./processed_data/pamap2_processed.npz")
    parser.add_argument("--cnn-dir", default="./results/pamap2_1dcnn_baseline")
    parser.add_argument("--output-dir", default="./results/pamap2_advanced_reliability_gate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--gate-hidden", type=int, default=16)
    parser.add_argument("--gate-lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--aux-weight", type=float, default=0.50)
    parser.add_argument("--clean-prob", type=float, default=0.20)
    parser.add_argument("--corruption-seed", type=int, default=2026)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    return parser.parse_args()


def select_device(requested):
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA lett kérve, de nem érhető el.")
        return torch.device("cuda")
    if requested == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS nem érhető el.")
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = select_device(args.device)

    data = np.load(args.data)
    feature_names = [str(x) for x in data["feature_names"].tolist()]
    class_names = [str(x) for x in data["class_names"].tolist()]
    n_features, n_classes = len(feature_names), len(class_names)
    window_size = int(data["X_train"].shape[1])
    sampling_rate = int(data["sampling_rate"]) if "sampling_rate" in data.files else 100

    actual_split = {
        "train": [int(x) for x in data["train_subjects_config"].tolist()],
        "val": [int(x) for x in data["val_subjects_config"].tolist()],
        "test": [int(x) for x in data["test_subjects_config"].tolist()],
    }

    # Explicit split-ellenőrzés a reprodukálhatóságért
    if actual_split != EXPECTED_SPLIT:
        raise ValueError(
            f"Eltérés az alanyfelosztásban!\nVárt: {EXPECTED_SPLIT}\nKapott: {actual_split}"
        )

    conditions = build_conditions(window_size, n_features, sampling_rate)

    train_loader = DataLoader(
        WindowDataset(data["X_train"], data["y_train"], data["subject_train"]),
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        WindowDataset(data["X_val"], data["y_val"], data["subject_val"]),
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=(device.type == "cuda")
    )
    test_loader = DataLoader(
        WindowDataset(data["X_test"], data["y_test"], data["subject_test"]),
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=(device.type == "cuda")
    )

    ckpt_path = Path(args.cnn_dir) / f"seed_{args.seed}" / "best_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Baseline nem található: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    baseline = CNN1DBaseline(n_features, n_classes, dropout=0.5)
    baseline.load_state_dict(checkpoint["model_state_dict"], strict=True)
    baseline.to(device)

    # A teljes gerinchálózatot lefagyasztva (requires_grad = False)
    for p in baseline.parameters():
        p.requires_grad = False

    # Pehelykönnyű kapu
    gate = LightweightCrossChannelGate(n_features, hidden=args.gate_hidden).to(device)
    gated_model = ReliabilityGatedCNN(baseline, gate).to(device)

    # Kizárólag a kapu kap gradienst
    optimizer = torch.optim.Adam(
        gated_model.gate.parameters(),
        lr=args.gate_lr,
        weight_decay=args.weight_decay
    )

    criterion = nn.CrossEntropyLoss()

    output_dir = Path(args.output_dir) / f"seed_{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    gate_params = sum(p.numel() for p in gate.parameters())
    backbone_params = sum(p.numel() for p in baseline.parameters())

    config = {
        "experiment": "controlled_lightweight_cross_channel_gate_1dcnn",
        "seed": args.seed,
        "baseline_checkpoint": str(ckpt_path),
        "subject_split": actual_split,
        "feature_names": feature_names,
        "class_names": class_names,
        "backbone_parameters": backbone_params,
        "gate_parameters": gate_params,
        "gate": {
            "descriptors": [
                "mean_abs", "std", "mean_abs_first_difference",
                "exact_zero_fraction", "max_val", "energy"
            ],
            "architecture": "Local Encoder (16) + Channel Pooling Global Context (16) + Decision Head",
            "hidden_dim": args.gate_hidden,
        },
        "fine_tuning": {
            "trainable": ["reliability gate only"],
            "frozen": ["entire 1D-CNN baseline backbone including all conv and linear layers"],
            "gate_lr": args.gate_lr,
            "weight_decay": args.weight_decay,
        },
        "loss": {
            "classification": "CrossEntropyLoss",
            "auxiliary": "Balanced MSELoss (50% dropped, 50% intact channels)",
            "aux_weight": args.aux_weight,
            "sparsity_weight": 0.0,
        },
        "training_corruptions": {
            "clean_probability": args.clean_prob,
            "gaussian_sigma": [0.10, 0.30, 0.50],
            "temporal_dropout_ratio": [0.05, 0.10, 0.20],
            "channel_dropout_count": [1, 4, 8],
        },
        "device": str(device),
    }
    with open(output_dir / "gate_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print("=" * 76)
    print("PAMAP2 CONTROLLED LIGHTWEIGHT RELIABILITY GATE — 1D-CNN")
    print("=" * 76)
    print(f"Eszköz (Device): {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Baseline modell: {ckpt_path} ({backbone_params:,} paraméter - FROZEN)")
    print(f"Kapu mérete: {gate_params:,} paraméter (arány: {gate_params/backbone_params*100:.2f}%)")

    condition_rng = random.Random(args.seed + 100_000)
    corruption_generator = torch.Generator(device="cpu")
    corruption_generator.manual_seed(args.seed + 200_000)

    best_score, best_epoch, no_improve = -np.inf, 0, 0
    history = []
    best_path = output_dir / "best_gated_model.pt"
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_stats = train_one_epoch(
            gated_model, train_loader, optimizer, criterion,
            conditions, condition_rng, corruption_generator, args.clean_prob, args.aux_weight, device
        )
        val_score, val_scores = validation_selection_score(
            gated_model, val_loader, conditions, args.corruption_seed, device
        )

        improved = val_score > best_score + 1e-4
        if improved:
            best_score, best_epoch, no_improve = val_score, epoch, 0
            torch.save({
                "gate_state_dict": gated_model.gate.state_dict(),
                "best_val_score": best_score,
            }, best_path)
        else:
            no_improve += 1

        history.append({
            "epoch": epoch,
            "train_loss": train_stats["loss"],
            "train_classification_loss": train_stats["classification_loss"],
            "train_aux_reliability_loss": train_stats["aux_reliability_loss"],
            "train_mean_gate_weight": train_stats["mean_gate_weight"],
            "val_robust_macro_f1": val_score,
            "val_clean_macro_f1": val_scores["clean"],
            "val_channel_drop_high_f1": val_scores["channel_dropout_high"]
        })

        print(f"Epoch {epoch:02d} | loss={train_stats['loss']:.4f} | val robust-F1={val_score:.4f} | clean={val_scores['clean']:.4f} | C-high={val_scores['channel_dropout_high']:.4f} | {time.time()-t0:.1f}s" + (" *BEST*" if improved else ""))

        if no_improve >= args.patience:
            print(f"[EARLY STOPPING] {args.patience} epoch óta nem javult.")
            break

    training_duration = time.time() - start_time
    save_csv(history, output_dir / "training_history.csv")

    best = torch.load(best_path, map_location="cpu", weights_only=False)
    gated_model.gate.load_state_dict(best["gate_state_dict"])
    gated_model.to(device).eval()

    untouched_baseline = CNN1DBaseline(n_features, n_classes, dropout=0.5).to(device)
    untouched_baseline.load_state_dict(checkpoint["model_state_dict"])
    untouched_baseline.eval()

    comparison_rows, diag_rows = [], []
    detailed_metrics = {}
    print("\n" + "=" * 76)
    print("VÉGLEGES TESZTELÉSI ÖSSZEHASONLÍTÁS (FROZEN BASELINE vs. LIGHTWEIGHT GATED)")
    print("=" * 76)

    for condition in conditions:
        cseed = condition_seed(args.corruption_seed, condition)
        base_m, base_sub, _ = evaluate_model(untouched_baseline, test_loader, condition, cseed, device, n_classes, gated=False)
        gate_m, gate_sub, gate_diag = evaluate_model(gated_model, test_loader, condition, cseed, device, n_classes, gated=True)

        row = {
            "condition": condition["condition"],
            "baseline_macro_f1": base_m["macro_f1"],
            "gated_macro_f1": gate_m["macro_f1"],
            "delta_macro_f1": gate_m["macro_f1"] - base_m["macro_f1"],
            "baseline_accuracy": base_m["accuracy"],
            "gated_accuracy": gate_m["accuracy"],
            "baseline_105_f1": base_sub["105"]["macro_f1"],
            "gated_105_f1": gate_sub["105"]["macro_f1"],
            "baseline_108_f1": base_sub["108"]["macro_f1"],
            "gated_108_f1": gate_sub["108"]["macro_f1"],
        }
        comparison_rows.append(row)
        diag_rows.append({"condition": condition["condition"], **gate_diag})

        detailed_metrics[condition["condition"]] = {
            "condition": condition,
            "baseline": {
                "test": base_m,
                "per_subject": base_sub,
            },
            "gated": {
                "test": gate_m,
                "per_subject": gate_sub,
                "gate_diagnostics": gate_diag,
            },
        }

        diag_str = ""
        if gate_diag.get("mean_dropped_channel_weight") != "":
            diag_str = f" | Dropped_W={gate_diag['mean_dropped_channel_weight']:.3f}, Intact_W={gate_diag['mean_intact_channel_weight']:.3f}"

        print(f"{row['condition']:<24} | baseline={row['baseline_macro_f1']:.4f} | gated={row['gated_macro_f1']:.4f} | delta={row['delta_macro_f1']:+.4f}{diag_str}")

    save_csv(comparison_rows, output_dir / "test_comparison.csv")
    save_csv(diag_rows, output_dir / "gate_diagnostics.csv")

    final_summary = {
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_validation_robustness_macro_f1": best_score,
        "training_seconds": training_duration,
        "conditions": detailed_metrics,
    }
    with open(output_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_summary, f, indent=2, ensure_ascii=False)

    print(f"\n[SIKER] Eredmények mentve a mappába: {output_dir}")


if __name__ == "__main__":
    main()