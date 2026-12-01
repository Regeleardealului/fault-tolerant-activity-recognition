import csv
from pathlib import Path
import numpy as np

SEEDS = [42, 43, 44, 45]
BASE_DIR = Path("./results/mhealth_advanced_reliability_gate")


def mean_sd_str(values):
    arr = np.array(values, dtype=float)
    if len(arr) == 0:
        return ""
    if len(arr) == 1:
        return f"{arr.mean():.4f} ± 0.0000"
    return f"{arr.mean():.4f} ± {arr.std(ddof=1):.4f}"


def main():
    condition_data = {}

    for seed in SEEDS:
        seed_dir = BASE_DIR / f"seed_{seed}"
        comp_csv = seed_dir / "test_comparison.csv"
        diag_csv = seed_dir / "gate_diagnostics.csv"

        if not comp_csv.exists() or not diag_csv.exists():
            print(f"[HIBA] Hiányzó fájlok a seed={seed} mappában: {seed_dir}")
            return

        with open(comp_csv, "r", encoding="utf-8") as f:
            comp_rows = list(csv.DictReader(f))

        with open(diag_csv, "r", encoding="utf-8") as f:
            diag_rows = {row["condition"]: row for row in csv.DictReader(f)}

        for r in comp_rows:
            c = r["condition"]
            if c not in condition_data:
                condition_data[c] = {
                    "baseline_f1": [],
                    "gated_f1": [],
                    "delta_f1": [],
                    "dropped_w": [],
                    "intact_w": [],
                }

            condition_data[c]["baseline_f1"].append(float(r["baseline_macro_f1"]))
            condition_data[c]["gated_f1"].append(float(r["gated_macro_f1"]))
            condition_data[c]["delta_f1"].append(float(r["delta_macro_f1"]))

            diag = diag_rows.get(c, {})
            if diag.get("mean_dropped_channel_weight"):
                condition_data[c]["dropped_w"].append(float(diag["mean_dropped_channel_weight"]))
            if diag.get("mean_intact_channel_weight"):
                condition_data[c]["intact_w"].append(float(diag["mean_intact_channel_weight"]))

    out_csv = BASE_DIR / "final_aggregated_summary.csv"
    summary_rows = []

    print("\n" + "=" * 105)
    print(f"MHEALTH RELIABILITY GATE ÖSSZESÍTETT EREDMÉNYEK ({len(SEEDS)} SEED ÁTLAGA ± SZÓRÁSA)")
    print("=" * 105)
    print(f"{'Környezet':<26} | {'Baseline Macro-F1':<17} | {'Gated Macro-F1':<17} | {'Delta F1':<17} | {'Dropped Weight':<17} | {'Intact Weight':<17}")
    print("-" * 105)

    for cond, d in condition_data.items():
        base_str = mean_sd_str(d["baseline_f1"])
        gate_str = mean_sd_str(d["gated_f1"])
        delta_str = mean_sd_str(d["delta_f1"])
        dropped_str = mean_sd_str(d["dropped_w"])
        intact_str = mean_sd_str(d["intact_w"])

        row_dict = {
            "condition": cond,
            "baseline_f1_mean_sd": base_str,
            "gated_f1_mean_sd": gate_str,
            "delta_f1_mean_sd": delta_str,
            "dropped_weight_mean_sd": dropped_str,
            "intact_weight_mean_sd": intact_str,
        }
        summary_rows.append(row_dict)

        disp_drop = dropped_str if dropped_str else "—"
        disp_intact = intact_str if intact_str else "—"
        print(f"{cond:<26} | {base_str:<17} | {gate_str:<17} | {delta_str:<17} | {disp_drop:<17} | {disp_intact:<17}")

    fieldnames = [
        "condition",
        "baseline_f1_mean_sd",
        "gated_f1_mean_sd",
        "delta_f1_mean_sd",
        "dropped_weight_mean_sd",
        "intact_weight_mean_sd",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print("-" * 105)
    print(f"[KÉSZ] Összesített állomány elmentve: {out_csv}\n")


if __name__ == "__main__":
    main()