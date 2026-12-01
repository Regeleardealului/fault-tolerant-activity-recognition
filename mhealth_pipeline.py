import json
import os
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path("./data/mhealth")
OUTPUT_DIR = Path("./processed_data")
OUTPUT_FILE = OUTPUT_DIR / "mhealth_processed.npz"

EXPECTED_SPLIT = {
    "train": [1, 2, 3, 4, 5, 7, 8],
    "val": [6],
    "test": [9, 10],
}

SAMPLING_RATE = 50  
WINDOW_SIZE = 256   
STEP_SIZE = 128

ACTIVITY_NAMES = [
    "Standing still",
    "Sitting and relaxing",
    "Lying down",
    "Walking",
    "Climbing stairs",
    "Waist bends forward",
    "Frontal elevation of arms",
    "Knees bending (crouching)",
    "Cycling",
    "Jogging",
    "Running",
    "Jump front & back",
]

MOTION_FEATURE_INDICES = list(range(0, 3)) + list(range(5, 23))

FEATURE_NAMES = [
    "chest_acc_x", "chest_acc_y", "chest_acc_z",
    "ankle_acc_x", "ankle_acc_y", "ankle_acc_z",
    "ankle_gyro_x", "ankle_gyro_y", "ankle_gyro_z",
    "ankle_mag_x", "ankle_mag_y", "ankle_mag_z",
    "arm_acc_x", "arm_acc_y", "arm_acc_z",
    "arm_gyro_x", "arm_gyro_y", "arm_gyro_z",
    "arm_mag_x", "arm_mag_y", "arm_mag_z",
]


def extract_windows_for_subject(raw_data, sub_id):
    labels = raw_data[:, -1].astype(int)
    features = raw_data[:, MOTION_FEATURE_INDICES].astype(np.float32)

    X_list, y_list, sub_list = [], [], []
    raw_samples_count = {act_id: 0 for act_id in range(1, 13)}
    windows_count = {act_id: 0 for act_id in range(1, 13)}

    for act_orig_id in range(1, 13):
        act_target_id = act_orig_id - 1

        mask = (labels == act_orig_id).astype(np.int32)
        diff = np.diff(np.pad(mask, (1, 1), "constant"))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]

        for s, e in zip(starts, ends):
            segment_len = e - s
            raw_samples_count[act_orig_id] += int(segment_len)

            if segment_len >= WINDOW_SIZE:
                for w_start in range(s, e - WINDOW_SIZE + 1, STEP_SIZE):
                    w_end = w_start + WINDOW_SIZE
                    window = features[w_start:w_end, :]

                    X_list.append(window)
                    y_list.append(act_target_id)
                    sub_list.append(sub_id)
                    windows_count[act_orig_id] += 1

    if not X_list:
        return (
            np.empty((0, WINDOW_SIZE, len(FEATURE_NAMES)), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            raw_samples_count,
            windows_count,
        )

    return (
        np.array(X_list, dtype=np.float32),
        np.array(y_list, dtype=np.int64),
        np.array(sub_list, dtype=np.int64),
        raw_samples_count,
        windows_count,
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("MHEALTH ADATELŐKÉSZÍTŐ ÉS AUDIT PIPELINE")
    print("=" * 80)

    split_data = {"train": [], "val": [], "test": []}
    subject_raw_samples = {}
    subject_windows = {}

    for sub_id in range(1, 11):
        fpath = DATA_DIR / f"mHealth_subject{sub_id}.log"
        if not fpath.exists():
            raise FileNotFoundError(f"Hiányzó fájl: {fpath}")

        raw = np.loadtxt(fpath)
        X_sub, y_sub, s_sub, raw_counts, win_counts = extract_windows_for_subject(raw, sub_id)

        subject_raw_samples[f"Sub_{sub_id}"] = raw_counts
        subject_windows[f"Sub_{sub_id}"] = win_counts

        target_split = None
        for s_name, subs in EXPECTED_SPLIT.items():
            if sub_id in subs:
                target_split = s_name
                break

        split_data[target_split].append((X_sub, y_sub, s_sub))
        print(f"Alany {sub_id:2d} -> {target_split.upper():<5} | Ablakok: {len(y_sub):4d}")

    df_raw = pd.DataFrame(subject_raw_samples)
    df_raw.index = [f"{i}: {ACTIVITY_NAMES[i-1]}" for i in df_raw.index]
    df_raw.to_csv(OUTPUT_DIR / "mhealth_raw_samples_by_subject_activity.csv")

    df_win = pd.DataFrame(subject_windows)
    df_win.index = [f"{i}: {ACTIVITY_NAMES[i-1]}" for i in df_win.index]
    df_win.to_csv(OUTPUT_DIR / "mhealth_windows_by_subject_activity.csv")

    df_presence = (df_win > 0).astype(int)
    df_presence.to_csv(OUTPUT_DIR / "mhealth_activity_presence_by_subject.csv")

    data_dict = {}
    for s_name in ["train", "val", "test"]:
        data_dict[f"X_{s_name}"] = np.concatenate([item[0] for item in split_data[s_name]], axis=0)
        data_dict[f"y_{s_name}"] = np.concatenate([item[1] for item in split_data[s_name]], axis=0)
        data_dict[f"subject_{s_name}"] = np.concatenate([item[2] for item in split_data[s_name]], axis=0)

    X_train_flat = data_dict["X_train"].reshape(-1, len(FEATURE_NAMES))
    means = X_train_flat.mean(axis=0, dtype=np.float64)
    stds = X_train_flat.std(axis=0, dtype=np.float64)
    stds[stds < 1e-6] = 1.0

    scaler_data = {
        "feature_names": FEATURE_NAMES,
        "means": means.tolist(),
        "stds": stds.tolist(),
        "fit_split": "train",
        "fit_subjects": EXPECTED_SPLIT["train"],
        "n_samples_fit": int(X_train_flat.shape[0]),
    }
    with open(OUTPUT_DIR / "mhealth_scaler.json", "w", encoding="utf-8") as f:
        json.dump(scaler_data, f, indent=2)

    for s_name in ["train", "val", "test"]:
        data_dict[f"X_{s_name}"] = ((data_dict[f"X_{s_name}"] - means) / stds).astype(np.float32)

    class_dist = {}
    for s_name in ["train", "val", "test"]:
        y = data_dict[f"y_{s_name}"]
        counts = {ACTIVITY_NAMES[i]: int(np.sum(y == i)) for i in range(len(ACTIVITY_NAMES))}
        class_dist[s_name] = {
            "total_windows": int(len(y)),
            "per_class_windows": counts,
        }
    with open(OUTPUT_DIR / "mhealth_class_distribution.json", "w", encoding="utf-8") as f:
        json.dump(class_dist, f, indent=2)

    split_meta = {
        "split": EXPECTED_SPLIT,
        "sampling_rate": SAMPLING_RATE,
        "window_size_samples": WINDOW_SIZE,
        "window_size_seconds": WINDOW_SIZE / SAMPLING_RATE,
        "step_size_samples": STEP_SIZE,
        "step_size_seconds": STEP_SIZE / SAMPLING_RATE,
        "train_windows": int(len(data_dict["y_train"])),
        "val_windows": int(len(data_dict["y_val"])),
        "test_windows": int(len(data_dict["y_test"])),
        "total_windows": int(len(data_dict["y_train"]) + len(data_dict["y_val"]) + len(data_dict["y_test"])),
    }
    with open(OUTPUT_DIR / "mhealth_split_metadata.json", "w", encoding="utf-8") as f:
        json.dump(split_meta, f, indent=2)

    config_info = {
        "dataset": "MHEALTH",
        "features": FEATURE_NAMES,
        "n_features": len(FEATURE_NAMES),
        "activities": ACTIVITY_NAMES,
        "n_classes": len(ACTIVITY_NAMES),
        "split": EXPECTED_SPLIT,
        "sampling_rate": SAMPLING_RATE,
        "window_size": WINDOW_SIZE,
        "stride": STEP_SIZE,
        "dropped_sensors": ["ECG_1", "ECG_2", "Null_Class_0"],
    }
    with open(OUTPUT_DIR / "mhealth_config.json", "w", encoding="utf-8") as f:
        json.dump(config_info, f, indent=2)

    audit_report = {
        "is_finite": bool(np.all([np.isfinite(data_dict[f"X_{s}"]).all() for s in ["train", "val", "test"]])),
        "all_classes_in_train": bool(len(np.unique(data_dict["y_train"])) == len(ACTIVITY_NAMES)),
        "all_classes_in_val": bool(len(np.unique(data_dict["y_val"])) == len(ACTIVITY_NAMES)),
        "all_classes_in_test": bool(len(np.unique(data_dict["y_test"])) == len(ACTIVITY_NAMES)),
        "feature_count_check": bool(data_dict["X_train"].shape[-1] == len(FEATURE_NAMES)),
        "train_shape": list(data_dict["X_train"].shape),
        "val_shape": list(data_dict["X_val"].shape),
        "test_shape": list(data_dict["X_test"].shape),
    }
    with open(OUTPUT_DIR / "mhealth_audit_report.json", "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2)

    np.savez_compressed(
        OUTPUT_FILE,
        X_train=data_dict["X_train"],
        y_train=data_dict["y_train"],
        subject_train=data_dict["subject_train"],
        X_val=data_dict["X_val"],
        y_val=data_dict["y_val"],
        subject_val=data_dict["subject_val"],
        X_test=data_dict["X_test"],
        y_test=data_dict["y_test"],
        subject_test=data_dict["subject_test"],
        feature_names=np.array(FEATURE_NAMES),
        class_names=np.array(ACTIVITY_NAMES),
        train_subjects_config=np.array(EXPECTED_SPLIT["train"]),
        val_subjects_config=np.array(EXPECTED_SPLIT["val"]),
        test_subjects_config=np.array(EXPECTED_SPLIT["test"]),
        sampling_rate=SAMPLING_RATE,
        window_size_samples=WINDOW_SIZE,
        step_size_samples=STEP_SIZE,
    )

    print("-" * 80)
    print("Mentett állományok a processed_data mappában:")
    print("  - mhealth_processed.npz")
    print("  - mhealth_raw_samples_by_subject_activity.csv")
    print("  - mhealth_windows_by_subject_activity.csv")
    print("  - mhealth_activity_presence_by_subject.csv")
    print("  - mhealth_scaler.json")
    print("  - mhealth_class_distribution.json")
    print("  - mhealth_split_metadata.json")
    print("  - mhealth_config.json")
    print("  - mhealth_audit_report.json")
    print("=" * 80)
    print("[SIKER] Preprocessing és audit befejezve!")


if __name__ == "__main__":
    main()