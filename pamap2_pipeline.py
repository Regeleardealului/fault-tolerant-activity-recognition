import argparse
import json
import os
import urllib.request
import zipfile
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


CONFIG = {
    "data_dir": "./data/pamap2",
    "raw_dir": "./data/pamap2/PAMAP2_Dataset/Protocol",
    "output_dir": "./processed_data",
    "url": "https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip",
    "sampling_rate": 100,
    "window_size_sec": 5.12,
    "hop_size_sec": 1.0,
    "train_subjects": [101, 102, 103, 104, 107],
    "val_subjects": [106],
    "test_subjects": [105, 108],
    "target_activities": {
        1: "lying",
        2: "sitting",
        3: "standing",
        4: "walking",
        5: "running",
        6: "cycling",
        7: "Nordic walking",
        12: "ascending stairs",
        13: "descending stairs",
        16: "vacuum cleaning",
        17: "ironing",
        24: "rope jumping",
    },
}

EXPECTED_RAW_COLUMNS = 54
ALL_SUBJECTS = sorted(
    set(CONFIG["train_subjects"] + CONFIG["val_subjects"] + CONFIG["test_subjects"])
)

FEATURE_COLS = [2] + list(range(4, 16)) + list(range(21, 33)) + list(range(38, 50))
FEATURE_NAMES = [
    "HR",
    "hand_acc16_x",
    "hand_acc16_y",
    "hand_acc16_z",
    "hand_acc6_x",
    "hand_acc6_y",
    "hand_acc6_z",
    "hand_gyro_x",
    "hand_gyro_y",
    "hand_gyro_z",
    "hand_mag_x",
    "hand_mag_y",
    "hand_mag_z",
    "chest_acc16_x",
    "chest_acc16_y",
    "chest_acc16_z",
    "chest_acc6_x",
    "chest_acc6_y",
    "chest_acc6_z",
    "chest_gyro_x",
    "chest_gyro_y",
    "chest_gyro_z",
    "chest_mag_x",
    "chest_mag_y",
    "chest_mag_z",
    "ankle_acc16_x",
    "ankle_acc16_y",
    "ankle_acc16_z",
    "ankle_acc6_x",
    "ankle_acc6_y",
    "ankle_acc6_z",
    "ankle_gyro_x",
    "ankle_gyro_y",
    "ankle_gyro_z",
    "ankle_mag_x",
    "ankle_mag_y",
    "ankle_mag_z",
]

ACTIVITY_TO_CLASS = {
    1: 0,
    2: 1,
    3: 2,
    4: 3,
    5: 4,
    6: 5,
    7: 6,
    12: 7,
    13: 8,
    16: 9,
    17: 10,
    24: 11,
}
CLASS_NAMES = [
    CONFIG["target_activities"][activity_id]
    for activity_id, class_id in sorted(ACTIVITY_TO_CLASS.items(), key=lambda item: item[1])
]

assert len(FEATURE_COLS) == len(FEATURE_NAMES), (
    "A FEATURE_COLS és FEATURE_NAMES elemszámának meg kell egyeznie."
)
assert set(ACTIVITY_TO_CLASS) == set(CONFIG["target_activities"]), (
    "Az ACTIVITY_TO_CLASS és target_activities aktivitás-ID készlete eltér."
)


def download_and_extract():
    os.makedirs(CONFIG["data_dir"], exist_ok=True)
    zip_path = os.path.join(CONFIG["data_dir"], "pamap2.zip")

    if not os.path.exists(CONFIG["raw_dir"]):
        print("[INFO] PAMAP2 adathalmaz letöltése folyamatban...")
        urllib.request.urlretrieve(CONFIG["url"], zip_path)
        print("[INFO] Letöltés kész! Kicsomagolás...")
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(CONFIG["data_dir"])

        nested_zip = os.path.join(CONFIG["data_dir"], "PAMAP2_Dataset.zip")
        if os.path.exists(nested_zip):
            with zipfile.ZipFile(nested_zip, "r") as zip_ref:
                zip_ref.extractall(CONFIG["data_dir"])
        print("[INFO] Kicsomagolás sikeres!")
    else:
        print("[INFO] A PAMAP2 adatfájlok már jelen vannak local-ban.")


def _subject_file_path(subject_id):
    return os.path.join(CONFIG["raw_dir"], f"subject{subject_id}.dat")


def read_subject_file(subject_id):
    file_path = _subject_file_path(subject_id)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Nem található PAMAP2 fájl: {file_path}")

    df = pd.read_csv(file_path, sep=r"\s+", header=None)
    if df.empty:
        raise ValueError(f"A subject{subject_id}.dat fájl üres.")
    if df.shape[1] != EXPECTED_RAW_COLUMNS:
        raise ValueError(
            f"A subject{subject_id}.dat {df.shape[1]} oszlopot tartalmaz, "
            f"de {EXPECTED_RAW_COLUMNS} volt várható."
        )
    return df


def run_data_audit():
    print("\n" + "=" * 50)
    print("                ADATAUDIT JELENTÉS                ")
    print("=" * 50)

    audit_results = {
        "subjects": [],
        "total_samples_per_subject": {},
        "missing_values_per_col": {},
        "activity_distribution": {},
        "excluded_data_summary": [],
        "subject_split": {
            "train_subjects": list(CONFIG["train_subjects"]),
            "val_subjects": list(CONFIG["val_subjects"]),
            "test_subjects": list(CONFIG["test_subjects"]),
        },
    }

    all_data_list = []

    for sub in ALL_SUBJECTS:
        file_path = _subject_file_path(sub)
        if not os.path.exists(file_path):
            print(f"[FIGY] {file_path} nem található!")
            continue

        df = read_subject_file(sub)
        audit_results["subjects"].append(sub)
        total_rows = len(df)
        audit_results["total_samples_per_subject"][f"subject_{sub}"] = total_rows

        act_counts = df[1].value_counts().to_dict()
        audit_results["activity_distribution"][f"subject_{sub}"] = {
            CONFIG["target_activities"].get(int(k), f"Other/Transient({int(k)})"): int(v)
            for k, v in act_counts.items()
        }

        all_data_list.append(df)

    if not all_data_list:
        raise FileNotFoundError(
            f"Egyetlen PAMAP2 subject fájl sem található itt: {CONFIG['raw_dir']}"
        )

    full_df = pd.concat(all_data_list, ignore_index=True)

    missing = full_df[FEATURE_COLS].isna().sum()
    audit_results["missing_values_per_col"] = {
        FEATURE_NAMES[i]: int(missing.iloc[i]) for i in range(len(FEATURE_COLS))
    }

    audit_results["excluded_data_summary"] = [
        "1. Aktivitás ID = 0 (transient / átmeneti adatok) nem kerülnek be a tanítási ablakokba; a nyers idősorban megmaradnak az időbeli folytonosság megőrzéséhez.",
        "2. Nem protokoll aktivitások nem kerülnek be a tanítási ablakokba.",
        "3. Hiányzó értékek: interpoláció kizárólag folytonos, azonos nyers aktivitás-ID-jű szakaszon belül történik; nincs aktivitáshatáron átívelő imputáció.",
        "4. Ha egy célaktivitás-szakaszban az imputáció után is marad NaN/Inf, az ilyen mintát tartalmazó ablak kimarad.",
    ]

    print(f"Vizsgált alanyok száma: {len(audit_results['subjects'])}")
    print("\nMintaszám alanyonként:")
    for k, v in audit_results["total_samples_per_subject"].items():
        print(f"  - {k}: {v} sor ({v / 100 / 60:.2f} perc)")

    print("\nHiányzó értékek csatornánként (TOP 5 legmagasabb):")
    sorted_missing = sorted(
        audit_results["missing_values_per_col"].items(),
        key=lambda x: x[1],
        reverse=True,
    )[:5]
    for col, count in sorted_missing:
        print(f"  - {col}: {count} hiányzó érték")

    print("\nKizárási szempontok:")
    for ex in audit_results["excluded_data_summary"]:
        print(f"  - {ex}")

    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    with open(
            os.path.join(CONFIG["output_dir"], "audit_report.json"),
            "w",
            encoding="utf-8",
    ) as f:
        json.dump(audit_results, f, indent=4, ensure_ascii=False)

    print(f"\n[INFO] Audit jelentés elmentve: {CONFIG['output_dir']}/audit_report.json")
    return full_df


def interpolate_within_activity_segments(features, raw_activity_ids):
    """Imputálás kizárólag folytonos, azonos nyers aktivitás-ID-jű szakaszokon belül."""
    result = features.copy()
    activity_ids = np.asarray(raw_activity_ids)

    segment_start = 0
    n_samples = len(result)
    while segment_start < n_samples:
        activity_id = activity_ids[segment_start]
        segment_end = segment_start + 1
        while segment_end < n_samples and activity_ids[segment_end] == activity_id:
            segment_end += 1

        segment = result.iloc[segment_start:segment_end].copy()
        segment = segment.interpolate(method="linear", limit_direction="both")
        segment = segment.bfill().ffill()
        result.iloc[segment_start:segment_end] = segment
        segment_start = segment_end

    return result


def load_and_preprocess_subject(subject_id):
    df = read_subject_file(subject_id)

    raw_activity_ids = df[1].astype(int).to_numpy()
    labels = np.fromiter(
        (ACTIVITY_TO_CLASS.get(int(activity_id), -1) for activity_id in raw_activity_ids),
        dtype=np.int16,
        count=len(raw_activity_ids),
    )

    if not np.any(labels >= 0):
        return None, None

    features = df[FEATURE_COLS].copy()
    features = interpolate_within_activity_segments(features, raw_activity_ids)

    return features.to_numpy(dtype=np.float32), labels


def create_windows(data, labels, window_size, step_size):
    """
    Sliding Window szegmentálás folytonos aktivitásszakaszokon belül.
    Egy ablak sem keresztezhet aktivitáshatárt vagy transient/nem célaktivitási
    szakaszt. A léptetés minden új folytonos célaktivitási szakasz elején újraindul.
    NaN/Inf értéket tartalmazó ablak nem kerül be a kimenetbe.
    """
    X_windows = []
    y_windows = []

    n_samples = len(data)
    finite_rows = np.isfinite(data).all(axis=1)
    invalid_prefix = np.concatenate(([0], np.cumsum(~finite_rows, dtype=np.int64)))
    segment_start = 0

    while segment_start < n_samples:
        label = labels[segment_start]
        segment_end = segment_start + 1

        while segment_end < n_samples and labels[segment_end] == label:
            segment_end += 1

        if label >= 0 and segment_end - segment_start >= window_size:
            for start in range(segment_start, segment_end - window_size + 1, step_size):
                end = start + window_size
                invalid_count = invalid_prefix[end] - invalid_prefix[start]
                if invalid_count == 0:
                    X_windows.append(data[start:end])
                    y_windows.append(label)

        segment_start = segment_end

    if not X_windows:
        return (
            np.empty((0, window_size, data.shape[1]), dtype=np.float32),
            np.empty((0,), dtype=np.int16),
        )

    return np.asarray(X_windows, dtype=np.float32), np.asarray(y_windows, dtype=np.int16)


def fit_scaler_on_unique_training_samples(train_subjects):
    """
    StandardScaler illesztése az eredeti, egyedi train mintákra.

    Így az átfedő sliding window-k nem súlyozzák többször ugyanazokat a mintákat.
    Csak célaktivitás-sorok és kizárólag a rögzített train alanyok vesznek részt benne.
    """
    scaler = StandardScaler()
    fitted_rows = 0

    for sub in train_subjects:
        data, labels = load_and_preprocess_subject(sub)
        if data is None:
            continue

        target_rows = data[labels >= 0]
        finite_mask = np.isfinite(target_rows).all(axis=1)
        usable_rows = target_rows[finite_mask]

        if len(usable_rows) == 0:
            print(f"[FIGY] subject {sub}: nincs használható sor a scalerhez.")
            continue

        scaler.partial_fit(usable_rows)
        fitted_rows += len(usable_rows)

        skipped = len(target_rows) - len(usable_rows)
        if skipped:
            print(
                f"[FIGY] subject {sub}: {skipped} célaktivitás-sor "
                "kimaradt a scalerből megmaradt NaN/Inf miatt."
            )

    if fitted_rows == 0:
        raise ValueError("A StandardScaler illesztéséhez nem volt használható train minta.")

    print(f"[INFO] Scaler illesztve {fitted_rows:,} egyedi train mintára.")
    return scaler


def _class_distribution(y):
    """Osztályeloszlás abszolút és százalékos gyakorisággal."""
    y = np.asarray(y)
    total = int(len(y))
    counts = np.bincount(y.astype(np.int64), minlength=len(CLASS_NAMES))

    distribution = {}
    for class_id, class_name in enumerate(CLASS_NAMES):
        count = int(counts[class_id])
        distribution[class_name] = {
            "class_id": class_id,
            "count": count,
            "percent": (100.0 * count / total) if total else 0.0,
        }
    return distribution


def _report_class_distribution(y, split_name):
    distribution = _class_distribution(y)
    print(f"\nOsztályeloszlás — {split_name}:")
    missing = []
    for class_name, stats in distribution.items():
        print(
            f"  - {stats['class_id']:2d} | {class_name:<18}: "
            f"{stats['count']:5d} ablak ({stats['percent']:6.2f}%)"
        )
        if stats["count"] == 0:
            missing.append(class_name)

    if missing:
        print(
            f"[FIGY] {split_name}: hiányzó osztály(ok): "
            + ", ".join(missing)
        )
    return distribution


def get_dataset_for_subjects(subject_list, scaler, window_size, step_size):
    X_list, y_list, subject_id_list = [], [], []

    for sub in subject_list:
        data, labels = load_and_preprocess_subject(sub)
        if data is None:
            print(f"[FIGY] subject {sub}: nincs célaktivitás.")
            continue

        X_win, y_win = create_windows(data, labels, window_size, step_size)
        if len(X_win) == 0:
            print(f"[FIGY] subject {sub}: nem keletkezett érvényes ablak.")
            continue

        n_windows, n_steps, n_features = X_win.shape
        X_scaled = scaler.transform(X_win.reshape(-1, n_features))
        X_scaled = X_scaled.reshape(n_windows, n_steps, n_features).astype(np.float32, copy=False)

        X_list.append(X_scaled)
        y_list.append(y_win.astype(np.int16, copy=False))
        subject_id_list.append(np.full(len(X_win), sub, dtype=np.int16))

    if not X_list:
        raise ValueError(
            f"Nem keletkezett egyetlen érvényes ablak sem ezekhez az alanyokhoz: {subject_list}"
        )

    return (
        np.concatenate(X_list, axis=0),
        np.concatenate(y_list, axis=0),
        np.concatenate(subject_id_list, axis=0),
    )


def _serialize_n_samples_seen(value):
    array = np.asarray(value)
    if array.ndim == 0:
        return int(array)
    return array.astype(np.int64).tolist()


def save_scaler_metadata(scaler, output_dir, train_subjects):
    metadata = {
        "feature_names": FEATURE_NAMES,
        "fitted_on": "unique finite target-activity rows from training subjects only",
        "train_subjects": list(train_subjects),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "var": scaler.var_.tolist(),
        "n_samples_seen": _serialize_n_samples_seen(scaler.n_samples_seen_),
    }
    with open(os.path.join(output_dir, "scaler.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)


def process_subject_split(train_subjects, val_subjects, test_subjects, output_dir, split_name):
    train_subjects = list(train_subjects)
    val_subjects = list(val_subjects)
    test_subjects = list(test_subjects)

    split_sets = [set(train_subjects), set(val_subjects), set(test_subjects)]
    if split_sets[0] & split_sets[1] or split_sets[0] & split_sets[2] or split_sets[1] & split_sets[2]:
        raise ValueError("A train/validation/test subject listák nem lehetnek átfedők.")

    os.makedirs(output_dir, exist_ok=True)

    window_size = int(round(CONFIG["window_size_sec"] * CONFIG["sampling_rate"]))
    step_size = int(round(CONFIG["hop_size_sec"] * CONFIG["sampling_rate"]))
    if window_size <= 0 or step_size <= 0:
        raise ValueError("A window_size és step_size értékeknek pozitívnak kell lenniük.")

    print(f"\n[INFO] Split feldolgozása: {split_name}")
    print(f"  - Train subjects: {train_subjects}")
    print(f"  - Val subjects:   {val_subjects}")
    print(f"  - Test subjects:  {test_subjects}")

    print("[INFO] Normalizáló illesztése egyedi train mintákra...")
    scaler = fit_scaler_on_unique_training_samples(train_subjects)

    print("[INFO] Ablakok létrehozása és standardizálása...")
    X_train, y_train, subject_train = get_dataset_for_subjects(
        train_subjects, scaler, window_size, step_size
    )
    X_val, y_val, subject_val = get_dataset_for_subjects(
        val_subjects, scaler, window_size, step_size
    )
    X_test, y_test, subject_test = get_dataset_for_subjects(
        test_subjects, scaler, window_size, step_size
    )

    class_distributions = {}
    for X, y, subjects, name in [
        (X_train, y_train, subject_train, "train"),
        (X_val, y_val, subject_val, "validation"),
        (X_test, y_test, subject_test, "test"),
    ]:
        assert X.dtype == np.float32
        assert X.shape[-1] == len(FEATURE_NAMES)
        assert len(subjects) == len(y) == len(X)
        assert np.isfinite(X).all(), f"A {name} adatok NaN vagy Inf értéket tartalmaznak."
        class_distributions[name] = _report_class_distribution(y, name)

    output_path = os.path.join(output_dir, "pamap2_processed.npz")
    np.savez_compressed(
        output_path,
        X_train=X_train,
        y_train=y_train,
        subject_train=subject_train,
        X_val=X_val,
        y_val=y_val,
        subject_val=subject_val,
        X_test=X_test,
        y_test=y_test,
        subject_test=subject_test,
        feature_names=np.asarray(FEATURE_NAMES),
        class_names=np.asarray(CLASS_NAMES),
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_,
        scaler_var=scaler.var_,
        scaler_n_samples_seen=np.asarray(scaler.n_samples_seen_),
        train_subjects_config=np.asarray(train_subjects, dtype=np.int16),
        val_subjects_config=np.asarray(val_subjects, dtype=np.int16),
        test_subjects_config=np.asarray(test_subjects, dtype=np.int16),
        sampling_rate=np.asarray(CONFIG["sampling_rate"]),
        window_size_samples=np.asarray(window_size),
        step_size_samples=np.asarray(step_size),
    )

    save_scaler_metadata(scaler, output_dir, train_subjects)

    split_metadata = {
        "split_name": split_name,
        "train_subjects": train_subjects,
        "val_subjects": val_subjects,
        "test_subjects": test_subjects,
        "window_size_samples": window_size,
        "step_size_samples": step_size,
        "dtype": "float32",
        "scaler_fit": "unique finite target-activity rows from train subjects only",
        "interpolation": "within contiguous raw activity-ID segments only",
        "class_distributions": class_distributions,
        "split_rationale": (
            "A 105 és 108 tesztalanynál mind a 12 aktivitásból van érvényes ablak; "
            "a 106-os validációs alany 11/12 osztályos; a train halmaz mind a 12 "
            "osztályt tartalmazza, a rope jumping pedig két train alanynál is jelen van."
        ),
    }
    with open(os.path.join(output_dir, "split_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(split_metadata, f, indent=4, ensure_ascii=False)

    with open(os.path.join(output_dir, "class_distribution.json"), "w", encoding="utf-8") as f:
        json.dump(class_distributions, f, indent=4, ensure_ascii=False)

    with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(CONFIG, f, indent=4, ensure_ascii=False)

    print("\n[SIKER] Az adatelőkészítés lefutott!")
    print(">>>(Minták száma, Időablak méret, Csatornák száma)<<<")
    print(f"  - Train alak: {X_train.shape}, dtype={X_train.dtype}")
    print(f"  - Val alak:   {X_val.shape}, dtype={X_val.dtype}")
    print(f"  - Test alak:  {X_test.shape}, dtype={X_test.dtype}")
    print(f"  - Mentett fájl: {output_path}")
    print(f"  - Scaler:       {os.path.join(output_dir, 'scaler.json')}")

    return output_path


def _assert_required_classes(y, split_name):
    """A train és test splitben mind a 12 célosztálynak jelen kell lennie."""
    counts = np.bincount(np.asarray(y, dtype=np.int64), minlength=len(CLASS_NAMES))
    missing = [CLASS_NAMES[i] for i, count in enumerate(counts) if count == 0]
    if missing:
        raise ValueError(
            f"A {split_name} splitből hiányzik a következő célosztály(ok): "
            + ", ".join(missing)
        )


def _assert_test_subjects_complete(y_test, subject_test):
    """Mindkét rögzített tesztalanynál legyen jelen mind a 12 aktivitás."""
    for subject in CONFIG["test_subjects"]:
        y_subject = y_test[subject_test == subject]
        counts = np.bincount(y_subject.astype(np.int64), minlength=len(CLASS_NAMES))
        missing = [CLASS_NAMES[i] for i, count in enumerate(counts) if count == 0]
        if missing:
            raise ValueError(
                f"subject {subject} tesztadataiból hiányzik: " + ", ".join(missing)
            )


def process_pipeline():
    """A végleges, rögzített subject-independent PAMAP2 split feldolgozása."""
    output_path = process_subject_split(
        CONFIG["train_subjects"],
        CONFIG["val_subjects"],
        CONFIG["test_subjects"],
        CONFIG["output_dir"],
        split_name="final_subject_split",
    )

    data = np.load(output_path)
    try:
        _assert_required_classes(data["y_train"], "train")
        _assert_required_classes(data["y_test"], "test")
        _assert_test_subjects_complete(data["y_test"], data["subject_test"])
    finally:
        data.close()

    return output_path


def parse_args():
    parser = argparse.ArgumentParser(description="PAMAP2 preprocessing pipeline")
    parser.add_argument(
        "--skip-audit",
        action="store_true",
        help="Ne fusson le az audit a feldolgozás előtt.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    download_and_extract()
    if not args.skip_audit:
        run_data_audit()
    process_pipeline()


if __name__ == "__main__":
    main()