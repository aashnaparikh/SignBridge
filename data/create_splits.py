import numpy as np
import json
from sklearn.model_selection import train_test_split
from pathlib import Path

def create_splits(keypoints_dir="data/keypoints"):
    kp_path = Path(keypoints_dir)
    X = np.load(kp_path / "X.npy")
    y = np.load(kp_path / "y.npy")

    labels = sorted(list(set(y)))
    label2idx = {label: i for i, label in enumerate(labels)}
    idx2label = {str(i): label for label, i in label2idx.items()}
    y_idx = np.array([label2idx[label] for label in y])

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y_idx, test_size=0.2, stratify=y_idx, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
    )

    splits_path = Path("data/splits")
    splits_path.mkdir(exist_ok=True)

    np.save(splits_path / "X_train.npy", X_train)
    np.save(splits_path / "y_train.npy", y_train)
    np.save(splits_path / "X_val.npy",   X_val)
    np.save(splits_path / "y_val.npy",   y_val)
    np.save(splits_path / "X_test.npy",  X_test)
    np.save(splits_path / "y_test.npy",  y_test)

    with open(splits_path / "labels.json", "w") as f:
        json.dump({"label2idx": label2idx, "idx2label": idx2label}, f, indent=2)

    print(f"Train : {len(X_train)}")
    print(f"Val   : {len(X_val)}")
    print(f"Test  : {len(X_test)}")
    print(f"Classes: {labels}")

if __name__ == "__main__":
    create_splits()
