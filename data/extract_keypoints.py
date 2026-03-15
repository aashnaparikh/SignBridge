import cv2
from mediapipe.python.solutions import hands as mp_hands
import numpy as np
import json
from pathlib import Path

VALID_LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

def extract_keypoints_from_image(image_path):
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5
    ) as hands:
        results = hands.process(rgb)
        if not results.multi_hand_landmarks:
            return None
        landmarks = results.multi_hand_landmarks[0]
        keypoints = np.array([
            [lm.x, lm.y, lm.z]
            for lm in landmarks.landmark
        ]).flatten()
        return keypoints

def process_dataset(
    raw_dir="data/raw/asl_alphabet_train",
    output_dir="data/keypoints",
    max_per_class=1000
):
    raw_path = Path(raw_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    all_keypoints = []
    all_labels = []
    skipped = 0
    total = 0

    for label in VALID_LABELS:
        label_dir = raw_path / label
        if not label_dir.exists():
            print(f"Skipping {label} - folder not found")
            continue

        image_files = list(label_dir.glob("*.jpg"))[:max_per_class]
        print(f"Processing {label}: {len(image_files)} images", end="", flush=True)

        label_keypoints = []
        for img_path in image_files:
            kp = extract_keypoints_from_image(img_path)
            total += 1
            if kp is None:
                skipped += 1
                continue
            label_keypoints.append(kp)

        all_keypoints.extend(label_keypoints)
        all_labels.extend([label] * len(label_keypoints))
        print(f" -> {len(label_keypoints)} extracted")

    X = np.array(all_keypoints, dtype=np.float32)
    y = np.array(all_labels)

    np.save(output_path / "X.npy", X)
    np.save(output_path / "y.npy", y)

    print(f"\nDone. {len(X)} samples saved. {skipped}/{total} images skipped (no hand detected).")

if __name__ == "__main__":
    process_dataset()
