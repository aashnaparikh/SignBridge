# SignBridge

Real-time American Sign Language (ASL) finger-spelling recognition. Signs a letter → model predicts it → spell out words live from your webcam.

Built with MediaPipe hand keypoints, a PyTorch MLP classifier, and a live OpenCV demo with word suggestions.

---

## Demo

Hold any ASL letter up to your webcam. A green arc fills over 2 seconds — when it completes, the letter is confirmed. Spell out full words with real-time suggestions.

**Controls**
| Key | Action |
|---|---|
| Hold steady 2s | Auto-confirm letter |
| SPACE | Confirm immediately |
| BACKSPACE | Undo last letter (instant within 2s grace period) |
| ENTER | Clear current word |
| Q | Quit |

---

## Results

| Metric | Value |
|---|---|
| Validation accuracy | 98.8% |
| Classes | 26 (A–Z) |
| Training samples | 16,128 |
| Inference speed | Real-time (~30fps) |
| Model parameters | 288,026 |

---

## How It Works

**1. Keypoint extraction instead of raw pixels**

Rather than feeding raw webcam frames into a model, MediaPipe extracts 21 hand landmarks per frame — each with (x, y, z) coordinates. This gives a 63-dimensional vector that is position-invariant: a hand in the corner of frame produces the same features as one in the center. This is what makes the model generalize across different signers and backgrounds.

**2. MLP classifier**

The 63 keypoints are passed through a 4-layer MLP with BatchNorm and Dropout:

```
Input (63) → Linear(256) → BN → ReLU → Dropout
           → Linear(512) → BN → ReLU → Dropout
           → Linear(256) → BN → ReLU → Dropout
           → Output (26 classes)
```

Each layer learns increasingly abstract combinations of joint angles and finger positions. BatchNorm stabilizes training across the wide range of hand sizes in the dataset. Label smoothing (0.1) and AdamW with cosine LR decay prevent overfitting.

**3. Smoothing and hold-to-confirm**

Raw per-frame predictions are noisy. A rolling window of 10 frames votes on the most stable prediction. A letter only confirms after being held steadily for 2 seconds — this eliminates false positives from transitional hand positions between letters.

**4. Word suggestions**

As letters are confirmed, the current prefix is matched against a 370,000-word English dictionary. The 4 shortest matching words are shown as suggestions in real time.

---

## Project Structure

```
SignBridge/
├── data/
│   ├── extract_keypoints.py   # MediaPipe preprocessing
│   ├── create_splits.py       # Train/val/test split
│   └── splits/                # Saved .npy arrays + labels.json
├── model/
│   ├── model.py               # MLP architecture
│   ├── train.py               # Training loop
│   └── best_model.pth         # Saved checkpoint
├── demo.py                    # Live webcam demo
└── README.md
```

---

## Setup

**Requirements:** Python 3.9+, Mac or Linux

```bash
# Clone and enter project
git clone https://github.com/YOUR_USERNAME/SignBridge.git
cd SignBridge

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install torch torchvision torchaudio
pip install mediapipe==0.10.9 opencv-python
pip install numpy pandas scikit-learn onnx onnxruntime
pip install matplotlib seaborn
```

**Download the dataset**

Download the [ASL Alphabet dataset](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) from Kaggle and place it at:

```
data/raw/asl_alphabet_train/   ← contains folders A/ B/ C/ ... Z/
```

**Train from scratch**

```bash
python3 data/extract_keypoints.py   # ~15 min, extracts MediaPipe keypoints
python3 data/create_splits.py       # builds train/val/test splits
python3 model/train.py              # ~15 min, trains to ~98.8% val accuracy
```

**Run the live demo**

```bash
python3 demo.py
```

---

## Dataset

[ASL Alphabet — Kaggle](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)
87,000 images across 29 classes. This project uses the 26 letter classes (A–Z), 1,000 images per class, with an 80/10/10 train/val/test split.

---

## Tech Stack

- **MediaPipe** — hand landmark detection
- **PyTorch** — model training
- **OpenCV** — webcam capture and UI
- **scikit-learn** — train/val/test splitting