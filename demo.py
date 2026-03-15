import cv2
import torch
import numpy as np
import json
import sys
import os
import time
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model'))
from mediapipe.python.solutions import hands as mp_hands
from mediapipe.python.solutions import drawing_utils as mp_draw
from model import ASLLetterClassifier

# ── Load model ────────────────────────────────────────────────────────────────
with open("data/splits/labels.json") as f:
    label_data = json.load(f)
idx2label = label_data["idx2label"]
NUM_CLASSES = len(idx2label)

checkpoint = torch.load("model/best_model.pth", map_location="cpu")
model = ASLLetterClassifier(num_classes=NUM_CLASSES)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# ── Word suggestions ──────────────────────────────────────────────────────────
import urllib.request

WORD_LIST_URL = "https://raw.githubusercontent.com/dwyl/english-words/master/words_alpha.txt"
WORD_LIST_PATH = "data/words_alpha.txt"

if not os.path.exists(WORD_LIST_PATH):
    print("Downloading word list...")
    urllib.request.urlretrieve(WORD_LIST_URL, WORD_LIST_PATH)
    print("Done.")

with open(WORD_LIST_PATH) as f:
    ALL_WORDS = set(w.strip().upper() for w in f if 2 <= len(w.strip()) <= 12)

def get_suggestions(prefix, n=4):
    if not prefix:
        return []
    p = prefix.upper()
    matches = [w for w in ALL_WORDS if w.startswith(p)]
    matches.sort(key=lambda w: (len(w), w))
    return matches[:n]

# ── Settings ──────────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.80   # only show if model is this sure
HOLD_SECONDS         = 2.0    # seconds to hold a letter to auto-confirm
SMOOTH_WINDOW        = 10     # frames to smooth prediction over
GRACE_SECONDS        = 2.0    # seconds after confirm to undo with BACKSPACE

# ── State ─────────────────────────────────────────────────────────────────────
confirmed_letters = []
recent_preds      = []         # rolling window of recent predictions
hold_letter       = None       # letter currently being held
hold_start        = None       # when the hold started
hold_progress     = 0.0        # 0.0 → 1.0 fill for the progress arc
suggestions       = []
last_confirm_time = 0

# ── Helpers ───────────────────────────────────────────────────────────────────
def extract_keypoints(hand_landmarks):
    return np.array([[lm.x, lm.y, lm.z]
                     for lm in hand_landmarks.landmark]).flatten()

def predict(keypoints):
    x = torch.tensor(keypoints, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
        probs  = torch.softmax(logits, dim=1)
        conf, pred = probs.max(1)
    return idx2label[str(pred.item())], conf.item()

def smooth_prediction(preds):
    """Return the most common prediction in the recent window."""
    if not preds:
        return None, 0.0
    counts = Counter(p for p, _ in preds)
    best   = counts.most_common(1)[0][0]
    avg_conf = np.mean([c for p, c in preds if p == best])
    return best, avg_conf

def draw_hold_arc(frame, cx, cy, progress, color):
    """Draw a circular progress arc around the prediction letter."""
    axes   = (48, 48)
    angle  = int(360 * progress)
    cv2.ellipse(frame, (cx, cy), axes, -90, 0, angle, color, 4, cv2.LINE_AA)

# ── Colours (BGR) ─────────────────────────────────────────────────────────────
BG        = (18, 18, 18)
GREEN     = (80, 220, 100)
YELLOW    = (40, 210, 255)
WHITE     = (240, 240, 240)
GREY      = (140, 140, 140)
DARK_GREY = (50, 50, 50)
BLUE      = (220, 150, 60)

# ── Camera & MediaPipe ────────────────────────────────────────────────────────
cap   = cv2.VideoCapture(0)
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7,
                       min_tracking_confidence=0.7)

print("SignBridge  |  Hold a letter steady for 1 second to confirm")
print("SPACE=confirm now  |  BACKSPACE=delete  |  ENTER=clear word  |  Q=quit")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame  = cv2.flip(frame, 1)
    h, w   = frame.shape[:2]
    rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    # ── Run prediction ────────────────────────────────────────────────────────
    raw_letter, raw_conf = None, 0.0

    if results.multi_hand_landmarks:
        for hand_lm in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS)
            kp = extract_keypoints(hand_lm)
            raw_letter, raw_conf = predict(kp)

    # Rolling window smooth
    if raw_letter and raw_conf >= CONFIDENCE_THRESHOLD:
        recent_preds.append((raw_letter, raw_conf))
    if len(recent_preds) > SMOOTH_WINDOW:
        recent_preds.pop(0)

    stable_letter, stable_conf = smooth_prediction(recent_preds)

    # ── Hold-to-confirm logic ─────────────────────────────────────────────────
    auto_confirmed = False
    if stable_letter:
        if stable_letter == hold_letter:
            elapsed       = time.time() - hold_start
            hold_progress = min(elapsed / HOLD_SECONDS, 1.0)
            if hold_progress >= 1.0 and stable_letter not in [None]:
                confirmed_letters.append(stable_letter)
                suggestions  = get_suggestions("".join(confirmed_letters))
                auto_confirmed = True
                last_confirm_time = time.time()
                recent_preds   = []
                hold_letter    = None
                hold_start     = None
                hold_progress  = 0.0
        else:
            hold_letter   = stable_letter
            hold_start    = time.time()
            hold_progress = 0.0
    else:
        hold_letter   = None
        hold_start    = None
        hold_progress = 0.0

    # ── Draw UI ───────────────────────────────────────────────────────────────

    # Dark bottom panel
    panel_top = h - 200
    cv2.rectangle(frame, (0, panel_top), (w, h), (20, 20, 20), -1)
    cv2.line(frame, (0, panel_top), (w, panel_top), DARK_GREY, 1)

    # ── Prediction box (left side) ────────────────────────────────────────────
    box_x, box_y = 30, panel_top + 20
    cv2.rectangle(frame, (box_x, box_y), (box_x+110, box_y+110), DARK_GREY, -1)
    cv2.rectangle(frame, (box_x, box_y), (box_x+110, box_y+110), GREY, 1)

    if stable_letter and stable_conf >= CONFIDENCE_THRESHOLD:
        cx, cy = box_x + 55, box_y + 58
        # Big letter
        cv2.putText(frame, stable_letter, (cx - 28, cy + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.5, GREEN, 4, cv2.LINE_AA)
        # Hold arc
        draw_hold_arc(frame, cx, cy, hold_progress, GREEN)
        # Confidence %
        cv2.putText(frame, f"{stable_conf*100:.0f}%",
                    (box_x + 22, box_y + 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, GREY, 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, "?", (box_x + 35, box_y + 78),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.5, DARK_GREY, 3, cv2.LINE_AA)

    # ── Confirmed letters (last 5) ────────────────────────────────────────────
    letters_x = box_x + 130
    cv2.putText(frame, "Word:", (letters_x, panel_top + 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, GREY, 1, cv2.LINE_AA)

    word_str = "".join(confirmed_letters)
    # Show full word in large text
    cv2.putText(frame, word_str if word_str else "_",
                (letters_x, panel_top + 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1.8, WHITE, 3, cv2.LINE_AA)

    # Highlight last 5 letters individually with boxes
    last5 = confirmed_letters[-5:]
    for i, ch in enumerate(last5):
        lx = letters_x + i * 42
        ly = panel_top + 100
        alpha = 0.4 + 0.6 * ((i + 1) / len(last5))
        color = tuple(int(c * alpha) for c in GREEN)
        cv2.rectangle(frame, (lx - 2, ly + 4), (lx + 34, ly + 28), DARK_GREY, -1)
        cv2.putText(frame, ch, (lx + 4, ly + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

    # ── Word suggestions ──────────────────────────────────────────────────────
    if suggestions:
        sugg_y = panel_top + 140
        cv2.putText(frame, "Suggestions:", (letters_x, sugg_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, GREY, 1, cv2.LINE_AA)
        for i, s in enumerate(suggestions[:4]):
            sx = letters_x + i * (w - letters_x - 20) // 4
            cv2.putText(frame, s.lower(), (sx, sugg_y + 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, YELLOW, 2, cv2.LINE_AA)

    # ── Hold progress bar at top of panel ─────────────────────────────────────
    if hold_progress > 0:
        bar_w = int(w * hold_progress)
        cv2.rectangle(frame, (0, panel_top - 4), (bar_w, panel_top), GREEN, -1)

    # ── Controls hint ─────────────────────────────────────────────────────────
    cv2.putText(frame, "SPACE=confirm now  |  BKSP=delete  |  ENTER=clear  |  Q=quit",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREY, 1, cv2.LINE_AA)

    cv2.imshow("SignBridge", frame)

    # ── Key handling ──────────────────────────────────────────────────────────
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    elif key == ord(' '):   # Force confirm current stable letter
        if stable_letter and stable_conf >= CONFIDENCE_THRESHOLD:
            confirmed_letters.append(stable_letter)
            suggestions  = get_suggestions("".join(confirmed_letters))
            last_confirm_time = time.time()
            recent_preds = []
            hold_letter  = None
            hold_progress = 0.0
            print(f"Confirmed: {stable_letter}  →  {''.join(confirmed_letters)}")

    elif key in [8, 127]:   # Backspace (127 on Mac)
        if confirmed_letters:
            removed = confirmed_letters.pop()
            suggestions = get_suggestions("".join(confirmed_letters))
            print(f"Deleted: {removed}  →  {''.join(confirmed_letters)}")

    elif key == 13:         # Enter — clear word
        word = "".join(confirmed_letters)
        print(f"Word cleared: {word}")
        confirmed_letters = []
        suggestions       = []
last_confirm_time = 0

cap.release()
cv2.destroyAllWindows()
