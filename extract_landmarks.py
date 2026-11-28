import csv, glob, os
from collections import Counter
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# 1. Load Google's Hand Landmarker
options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path="models/hand_landmarker.task"),
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3,
)
detector = vision.HandLandmarker.create_from_options(options)

# 2. Column names: split, label, file, handedness, then x0 y0 z0 ... x20 y20 z20
header = ["split", "label", "file", "handedness", "width", "height"]
header += [f"{axis}{i}" for i in range(21) for axis in "xyz"]

rows, missed = [], Counter()
paths = sorted(glob.glob("dataset/train/*/*.jpg") + glob.glob("dataset/test/*/*.jpg"))

# 3. Run every frame through the landmarker
for n, path in enumerate(paths):
    split = path.split(os.sep)[1]                   # train or test
    label = os.path.basename(os.path.dirname(path)) # folder name = label
    image = mp.Image.create_from_file(path)
    result = detector.detect(image)

    if not result.hand_landmarks:                   # no hand found
        missed[f"{split}/{label}"] += 1
        continue

    points = result.hand_landmarks[0]               # 21 landmarks
    hand = result.handedness[0][0].category_name    # "Right" or "Left"
    coords = [v for p in points for v in (p.x, p.y, p.z)]
    rows.append([split, label, os.path.basename(path), hand, image.width, image.height] + coords)

    if n % 200 == 0:
        print(f"{n}/{len(paths)} processed")

# 4. Save
with open("landmarks.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(rows)

print(f"\nSaved {len(rows)} rows to landmarks.csv")
print("Frames with no hand detected:", dict(missed) or "none")