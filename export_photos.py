"""Crop one frame per mudra from the dataset for the website's Mudras section.

To use a different picture, change the file name below and run:
    python export_photos.py
The crop is centered on the hand (using landmarks.csv) and mirrored, so it
looks like the webcam preview, which is also mirrored.

Writes docs/assets/mudras/<mudra>.jpg (large) and <mudra>-thumb.jpg (small).
"""
import os
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

PHOTOS = {
    "pataka": "pataka_C_00580.jpg",
    "tripataka": "tripataka_C_00065.jpg",
    "mushti": "mushti_A_00350.jpg",
    "shikhara": "shikhara_A_00285.jpg",
    "suchi": "suchi_B_00595.jpg",
    "mukula": "mukula_A_00010.jpg",
    "tamrachuda": "tamrachuda_B_00605.jpg",
    "mrigashirsha": "mrigashirsha_A_00285.jpg",
}
ZOOM = 1.6  # crop size relative to the hand's bounding box

df = pd.read_csv("landmarks.csv").set_index("file")
os.makedirs("docs/assets/mudras", exist_ok=True)

for mudra, file in PHOTOS.items():
    row = df.loc[file]
    im = Image.open(f"dataset/{row['split']}/{mudra}/{file}")
    x = np.array([row[f"x{i}"] for i in range(21)]) * im.width
    y = np.array([row[f"y{i}"] for i in range(21)]) * im.height
    cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
    half = max(x.max() - x.min(), y.max() - y.min()) * ZOOM / 2
    crop = ImageOps.mirror(im.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half))))
    crop.resize((720, 720), Image.LANCZOS).save(f"docs/assets/mudras/{mudra}.jpg", quality=82, optimize=True)
    crop.resize((144, 144), Image.LANCZOS).save(f"docs/assets/mudras/{mudra}-thumb.jpg", quality=80, optimize=True)
    print(f"{mudra}: {file}")
