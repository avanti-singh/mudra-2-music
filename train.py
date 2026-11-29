import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)  # harmless macOS numpy quirk

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

from features import normalize, features, augment

# ---------- 1. Load ----------
df = pd.read_csv("landmarks.csv")
coord_cols = [f"{axis}{i}" for i in range(21) for axis in "xyz"]
raw = df[coord_cols].to_numpy(dtype=float).reshape(-1, 21, 3)   # (frames, 21 points, xyz)

# ---------- 2. Normalize ----------
# wrist at the origin, scaled by the hand's size (see features.py)
P = normalize(raw, df["width"].to_numpy(), df["height"].to_numpy())

# ---------- 3. Split by session ----------
y = df["label"].to_numpy()
is_train = (df["split"] == "train").to_numpy()
is_test = ~is_train

# ---------- 4. Augment the training set ----------
# Extra copies of every training hand (see features.py):
#   small changes: 4 copies slightly rotated, stretched and jittered
#   turning:       4 more copies spun around in 3D, up to back-of-hand
# The test set is never augmented: it has to stay real frames.
P_small, y_small = augment(P[is_train], y[is_train], turns=0)
P_train, y_train = augment(P[is_train], y[is_train])
print(f"training frames: {is_train.sum()} real + {len(P_train) - is_train.sum()} augmented")

# ---------- 5. Compare models and feature sets ----------
# "coordinates" = the 63 normalized numbers (the first version of this model)
# "+ shape"     = also the finger angles and fingertip distances (features.py)
feature_sets = {
    "coordinates": (P[is_train].reshape(is_train.sum(), -1), y[is_train], P[is_test].reshape(is_test.sum(), -1)),
    "+ shape": (features(P[is_train]), y[is_train], features(P[is_test])),
    "+ small changes": (features(P_small), y_small, features(P[is_test])),
    "+ turning": (features(P_train), y_train, features(P[is_test])),
}
# Tried and left out (Nov 29): MediaPipe's Gesture Recognizer guess
# (Closed_Fist, Open_Palm, ...) as extra numbers. It dropped accuracy from
# 89% to 81%: MediaPipe calls Mushti "Thumb_Up" and most other mudras "None".
# StandardScaler puts every number on a similar scale first. Angles (0-3.14)
# and coordinates (about -2 to 2) have different ranges otherwise.
models = {
    "k-nearest neighbors": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
    "random forest": lambda: RandomForestClassifier(n_estimators=200, random_state=0),
    "small neural net": lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), max_iter=2000, random_state=0)),
}

print(f"\n{'session C accuracy':<22}" + "".join(f"{name:>18}" for name in feature_sets))
for model_name, make in models.items():
    scores = []
    for X_tr, y_tr, X_te in feature_sets.values():
        scores.append(accuracy_score(y[is_test], make().fit(X_tr, y_tr).predict(X_te)))
    print(f"{model_name:<22}" + "".join(f"{s:>18.3f}" for s in scores))

# ---------- 6. Look closely at the chosen model ----------
# Logistic regression with shape features and all the augmentation. Besides scoring
# well, it is small enough to run in the browser (see export_web.py).
X_tr, y_tr, X_te = feature_sets["+ turning"]
best = models["logistic regression"]().fit(X_tr, y_tr)
pred = best.predict(X_te)

print("\nPer-class results (logistic regression, + shape, + turning):")
print(classification_report(y[is_test], pred, digits=3))

ConfusionMatrixDisplay.from_predictions(y[is_test], pred, xticks_rotation=45)
plt.title("Session C test set (logistic regression, shape features, turning)")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
print("Saved confusion_matrix.png")

# ---------- 7. Save the model for live use ----------
joblib.dump(best, "mudra_model.joblib")
print("Saved mudra_model.joblib")
