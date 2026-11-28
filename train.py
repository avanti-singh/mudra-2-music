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
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

# ---------- 1. Load ----------
df = pd.read_csv("landmarks.csv")
coord_cols = [f"{axis}{i}" for i in range(21) for axis in "xyz"]
raw = df[coord_cols].to_numpy(dtype=float)          # shape: (frames, 63)

# ---------- 2. Normalize ----------
P = raw.reshape(-1, 21, 3).copy()                   # (frames, 21 points, xyz)
w = df["width"].to_numpy()[:, None]
h = df["height"].to_numpy()[:, None]
P[:, :, 0] *= w                                     # a. undo the 0-1 squash so x and y
P[:, :, 1] *= h                                     #    use the same units (pixels)
P[:, :, 2] *= w                                     #    (MediaPipe's z uses x's scale)
P -= P[:, 0:1, :]                                   # b. wrist (point 0) becomes the origin
scale = np.linalg.norm(P[:, 9, :2], axis=1)         # c. wrist -> middle-finger knuckle length
P /= scale[:, None, None]                           #    so hand size / distance doesn't matter
normed = P.reshape(len(df), -1)

# ---------- 3. Split by session ----------
y = df["label"].to_numpy()
is_train = (df["split"] == "train").to_numpy()
is_test = ~is_train

# ---------- 4. Try several models, raw vs normalized ----------
models = {
    "k-nearest neighbors": KNeighborsClassifier(n_neighbors=5),
    "logistic regression": LogisticRegression(max_iter=3000),
    "random forest": RandomForestClassifier(n_estimators=200, random_state=0),
    "small neural net": MLPClassifier(hidden_layer_sizes=(64,), max_iter=2000, random_state=0),
}

print(f"{'model':<22}{'raw':>8}{'normalized':>12}")
for name, model in models.items():
    scores = []
    for X in (raw, normed):
        model.fit(X[is_train], y[is_train])
        scores.append(accuracy_score(y[is_test], model.predict(X[is_test])))
    print(f"{name:<22}{scores[0]:>8.3f}{scores[1]:>12.3f}")

# ---------- 5. Look closely at the winning model ----------
best = LogisticRegression(max_iter=3000)
best.fit(normed[is_train], y[is_train])
pred = best.predict(normed[is_test])

print("\nPer-class results (logistic regression, normalized):")
print(classification_report(y[is_test], pred, digits=3))

ConfusionMatrixDisplay.from_predictions(y[is_test], pred, xticks_rotation=45)
plt.title("Session C test set (logistic regression)")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
print("Saved confusion_matrix.png")

# ---------- 6. Save the model for live use ----------
joblib.dump(best, "mudra_model.joblib")
print("Saved mudra_model.joblib")