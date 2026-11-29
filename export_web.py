"""Export the trained model and some extras for the browser frontend (docs/).

joblib can't be loaded in a browser, so we save the logistic regression's
numbers to JSON and recompute softmax(W x + b) in JavaScript.

The model is a pipeline: StandardScaler, then LogisticRegression. The scaler
is just (x - mean) / scale, so we fold it into the weights before saving:
    W (x - mean) / scale + b  =  (W / scale) x + (b - W (mean / scale))
That way the browser only needs one multiply-and-add per number.

Writes:
  docs/assets/model.json       weights, intercepts, class names
  docs/assets/mudras.json      average hand shape per mudra (for the drawings)
                               plus per-class test accuracy and top confusion
  web_check/check_rows.json    a few rows with Python's predict_proba, used to
                               check that the JavaScript gives the same answer
"""
import json, os, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)  # harmless macOS numpy quirk
import joblib
import numpy as np
import pandas as pd

from features import normalize, features

model = joblib.load("mudra_model.joblib")
df = pd.read_csv("landmarks.csv")
coord_cols = [f"{axis}{i}" for i in range(21) for axis in "xyz"]

# the same steps as train.py (see features.py)
P = normalize(df[coord_cols].to_numpy(dtype=float).reshape(-1, 21, 3),
              df["width"].to_numpy(), df["height"].to_numpy())
X = features(P)                      # (frames, 93)
y = df["label"].to_numpy()
classes = [str(c) for c in model.classes_]

# 1. Model weights, with the scaler folded in (see the top of this file).
scaler = model.named_steps["standardscaler"]
lr = model.named_steps["logisticregression"]
coef = lr.coef_ / scaler.scale_
intercept = lr.intercept_ - coef @ scaler.mean_
os.makedirs("docs/assets", exist_ok=True)
with open("docs/assets/model.json", "w") as f:
    json.dump({
        "classes": classes,
        "features": X.shape[1],
        "coef": np.round(coef, 7).tolist(),            # 9 x 93
        "intercept": np.round(intercept, 7).tolist(),  # 9
    }, f)

# 2. Per-mudra extras: average hand (training frames) and how the model does
#    on the held-out session C frames.
test = (df["split"] == "test").to_numpy()
pred = model.predict(X[test])
mudras = {}
for c in classes:
    mean_hand = P[(y == c) & ~test].mean(axis=0)[:, :2]  # x, y only
    mask = y[test] == c
    acc = float((pred[mask] == c).mean()) if mask.any() else None
    wrong = pd.Series(pred[mask][pred[mask] != c]).value_counts()
    mudras[c] = {
        "hand": np.round(mean_hand, 3).tolist(),
        "testAccuracy": None if acc is None else round(acc, 3),
        "testFrames": int(mask.sum()),
        "oftenConfusedWith": None if wrong.empty else str(wrong.index[0]),
    }
with open("docs/assets/mudras.json", "w") as f:
    json.dump(mudras, f)

# 3. Rows for the JS check: raw landmarks + Python's probabilities.
os.makedirs("web_check", exist_ok=True)
sample = df.groupby("label").sample(3, random_state=0)
rows = []
for i, r in sample.iterrows():
    rows.append({
        "file": f"dataset/{r['split']}/{r['label']}/{r['file']}",
        "label": r["label"], "handedness": r["handedness"],
        "width": int(r["width"]), "height": int(r["height"]),
        "landmarks": r[coord_cols].to_numpy(dtype=float).reshape(21, 3).tolist(),
        "proba": model.predict_proba(X[[df.index.get_loc(i)]])[0].tolist(),
    })
with open("web_check/check_rows.json", "w") as f:
    json.dump(rows, f)

print("classes:", classes)
print("handedness counts:", df["handedness"].value_counts().to_dict())
for c, m in mudras.items():
    print(f"  {c:<14} test acc {m['testAccuracy']}  ({m['testFrames']} frames)  confused with {m['oftenConfusedWith']}")
print("overall test acc:", round(float((pred == y[test]).mean()), 3))
