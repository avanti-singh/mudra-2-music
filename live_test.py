import time
import cv2
import joblib
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from features import normalize, features

model = joblib.load("mudra_model.joblib")

options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path="models/hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,   # frames in order, not separate photos
    num_hands=1,
)
detector = vision.HandLandmarker.create_from_options(options)

def to_features(points, w, h):
    # exactly the same steps as train.py (features.py), or the model sees different numbers
    P = np.array([[[p.x, p.y, p.z] for p in points]])
    return features(normalize(P, w, h))

cap = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)
start = time.time()
flip_input = True    # live camera is mirrored vs. the training clips (f = toggle)

while True:
    ok, frame = cap.read()
    if not ok:
        print("Can't read the webcam (check camera permissions)")
        break
    h, w = frame.shape[:2]

    # what the MODEL sees: flipped so it matches the training clips
    model_frame = cv2.flip(frame, 1) if flip_input else frame
    rgb = cv2.cvtColor(model_frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect_for_video(mp_image, int((time.time() - start) * 1000))

    # what YOU see: a mirrored view, because that feels natural
    display = cv2.flip(frame, 1)
    green, red, white = (0, 255, 0), (0, 0, 255), (255, 255, 255)

    if result.hand_landmarks:
        points = result.hand_landmarks[0]
        hand = result.handedness[0][0].category_name
        for p in points:
            # if the model's frame is already flipped, it matches the display;
            # otherwise mirror the dot with x' = 1 - x
            x = p.x if flip_input else 1 - p.x
            cv2.circle(display, (int(x * w), int(p.y * h)), 5, green, -1)

        probs = model.predict_proba(to_features(points, w, h))[0]
        top3 = probs.argsort()[::-1][:3]
        for row, i in enumerate(top3):
            size = 1.4 if row == 0 else 0.9
            cv2.putText(display, f"{model.classes_[i]}  {probs[i]:.0%}", (30, 60 + row * 50),
                        cv2.FONT_HERSHEY_SIMPLEX, size, green, 2)
        cv2.putText(display, f"MediaPipe says: {hand} hand", (30, h - 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, white, 2)
    else:
        cv2.putText(display, "no hand detected", (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, red, 2)

    cv2.putText(display, f"input flipped: {flip_input}   (f = toggle, q = quit)", (30, h - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, white, 2)
    cv2.imshow("Mudra 2 Music", display)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("f"):
        flip_input = not flip_input

cap.release()
cv2.destroyAllWindows()