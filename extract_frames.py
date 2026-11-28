import cv2, os, sys

# usage: python3 extract_frames.py <video> <label> <split>
# e.g.   python3 extract_frames.py clips/pataka_A.mov pataka train
video, label, split = sys.argv[1], sys.argv[2], sys.argv[3]

EVERY_N = 5   # keep 1 frame out of every 5
out_dir = os.path.join("dataset", split, label)
os.makedirs(out_dir, exist_ok=True)

clip_name = os.path.splitext(os.path.basename(video))[0]
cap = cv2.VideoCapture(video)
i = saved = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if i % EVERY_N == 0:
        cv2.imwrite(os.path.join(out_dir, f"{clip_name}_{i:05d}.jpg"), frame)
        saved += 1
    i += 1

print(f"{clip_name}: saved {saved} frames -> {out_dir}")