# Mudra 2 Music

### Overview


### Inspo / Background
- Kathak dancer
- Singer, music producer
- Gesture synth inspo
- Camera-based instruments: they feel like a modern-day theremin
- Salman Rushdie's short story "The Musician of Kahani": as the musician practices piano and sitar in her sleep, her fingers move through the air and create melodies with the power to heal, and also to cause tragedy.

### Decisions and Hypotheses

**Classes (9):** pataka, tripataka, mushti, shikhara, suchi, mukula, tamrachuda, mrigashirsha, plus `none`.
- The folder names are the labels, so every name is lowercase and spelled the same way everywhere.
- `none` holds relaxed hands, transitions between mudras, and near-misses (like an open hand with the fingers spread), so the model learns where each mudra ends.

**Hand:** right hand only for the pilot. Adding the left hand is a version 2 question. A left hand is the mirror image of a right hand (x → 1 − x in MediaPipe's coordinates), so I could either record both hands or mirror the right-hand data.

**Train/test split:** by recording session, not by random frames. Sessions A and B are for training; session C, recorded in a different setting, is only for testing. Neighboring video frames are nearly identical, so a random split would give a falsely high score.

**Predicted confusions** (written before training, to check against the confusion matrix):
- **pataka vs tripataka:** the same hand shape except one bent finger.
- **mushti vs mukula:** in both, the fingers curl in toward the thumb. From some angles, mukula's bunched fingertips may look like a closed fist.
- **tamrachuda vs suchi:** both are a closed hand with the index finger standing out. It's straight in suchi and bent in tamrachuda.
- **pataka vs none:** an open hand with the fingers spread (`none`) vs fingers held together (pataka).

**Audio decisions:** will add later.

### How you can play it
**https://avanti-singh.github.io/mudra-2-music/**

Open it in Chrome, Safari or Firefox, click "Start the camera" and hold up your right hand. Everything runs in the browser: the camera feed never leaves your device.

### How it works
1. `extract_frames.py` turns the recorded clips into frames (sessions A and B for training, session C for testing).
2. `extract_landmarks.py` runs MediaPipe Hand Landmarker on every frame and saves the 21 hand points to `landmarks.csv`.
3. `train.py` normalizes the points (wrist at the origin, scaled by the size of the hand) and trains a logistic regression. About 78% of session C frames are classified correctly.
4. `export_web.py` saves the model's weights to `docs/assets/model.json` so the browser can run it.
5. The website in `docs/` runs MediaPipe for Web on the webcam, applies the same normalization, computes the model's probabilities in JavaScript, and plays a note with Tone.js when a mudra is held steadily.

### Working on the website
```bash
python3 -m http.server 8765        # from this folder
```
Then open http://localhost:8765/docs/ (the camera only works on localhost or HTTPS).

After retraining, run `python export_web.py` and commit `docs/assets/`. To check that the JavaScript still matches Python:
```bash
node --experimental-default-type=module web_check/check_classifier.mjs
```
and open http://localhost:8765/web_check/check_pipeline.html, which runs the real browser pipeline on frames from `dataset/` (local only).

Mudra names, meanings and notes live in `docs/mudras.js`. The photos in the Mudras section are frames from my clips, picked in `export_photos.py` (change a file name there and rerun it to use a different frame).

### Resources
https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer#image_4
https://developers.google.com/edge/mediapipe/solutions/setup_python
https://www.instructables.com/How-to-Train-Custom-Hand-Gestures-Using-Mediapipe/
https://www.natyasutraonline.com/picture-gallery/asamyuta-hasta-bharatanatyam
Claude, told to behave as a Sochratic professor lol
