# Mudra 2 Music

A hand gesture instrument built on Kathak mudras. Hold a mudra in front of your camera and it plays a note.

**Play it:** https://avanti-singh.github.io/mudra-2-music/

Open the link in Chrome, Safari or Firefox, click **Start the camera** and hold up your right hand. Everything runs in your browser, and the camera feed never leaves your device.

## Contents

- [Background](#background)
- [How it works](#how-it-works)
- [Results](#results)
- [Design decisions](#design-decisions)
- [Next steps](#next-steps)
- [Project structure](#project-structure)
- [Running it yourself](#running-it-yourself)
- [Resources](#resources)

## Background

I'm a Kathak dancer, singer and music producer. In Kathak the hands already carry meaning: a mudra can be a flag, a flame, a bud or a deer. I wanted them to carry sound too.

- **Gesture synths and camera-based instruments.** They feel like a modern-day theremin: you play the air.
- **"The Musician of Kahani" by Salman Rushdie.** As the musician practices piano and sitar in her sleep, her fingers move through the air and create melodies with the power to heal, and also to cause tragedy.

## How it works

```
camera → 21 hand points → 93 numbers → logistic regression → mudra → note
```

1. **Hand tracking.** Google's MediaPipe Hand Landmarker finds 21 points on the hand (the wrist and the joints of each finger).
2. **Normalization.** The points are moved so the wrist is at the origin and scaled by the length from the wrist to the middle-finger knuckle. Where the hand is in the frame and how big it looks stop mattering; only its shape is left.
3. **Shape features.** On top of the 63 coordinates (21 points × x, y, z), 30 numbers describe the hand's shape directly: how bent each finger is at each joint (15 angles), the distance between every pair of fingertips (10), and how far each fingertip is from the wrist (5). These are in `features.py`.
4. **Classification.** A logistic regression turns those 93 numbers into a probability for each mudra.
5. **Stability.** The website averages the probabilities over recent frames and only accepts a mudra once it has led for a few frames in a row with enough confidence. `none`, low confidence and no hand leave the sound alone.
6. **Sound.** Each mudra plays one note with Tone.js, rising through the scale from Sa to the Sa above (Sa is D).

| Mudra | Meaning | Note |
|---|---|---|
| Pataka | the flag | Sa |
| Tripataka | the flag in three parts | Re |
| Mushti | the fist | Ga |
| Shikhara | the peak | Ma |
| Suchi | the needle | Pa |
| Mukula | the bud | Dha |
| Tamrachuda | the rooster | Ni |
| Mrigashirsha | the deer's head | Sa' |

## Results

The model is tested on session C, a recording session it never trained on. It gets **89% of frames right** (1,132 test frames), up from 78% for the first version.

| Class | Version 1 | Version 2 | Version 2 most often mistakes it for |
|---|---|---|---|
| Suchi | 95% | 99% | Tamrachuda |
| Mukula | 90% | 98% | Pataka |
| Shikhara | 90% | 94% | Mrigashirsha |
| Pataka | 83% | 94% | none |
| Mrigashirsha | 88% | 93% | none |
| Tripataka | 82% | 87% | Pataka |
| Mushti | 42% | 87% | Mukula |
| none | 66% | 75% | Mukula |
| Tamrachuda | 68% | 73% | Suchi |

![Confusion matrix for session C](confusion_matrix.png)

### What changed between versions

Version 2 uses the same data as version 1. Two changes made the difference:

- **Shape features.** Version 1 only saw the coordinates of each point, so it had to work out for itself what "bent index finger" looks like. Version 2 is also given the angle of every finger joint and the distances between fingertips. These numbers stay the same when the hand turns, and they describe exactly what separates mudras like Mushti and Tamrachuda. Mushti went from 42% to 87%.
- **Augmentation.** Each training hand is copied 4 times with small random changes: rotated by about 10°, stretched by about 5%, and nudged with a little noise. This teaches the model that small differences in angle and size don't change the mudra. That matters because the old model scored 93% between sessions A and B but only 78% on session C. Most of its mistakes came from the new setting, not from the mudras themselves.

I tested these ideas against several others first, including the most literal version of "check for the right landmarks": compare each hand to one reference hand per mudra. That only got 57%. One reference can't capture how much a real hand varies, so it works better to give the model the angles and let it learn the rules.

**A note on honesty.** Comparing many options on session C and keeping the best one flatters the winner a little. So I also checked the top ideas by training on session A and testing on B, and the reverse, without touching C. The ranking held: 92.9% for the old model, 95.7% for the new one.

The earlier confusion matrices are saved as `confusion_matrix_v1.png` and `confusion_matrix_v2.png`.

### Predicted confusions vs. what happened

I wrote these down before training, then checked them against the version 1 confusion matrix:

| Predicted confusion | Why I expected it | Result |
|---|---|---|
| Pataka vs Tripataka | Same hand shape except one bent finger. | ✅ Each is the other's most common mistake. |
| Mushti vs Mukula | In both, the fingers curl in toward the thumb. | Half right: Mukula is mistaken for Mushti, but Mushti is mistaken for Tamrachuda. |
| Tamrachuda vs Suchi | Both are a closed hand with the index finger standing out (straight in Suchi, bent in Tamrachuda). | ✅ Each is the other's most common mistake. |
| Pataka vs none | An open hand with the fingers spread (`none`) vs. fingers held together (Pataka). | Close: `none` is mostly mistaken for Tripataka, Pataka's neighbor. |

`train.py` compares four models (k-nearest neighbors, logistic regression, random forest and a small neural net) on three feature sets. Logistic regression and random forest tied at 89% with shape features and augmentation. I kept logistic regression because it's small enough to run in the browser.

## Design decisions

**Classes (9).** Pataka, tripataka, mushti, shikhara, suchi, mukula, tamrachuda, mrigashirsha, plus `none`.
- The folder names are the labels, so every name is lowercase and spelled the same way everywhere.
- `none` holds relaxed hands, transitions between mudras, and near-misses (like an open hand with the fingers spread), so the model learns where each mudra ends.

**Hand.** Right hand only for the pilot. A left hand is the mirror image of a right hand (x → 1 − x in MediaPipe's coordinates), so for version 2 I could either record both hands or mirror the right-hand data.

**Train/test split by recording session, not by random frames.** Sessions A and B are for training. Session C, recorded in a different setting, is only for testing. Neighboring video frames are nearly identical, so a random split would give a falsely high score.

**No rotation normalization.** Orientation is part of the mudra: Shikhara is a fist with the thumb pointing up, so a rotated Shikhara is no longer Shikhara. The coordinates keep that information; the angle features add a description of the shape that doesn't depend on it. Augmentation only rotates by small amounts (about 10°) so it doesn't erase orientation.

**Mirroring.** My training clips aren't mirrored, so MediaPipe reports my right hand as "Left" in them. Webcam frames can come out either way, so the website checks which hand MediaPipe sees over the last few frames and flips the points when needed. The model always gets a hand that looks like the training data.

**Running in the browser.** A `.joblib` model can't load in a browser, so `export_web.py` saves the weights to JSON and the website redoes the same maths in JavaScript (`docs/classifier.js` mirrors `features.py`). A check script confirms the JavaScript gives the same probabilities as Python.

## Next steps

- **Better data.** Most of all for Tamrachuda and `none`: more angles, more in-between hands, and a session recorded on a laptop webcam in ordinary room light.
- **MediaPipe's world landmarks.** 3D hand points in real-world size, which may be steadier across cameras. Needs `extract_landmarks.py` to be run again, but no new recording.
- **Left hand** (version 2).
- **Sound design.** Chords or samples per mudra, and continuous controls such as hand height or openness.
- **Frontend polish.**

## Project structure

```
extract_frames.py       clips → frames (every 5th frame)
extract_landmarks.py    frames → landmarks.csv (MediaPipe, 21 points per frame)
features.py             normalization, shape features and augmentation (shared by the scripts below)
train.py                compares models, trains the logistic regression, saves the confusion matrix
live_test.py            webcam test in Python (OpenCV)
export_web.py           model → docs/assets/model.json and mudras.json
export_photos.py        picks and crops one photo per mudra for the website
models/                 MediaPipe's hand_landmarker.task
docs/                   the website (served by GitHub Pages)
  mudras.js             names, meanings and notes for each mudra
  classifier.js         features.py and the model, in JavaScript
web_check/              checks that the browser matches Python
dataset/                clips and frames (local only, not on GitHub)
```

`dataset/` and `landmarks.csv` stay on my computer: they're made from personal video, and the clips are gigabytes in size.

## Running it yourself

### The Python pipeline

Requires Python 3.9+ with `mediapipe`, `opencv-python`, `scikit-learn`, `pandas`, `matplotlib` and `joblib`.

```bash
python extract_frames.py dataset/clips/pataka_A.MOV pataka train   # once per clip
python extract_landmarks.py
python train.py
python live_test.py      # optional webcam test (f flips the input, q quits)
```

Clips are named `<label>_<session>.MOV`, for example `pataka_A.MOV`. Sessions A and B go to `train`, session C to `test`.

### The website

Run this from the project folder:

```bash
python3 -m http.server 8765
```

Then open http://localhost:8765/docs/. The camera only works on `localhost` or HTTPS.

After retraining, update the website's model, then commit `docs/assets/`:

```bash
python export_web.py
```

To check that the JavaScript still matches Python:

```bash
node --experimental-default-type=module web_check/check_classifier.mjs
```

For a full check, open http://localhost:8765/web_check/check_pipeline.html. It runs the real browser pipeline on frames from `dataset/`, so it only works locally.

To use a different photo for a mudra on the website, change its file name in `export_photos.py` and run `python export_photos.py`.

## Resources

- [MediaPipe Gesture Recognizer](https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer#image_4)
- [MediaPipe setup for Python](https://developers.google.com/edge/mediapipe/solutions/setup_python)
- [How to Train Custom Hand Gestures Using MediaPipe](https://www.instructables.com/How-to-Train-Custom-Hand-Gestures-Using-Mediapipe/) (Instructables)
- [Asamyuta hastas picture gallery](https://www.natyasutraonline.com/picture-gallery/asamyuta-hasta-bharatanatyam) (Natya Sutra Online)
- Claude, told to behave as a Socratic professor (lol)
