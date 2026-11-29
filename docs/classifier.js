// The mudra classifier, in plain JavaScript.
//
// Python trained a logistic regression (train.py). Its numbers live in
// assets/model.json; here we redo the same maths: turn the 21 hand points into
// the same 93 numbers as features.py, then softmax(W x + b). This is what
// sklearn's predict_proba does for a multinomial logistic regression (the
// StandardScaler is already folded into W and b by export_web.py).
//
// If you change features.py, change this file to match, then run the checks
// in web_check/.

const FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];
const TIPS = [4, 8, 12, 16, 20];

// `points` is MediaPipe's list of 21 {x, y, z} in 0-1 coordinates; width and
// height are the frame size in pixels. Returns 21 normalized [x, y, z].
export function normalize(points, width, height, mirror = false) {
  const P = points.map((p) => [
    (mirror ? 1 - p.x : p.x) * width, // mirror = flip the frame left to right
    p.y * height,
    p.z * width, // MediaPipe's z uses x's scale
  ]);
  const [wx, wy, wz] = P[0]; // the wrist becomes the origin
  for (const p of P) { p[0] -= wx; p[1] -= wy; p[2] -= wz; }
  const scale = Math.hypot(P[9][0], P[9][1]); // wrist to middle-finger knuckle
  return P.map((p) => p.map((v) => v / scale));
}

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const len = (v) => Math.hypot(v[0], v[1], v[2]);

// angle at b between b->a and b->c, in radians (3.14 = straight)
function angle(a, b, c) {
  const u = sub(a, b), v = sub(c, b);
  const cos = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (len(u) * len(v) + 1e-9);
  return Math.acos(Math.min(1, Math.max(-1, cos)));
}

// The 93 numbers the model reads, in the same order as features.py:
// 63 coordinates, 15 joint angles, 10 fingertip distances, 5 tip-to-wrist.
export function features(points, width, height, mirror = false) {
  const P = normalize(points, width, height, mirror);
  const f = P.flat();
  for (const finger of FINGERS) {
    const chain = [0, ...finger];
    for (let k = 1; k < 4; k++) f.push(angle(P[chain[k - 1]], P[chain[k]], P[chain[k + 1]]));
  }
  for (let i = 0; i < 5; i++) {
    for (let j = i + 1; j < 5; j++) f.push(len(sub(P[TIPS[i]], P[TIPS[j]])));
  }
  for (const t of TIPS) f.push(len(P[t]));
  return f;
}

export function predict(model, x) {
  if (x.length !== model.coef[0].length) {
    throw new Error(`model expects ${model.coef[0].length} numbers, got ${x.length}`);
  }
  const logits = model.coef.map((row, k) =>
    row.reduce((sum, w, i) => sum + w * x[i], model.intercept[k]));
  const max = Math.max(...logits); // subtract the max so exp() can't overflow
  const exps = logits.map((z) => Math.exp(z - max));
  const total = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / total); // probabilities, same order as model.classes
}
