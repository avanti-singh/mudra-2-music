// The mudra classifier, in plain JavaScript.
//
// Python trained a logistic regression (train.py). Its numbers live in
// assets/model.json; here we redo the same math: normalize the 21 hand points
// exactly like train.py, then softmax(W x + b). This is what sklearn's
// predict_proba does for a multinomial logistic regression.

// Same 3 steps as train.py. `points` is MediaPipe's list of 21 {x, y, z}
// in 0-1 coordinates; width and height are the frame size in pixels.
export function normalize(points, width, height, mirror = false) {
  const P = points.map((p) => [
    (mirror ? 1 - p.x : p.x) * width, // mirror = flip the frame left to right
    p.y * height,
    p.z * width, // MediaPipe's z uses x's scale
  ]);
  const [wx, wy, wz] = P[0]; // the wrist becomes the origin
  for (const p of P) { p[0] -= wx; p[1] -= wy; p[2] -= wz; }
  const scale = Math.hypot(P[9][0], P[9][1]); // wrist to middle-finger knuckle
  return P.flat().map((v) => v / scale); // x0, y0, z0, x1, ...
}

export function predict(model, features) {
  const logits = model.coef.map((row, k) =>
    row.reduce((sum, w, i) => sum + w * features[i], model.intercept[k]));
  const max = Math.max(...logits); // subtract the max so exp() can't overflow
  const exps = logits.map((z) => Math.exp(z - max));
  const total = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / total); // probabilities, same order as model.classes
}
