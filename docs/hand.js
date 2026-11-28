// Drawing a hand from MediaPipe's 21 landmarks.
// Point numbers: 0 wrist, 1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring, 17-20 little.

export const BONES = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];
const PALM = [0, 5, 9, 13, 17];
const TIPS = [4, 8, 12, 16, 20];

// An SVG drawing of a hand. `points` is [[x, y], ...] in any units; the
// drawing is fitted to its box. mirror = true shows it as you'd see it in a
// mirror (the training clips were not mirrored, the webcam preview is).
export function handSVG(points, { mirror = true, label = "" } = {}) {
  const pts = points.map(([x, y]) => [mirror ? -x : x, y]);
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const pad = 0.35;
  const minX = Math.min(...xs) - pad, minY = Math.min(...ys) - pad;
  const w = Math.max(...xs) - minX + pad, h = Math.max(...ys) - minY + pad;
  const size = Math.max(w, h);
  // center the hand in a square viewBox
  const ox = minX - (size - w) / 2, oy = minY - (size - h) / 2;
  const f = (n) => n.toFixed(3);
  const palm = PALM.map((i) => `${f(pts[i][0])},${f(pts[i][1])}`).join(" ");
  const bones = BONES.map(([a, b]) =>
    `<line x1="${f(pts[a][0])}" y1="${f(pts[a][1])}" x2="${f(pts[b][0])}" y2="${f(pts[b][1])}"/>`).join("");
  const joints = pts.map(([x, y], i) =>
    `<circle cx="${f(x)}" cy="${f(y)}" r="${TIPS.includes(i) ? 0.085 : 0.05}"${TIPS.includes(i) ? ' class="tip"' : ""}/>`).join("");
  return `<svg class="hand" viewBox="${f(ox)} ${f(oy)} ${f(size)} ${f(size)}" role="img" aria-label="${label}">
    <polygon class="palm" points="${palm}"/>
    <g class="bones">${bones}</g><g class="joints">${joints}</g></svg>`;
}

// Draw live landmarks on a canvas. `points` are MediaPipe's 0-1 coordinates.
export function drawHand(ctx, points, { mirror, color = "#2b2522", accent = "#ee8c86" }) {
  const { width: W, height: H } = ctx.canvas;
  const p = points.map((q) => [(mirror ? 1 - q.x : q.x) * W, q.y * H]);
  const unit = Math.hypot(p[9][0] - p[0][0], p[9][1] - p[0][1]); // hand size on screen
  ctx.lineCap = "round";
  ctx.fillStyle = "rgba(255, 248, 236, 0.35)";
  ctx.beginPath();
  PALM.forEach((i, n) => (n ? ctx.lineTo(...p[i]) : ctx.moveTo(...p[i])));
  ctx.fill();
  ctx.strokeStyle = "rgba(255, 255, 255, 0.9)";
  ctx.lineWidth = Math.max(2, unit * 0.06);
  ctx.beginPath();
  for (const [a, b] of BONES) { ctx.moveTo(...p[a]); ctx.lineTo(...p[b]); }
  ctx.stroke();
  p.forEach(([x, y], i) => {
    ctx.fillStyle = TIPS.includes(i) ? accent : color;
    ctx.beginPath();
    ctx.arc(x, y, Math.max(2.5, unit * (TIPS.includes(i) ? 0.075 : 0.045)), 0, Math.PI * 2);
    ctx.fill();
  });
}
