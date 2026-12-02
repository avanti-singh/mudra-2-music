import { features, predict } from "./classifier.js";
import { MUDRAS, BY_ID } from "./mudras.js";
import { startSound, playNote, setMuted, isMuted } from "./sound.js";

const MEDIAPIPE = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3";

// Stability (stage 6): smooth the probabilities over recent frames, and only
// accept a mudra once it has led for a few frames in a row with enough
// confidence. `none`, low confidence and no hand never change the sound.
const SMOOTHING = 0.35;   // weight of the newest frame in the moving average
const HOLD_FRAMES = 4;    // frames in a row before a mudra counts
const LOST_AFTER_MS = 400; // hand gone this long = reset
const MIRROR_VOTE_FRAMES = 30; // frames used to decide the camera's mirroring

// Skeleton colors, as in MediaPipe's own demos: blue for left, green for right
const HAND_COLORS = { Left: "#4285f4", Right: "#34a853" };

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

const [model, stats] = await Promise.all([
  fetch("assets/model.json").then((r) => r.json()),
  fetch("assets/mudras.json").then((r) => r.json()),
]);

// ---------------------------------------------------------------- carousel

let shown = 0;

$("thumbs").innerHTML = MUDRAS.map((m, i) =>
  `<button type="button" data-i="${i}" aria-label="${esc(m.name)}"><img src="assets/mudras/${m.id}-thumb.jpg" alt="" width="144" height="144"></button>`).join("");

function showMudra(i) {
  shown = (i + MUDRAS.length) % MUDRAS.length;
  const m = MUDRAS[shown];
  const s = stats[m.id];
  $("blob").innerHTML = `<img src="assets/mudras/${m.id}.jpg" alt="Avanti's hand holding the ${esc(m.name)} mudra" width="720" height="720">`;
  $("carousel-name").textContent = m.name;
  for (const b of $("thumbs").children) b.setAttribute("aria-current", b.dataset.i == shown);

  const confused = s.oftenConfusedWith && BY_ID[s.oftenConfusedWith];
  const accuracy = Math.round(s.testAccuracy * 100);
  $("mudra-info").innerHTML = `
    <h3>${esc(m.name)} <em>${esc(m.translation)}</em></h3>
    <h4 class="label">Shape</h4>
    <p>${esc(m.shape)}</p>
    <h4 class="label">Meaning</h4>
    <p>${esc(m.meaning)}</p>
    <h4 class="label">Sound</h4>
    <p class="sound-row">
      <button type="button" class="play" data-note="${esc(m.note)}" aria-label="Play ${esc(m.swara)}">
        <svg><use href="#icon-play"/></svg></button>
      ${esc(m.swara)} <span class="muted">(${esc(m.note.replace(/\d/, ""))})</span>
    </p>
    <h4 class="label">How well the model knows it</h4>
    <p>Right on ${accuracy}% of ${s.testFrames} test frames from a session it never trained on${
      confused ? `. When it slips, it usually guesses ${esc(confused.name)}.` : "."}</p>
    <div class="meter" style="--v:${accuracy}%"></div>`;
}

$("thumbs").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (b) showMudra(Number(b.dataset.i));
});
$("prev").addEventListener("click", () => showMudra(shown - 1));
$("next").addEventListener("click", () => showMudra(shown + 1));
$("carousel").addEventListener("keydown", (e) => {
  if (e.key === "ArrowLeft") showMudra(shown - 1);
  else if (e.key === "ArrowRight") showMudra(shown + 1);
  else return;
  e.preventDefault();
});
// the sargam strip in the hero: one note per mudra, Sa to the Sa above
$("scale").innerHTML = MUDRAS.map((m, i) =>
  `<li><button type="button" data-id="${esc(m.id)}" data-note="${esc(m.note)}" aria-label="Play ${esc(m.swara)}, ${esc(m.name)}"><span class="step" style="--i:${i}"></span>${esc(m.swara)}</button></li>`
).join("");
$("scale").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (b) playNote(b.dataset.note);
});

$("mudra-info").addEventListener("click", (e) => {
  const b = e.target.closest(".play");
  if (b) playNote(b.dataset.note);
});
showMudra(0);
for (const m of MUDRAS) new Image().src = `assets/mudras/${m.id}.jpg`;

// ---------------------------------------------------------------- controls

$("mute").addEventListener("click", () => {
  setMuted(!isMuted());
  $("mute").setAttribute("aria-pressed", isMuted());
  $("mute").setAttribute("aria-label", isMuted() ? "Unmute" : "Mute");
  $("mute").querySelector("use").setAttribute("href", isMuted() ? "#icon-muted" : "#icon-sound");
  $("mudra-audio").textContent = isMuted() ? "Muted" : lastNoteText;
});

let threshold = 0.5;
$("threshold").addEventListener("input", (e) => {
  threshold = Number(e.target.value);
  $("threshold-out").textContent = `${Math.round(threshold * 100)}%`;
});

// ---------------------------------------------------------------- camera + model

const video = $("video");
const canvas = $("overlay");
const ctx = canvas.getContext("2d");
let landmarker = null;
let drawing = null;          // MediaPipe's DrawingUtils
let HAND_CONNECTIONS = null; // which points MediaPipe joins with lines

$("start").addEventListener("click", async () => {
  $("start").disabled = true;
  $("start").textContent = "Starting…";
  $("error").hidden = true;
  startSound(); // audio may only start from a click, so start it now
  try {
    const [stream, lm] = await Promise.all([
      navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      }),
      landmarker ?? loadLandmarker(),
    ]);
    landmarker = lm;
    video.srcObject = stream;
    await video.play();
    resetMirrorVote(); // a new camera may mirror differently
    $("stage").dataset.state = "live";
    requestAnimationFrame(loop);
  } catch (err) {
    console.error(err);
    $("start").disabled = false;
    $("start").textContent = "Try again";
    $("error").hidden = false;
    $("error").textContent = err.name === "NotAllowedError"
      ? "The camera is blocked. Allow camera access for this page in your browser, then try again."
      : err.name === "NotFoundError"
        ? "No camera found."
        : `Something went wrong: ${err.message}`;
  }
});

async function loadLandmarker() {
  const { FilesetResolver, HandLandmarker, DrawingUtils } = await import(`${MEDIAPIPE}/vision_bundle.mjs`);
  const files = await FilesetResolver.forVisionTasks(`${MEDIAPIPE}/wasm`);
  drawing = new DrawingUtils(ctx);
  HAND_CONNECTIONS = HandLandmarker.HAND_CONNECTIONS;
  const options = (delegate) => ({
    baseOptions: { modelAssetPath: "assets/hand_landmarker.task", delegate },
    runningMode: "VIDEO", // frames in order, so it can track between frames
    numHands: 1,
  });
  try {
    return await HandLandmarker.createFromOptions(files, options("GPU"));
  } catch {
    return await HandLandmarker.createFromOptions(files, options("CPU"));
  }
}

// ---------------------------------------------------------------- the loop

let lastVideoTime = -1;
let smoothed = null;     // moving average of the probabilities
let candidate = null, candidateFrames = 0;
let stable = null;       // the mudra currently accepted ("none" counts)
let lastSeen = 0;
let mirrorVotes = [];    // early frames: does MediaPipe call the hand "Right"?
let mirrorLocked = null; // decided once per camera, then kept
let lastNoteText = ""; // nothing to show until the first note plays

function loop() {
  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const result = landmarker.detectForVideo(video, performance.now());
    onFrame(result);
  }
  requestAnimationFrame(loop);
}

function onFrame(result) {
  const W = video.videoWidth, H = video.videoHeight;
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W; canvas.height = H;
    // show the whole camera frame, nothing cropped
    $("stage").style.setProperty("--camera-ratio", `${W} / ${H}`);
  }
  ctx.clearRect(0, 0, W, H);
  const now = performance.now();

  if (!result.landmarks.length) {
    if (now - lastSeen > LOST_AFTER_MS) {
      smoothed = null; candidate = null; candidateFrames = 0;
      if (stable !== null) { stable = null; setActive(null); }
      setStatus("Show your right hand");
      renderBars(null);
    }
    return;
  }
  lastSeen = now;
  const points = result.landmarks[0];
  const { categoryName: hand, score: handScore } = result.handedness[0][0];

  // Mirroring: in the training clips Avanti's right hand is reported as
  // "Left". If the camera's frames make it come out as "Right", flip the
  // points so they look like the training data. Whether a camera mirrors its
  // frames never changes, so decide once from the first confident frames and
  // keep it. (A running vote could flip mid-session when MediaPipe misreads a
  // turned-around hand, and then every prediction goes wrong.)
  if (mirrorLocked === null && handScore > 0.8) {
    mirrorVotes.push(hand === "Right");
    if (mirrorVotes.length >= MIRROR_VOTE_FRAMES) {
      mirrorLocked = mirrorVotes.filter(Boolean).length > mirrorVotes.length / 2;
    }
  }
  const mode = $("mirror-mode").value;
  const autoMirror = mirrorLocked ?? (mirrorVotes.filter(Boolean).length > mirrorVotes.length / 2);
  const mirror = mode === "on" || (mode === "auto" && autoMirror);

  // MediaPipe names hands as if the picture were mirrored. With a frame that
  // isn't (mirror = false), its "Left" is really your right hand.
  const realHand = mirror ? hand : hand === "Left" ? "Right" : "Left";
  drawSkeleton(points, realHand, handScore, W, H);

  const probs = predict(model, features(points, W, H, mirror));
  smoothed = smoothed
    ? smoothed.map((p, i) => p * (1 - SMOOTHING) + probs[i] * SMOOTHING)
    : probs;
  renderBars(smoothed);

  const best = smoothed.indexOf(Math.max(...smoothed));
  const label = smoothed[best] >= threshold ? model.classes[best] : null;
  if (label === candidate) candidateFrames++;
  else { candidate = label; candidateFrames = 1; }

  if (candidate && candidateFrames >= HOLD_FRAMES && candidate !== stable) {
    stable = candidate;
    setActive(stable);
  }
  const settling = candidate && candidate !== "none" && candidate !== stable;
  setStatus(settling ? "Hold it…" : stable && stable !== "none" ? "" : "Listening…");
}

function resetMirrorVote() {
  mirrorVotes = [];
  mirrorLocked = null;
}

// MediaPipe's own skeleton style, plus a "Right 96%" label like its demos.
// The canvas is flipped by CSS (like the video), so the label text is drawn
// flipped back to stay readable.
function drawSkeleton(points, realHand, score, W, H) {
  const color = HAND_COLORS[realHand];
  // sizes follow the hand (wrist to middle knuckle), so a far-away hand
  // doesn't drown in dots
  const handSize = Math.hypot((points[9].x - points[0].x) * W, (points[9].y - points[0].y) * H);
  const unit = Math.min(W / 300, Math.max(1.2, handSize / 28));
  // thin lines and small points, so the hand itself stays visible
  drawing.drawConnectors(points, HAND_CONNECTIONS, { color, lineWidth: Math.max(1.5, unit * 0.5) });
  drawing.drawLandmarks(points, { color: "#ffffff", fillColor: color, lineWidth: Math.max(1, unit * 0.3), radius: Math.max(2, unit * 0.75) });

  const x = Math.min(...points.map((p) => p.x)) * W;
  const y = Math.max(0, Math.min(...points.map((p) => p.y)) * H - unit * 14);
  const text = `${realHand} ${Math.round(score * 100)}%`;
  ctx.save();
  ctx.setTransform(-1, 0, 0, 1, W, 0); // undo the CSS flip for the text
  ctx.font = `600 ${Math.round(unit * 7)}px "DM Sans", system-ui, sans-serif`;
  const tx = W - x - ctx.measureText(text).width; // right edge of the hand on screen
  const pad = unit * 3, h = unit * 10;
  ctx.fillStyle = "rgba(255, 255, 255, 0.92)";
  ctx.fillRect(tx - pad * 2, y, ctx.measureText(text).width + pad * 3, h);
  ctx.fillStyle = color;
  ctx.fillRect(tx - pad * 2, y, unit * 1.5, h);
  ctx.fillStyle = "#2b2522";
  ctx.textBaseline = "middle";
  ctx.fillText(text, tx - pad * 0.5 + unit, y + h / 2);
  ctx.restore();
}

// A new mudra was accepted. "none" or null: keep the last sound and words.
function setActive(id) {
  const m = id && BY_ID[id];
  $("stage").classList.toggle("has-mudra", Boolean(m));
  for (const b of $("thumbs").children) b.classList.toggle("live", MUDRAS[b.dataset.i].id === id);
  document.querySelector(".hero-text").classList.toggle("resting", !m);
  if (!m) return;

  $("mudra-name").textContent = m.name;
  // the first mudra replaces the grey placeholders with solid text
  $("mudra-name").classList.remove("placeholder");
  $("mudra-translation").textContent = m.translation;
  $("mudra-meaning").textContent = m.meaning;
  lastNoteText = `${m.swara} (${m.note.replace(/\d/, "")})`;
  $("mudra-audio").textContent = isMuted() ? "Muted" : lastNoteText;
  for (const b of $("scale").querySelectorAll("button")) b.classList.toggle("on", b.dataset.id === m.id);
  playNote(m.note);
  if (!reducedMotion) {
    for (const el of document.querySelectorAll(".readout")) {
      el.classList.remove("pulse"); void el.offsetWidth; el.classList.add("pulse");
    }
  }
}

function setStatus(text) {
  if ($("status").textContent !== text) $("status").textContent = text;
}

function renderBars(probs) {
  if (!probs) { $("bars").innerHTML = ""; return; }
  const top = probs.map((p, i) => [p, model.classes[i]]).sort((a, b) => b[0] - a[0]).slice(0, 3);
  $("bars").innerHTML = top.map(([p, c]) =>
    `<li><span>${esc(BY_ID[c]?.name ?? "none")}</span><i style="--v:${(p * 100).toFixed(0)}%"></i><b>${Math.round(p * 100)}%</b></li>`).join("");
}
