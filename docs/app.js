import { normalize, predict } from "./classifier.js";
import { MUDRAS, BY_ID } from "./mudras.js";
import { handSVG, drawHand } from "./hand.js";
import { startSound, playNote, setMuted, isMuted } from "./sound.js";

const MEDIAPIPE = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3";

// Stability (stage 6): smooth the probabilities over recent frames, and only
// accept a mudra once it has led for a few frames in a row with enough
// confidence. `none`, low confidence and no hand never change the sound.
const SMOOTHING = 0.35;   // weight of the newest frame in the moving average
const HOLD_FRAMES = 4;    // frames in a row before a mudra counts
const LOST_AFTER_MS = 400; // hand gone this long = reset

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
$("intro-hand").innerHTML = handSVG(stats.pataka.hand, { label: "A drawing of the Pataka mudra" });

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
  const { FilesetResolver, HandLandmarker } = await import(`${MEDIAPIPE}/vision_bundle.mjs`);
  const files = await FilesetResolver.forVisionTasks(`${MEDIAPIPE}/wasm`);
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
let leftScore = null;    // running vote: does MediaPipe call this hand "Left"?
let lastNoteText = "Silent for now";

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
  if (canvas.width !== W) { canvas.width = W; canvas.height = H; }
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
  const hand = result.handedness[0][0].categoryName;

  // Mirroring: in the training clips Avanti's right hand is reported as
  // "Left". If this hand comes out as "Right", flip it so it looks like the
  // training data. A vote over recent frames stops one odd frame flipping it.
  const isLeft = hand === "Left" ? 1 : 0;
  leftScore = leftScore === null ? isLeft : leftScore * 0.85 + isLeft * 0.15;
  const mode = $("mirror-mode").value;
  const mirror = mode === "on" || (mode === "auto" && leftScore < 0.5);

  drawHand(ctx, points, { mirror: false }); // the canvas is mirrored by CSS like the video

  const probs = predict(model, normalize(points, W, H, mirror));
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

// A new mudra was accepted. "none" or null: keep the last sound and words.
function setActive(id) {
  const m = id && BY_ID[id];
  $("stage").classList.toggle("has-mudra", Boolean(m));
  for (const b of $("thumbs").children) b.classList.toggle("live", MUDRAS[b.dataset.i].id === id);
  document.querySelector(".hero-text").classList.toggle("resting", !m);
  if (!m) return;

  $("mudra-name").textContent = m.name;
  $("mudra-meaning").textContent = m.meaning;
  lastNoteText = `${m.swara} (${m.note.replace(/\d/, "")})`;
  $("mudra-audio").textContent = isMuted() ? "Muted" : lastNoteText;
  playNote(m.note);
  if (!reducedMotion) {
    for (const el of document.querySelectorAll(".pill")) {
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
