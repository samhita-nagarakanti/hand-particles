/* Connects the camera, TensorFlow.js, the gestures and the particles. */
const $ = (id) => document.getElementById(id);
const stage = $("stage"), ctx = stage.getContext("2d");
const video = $("video"), overlay = $("overlay");

// Each theme lists colors from slow particles to fast ones, as [red, green, blue].
// To make your own, copy a line and change the numbers.
const THEMES = {
  "Burnt orange": { background: "18,11,9", colors: [[110, 50, 30], [191, 87, 0], [255, 160, 70], [255, 240, 215]] },
  "Lagoon": { background: "7,14,20", colors: [[25, 70, 105], [20, 140, 160], [90, 220, 195], [235, 255, 240]] },
  "Orchid": { background: "15,9,20", colors: [[75, 45, 125], [165, 65, 175], [255, 125, 170], [255, 235, 215]] },
};
const HINTS = {
  none: "Hold up a hand where the camera can see it",
  move: "Moving: particles swirl after your hand",
  pinch: "Pinch: gathering",
  open: "Open palm: pushing away",
  fist: "Fist: pulling in. Open it to burst",
  two: "Two hands: a stream of light between them",
};
const FINGERS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [5, 9, 10, 11, 12], [9, 13, 14, 15, 16], [13, 17, 18, 19, 20], [0, 17]];

const field = new Particles.ParticleField(innerWidth < 700 ? 1500 : 3200);
const trackers = new Set(); // one HandTracker for each hand in view
let mouse = null; // the hand used in mouse mode
let ramp, background, lastFrame = performance.now(), mode = "intro";

function setTheme(name) {
  ramp = Particles.makeRamp(THEMES[name].colors);
  background = THEMES[name].background;
  for (const b of $("themes").children) b.setAttribute("aria-pressed", b.title === name);
}
for (const [name, theme] of Object.entries(THEMES)) {
  const b = document.createElement("button");
  b.title = name;
  b.setAttribute("aria-label", name);
  b.style.background = `linear-gradient(135deg, ${theme.colors.slice(1, 3).map((c) => `rgb(${c})`)})`;
  b.onclick = () => setTheme(name);
  $("themes").append(b);
}

function resize() {
  const ratio = Math.min(devicePixelRatio || 1, 2);
  stage.width = innerWidth * ratio;
  stage.height = innerHeight * ratio;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  field.resize(innerWidth, innerHeight);
}

function frame(now) {
  const dt = Math.min((now - lastFrame) / 1000, 0.04);
  lastFrame = now;
  const hands = mouse ? [mouse] : [...trackers].slice(0, 2);
  for (const hand of hands) if (hand.takeBurst()) field.burst(hand.x, hand.y);
  field.step(dt, now / 1000, hands);

  // Painting a see-through background over the last frame leaves short trails.
  ctx.fillStyle = `rgba(${background},0.3)`;
  ctx.fillRect(0, 0, innerWidth, innerHeight);
  field.draw(ctx, ramp);

  if (mode === "camera") {
    const hint = hands.length === 2 ? HINTS.two : HINTS[hands[0]?.gesture ?? "none"];
    if ($("hint").textContent !== hint) $("hint").textContent = hint;
  }
  requestAnimationFrame(frame);
}

/* ---- Hand tracking with TensorFlow.js ---- */

async function loadDetector() {
  await tf.setBackend("webgl"); // run the model on the graphics card
  await tf.ready();
  const models = window.MODELS_URL || new URL("models/", location.href).href;
  return handPoseDetection.createDetector(handPoseDetection.SupportedModels.MediaPipeHands, {
    runtime: "tfjs",
    modelType: "full",
    maxHands: 2,
    detectorModelUrl: models + "detector/model.json",
    landmarkModelUrl: models + "landmark/model.json",
  });
}

function updateHands(found, time) {
  // Stretch camera positions to the screen, and mirror left and right.
  const toScreen = (p) => ({
    x: (1 - p.x / video.videoWidth) * innerWidth,
    y: (p.y / video.videoHeight) * innerHeight,
  });
  const free = new Set(trackers);
  for (const hand of found) {
    // Match each hand to the nearest one from the last frame. The model's
    // "Left" and "Right" labels are sometimes the same for both hands.
    const points = hand.keypoints.map(toScreen);
    const palm = Gestures.palmCenter(points);
    const gap = (t) => Math.hypot(t.x - palm.x, t.y - palm.y);
    let tracker = [...free].sort((a, b) => gap(a) - gap(b))[0];
    if (!tracker || gap(tracker) > innerWidth * 0.35) {
      tracker = new Gestures.HandTracker();
      trackers.add(tracker);
    }
    free.delete(tracker);
    tracker.update(points, time);
  }
  // Keep a lost hand for a moment, because tracking can skip a few frames.
  for (const t of free) if (time - t.lastTime > 250) trackers.delete(t);
}

function drawSkeleton(found) {
  const c = overlay.getContext("2d");
  overlay.width = video.videoWidth;
  overlay.height = video.videoHeight;
  c.strokeStyle = "#fff";
  c.lineWidth = video.videoWidth / 130;
  c.lineJoin = c.lineCap = "round";
  for (const { keypoints } of found) {
    for (const finger of FINGERS) {
      c.beginPath();
      finger.forEach((i) => c.lineTo(keypoints[i].x, keypoints[i].y));
      c.stroke();
    }
  }
}

async function track(detector) {
  let failures = 0;
  while (mode === "camera") {
    try {
      const found = await detector.estimateHands(video, { flipHorizontal: false });
      updateHands(found, performance.now());
      drawSkeleton(found);
      failures = 0;
    } catch (error) {
      console.error(error);
      detector.reset();
      if (++failures > 20) {
        return showIntro("Hand tracking stopped. Turn the camera on again to restart it.");
      }
    }
    await new Promise(requestAnimationFrame);
  }
}

/* ---- Starting and stopping ---- */

function showIntro(message = "") {
  mode = "intro";
  mouse = null;
  trackers.clear();
  video.srcObject?.getTracks().forEach((t) => t.stop());
  video.srcObject = null;
  $("intro").hidden = false;
  $("preview").hidden = true;
  $("start").disabled = false;
  $("hint").textContent = "";
  $("message").textContent = message;
}

let detectorPromise = null;
async function startCamera() {
  $("start").disabled = true;
  $("message").textContent = "Waiting for camera permission...";
  try {
    if (!navigator.mediaDevices) throw new DOMException("", "NotSupportedError");
    video.srcObject = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
    });
    await video.play();
    video.width = video.videoWidth; // the model reads these two to scale its points
    video.height = video.videoHeight;
  } catch (error) {
    const reasons = {
      NotAllowedError: "Camera access is blocked. Allow it in your browser's address bar, then try again.",
      NotFoundError: "No camera was found. You can use your mouse instead.",
      NotReadableError: "Another app is using the camera. Close it, then try again.",
    };
    return showIntro(reasons[error.name] || "The camera could not start. You can use your mouse instead.");
  }
  try {
    $("message").textContent = "Loading the hand tracking model...";
    detectorPromise ??= loadDetector();
    const detector = await detectorPromise;
    await detector.estimateHands(video); // the first run is slow, so do it before showing the stage
    mode = "camera";
    $("intro").hidden = true;
    $("preview").hidden = false;
    track(detector);
  } catch (error) {
    console.error(error);
    detectorPromise = null;
    showIntro("The hand tracking model could not load. Check your connection and try again.");
  }
}

function startMouse() {
  mode = "mouse";
  $("intro").hidden = true;
  $("hint").textContent = "Move to swirl. Hold the button to pull in, and let go to burst";
  mouse = { x: innerWidth / 2, y: innerHeight / 2, vx: 0, vy: 0, gesture: "move", burst: false,
    takeBurst() { const b = this.burst; this.burst = false; return b; } };
}
addEventListener("pointermove", (e) => {
  if (!mouse) return;
  mouse.vx = e.movementX * 30;
  mouse.vy = e.movementY * 30;
  mouse.x = e.clientX;
  mouse.y = e.clientY;
});
stage.addEventListener("pointerdown", () => { if (mouse) mouse.gesture = "fist"; });
addEventListener("pointerup", () => {
  if (mouse?.gesture === "fist") { mouse.gesture = "move"; mouse.burst = true; }
});
addEventListener("keydown", (e) => { if (e.key === "Escape" && mode !== "intro") showIntro(); });
addEventListener("resize", resize);

$("start").onclick = startCamera;
$("mouse").onclick = startMouse;
setTheme("Burnt orange");
resize();
requestAnimationFrame(frame);
