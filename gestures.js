/*
 * Turns the 21 points that TensorFlow.js finds on a hand into a gesture.
 *
 * Point numbers: 0 = wrist, 4 = thumb tip, 8 = index tip, 12 = middle tip,
 * 16 = ring tip, 20 = little finger tip. Each finger's middle joint is its
 * tip number minus 2.
 */
(function (root) {
  const FINGER_TIPS = [8, 12, 16, 20];
  const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

  // A finger is straight when its tip is farther from the wrist than its middle joint.
  function countStraightFingers(points) {
    const wrist = points[0];
    return FINGER_TIPS.filter(
      (tip) => distance(points[tip], wrist) > distance(points[tip - 2], wrist) * 1.08
    ).length;
  }

  // Returns "fist", "pinch", "open" or "move".
  function classify(points) {
    // Dividing by palm length makes this work both near and far from the camera.
    const palmLength = distance(points[0], points[9]) || 1;
    const straight = countStraightFingers(points);
    const pinchGap = distance(points[4], points[8]) / palmLength;

    if (straight === 0) return "fist";
    if (pinchGap < 0.33) return "pinch";
    if (straight === 4) return "open";
    return "move";
  }

  function palmCenter(points) {
    const ids = [0, 5, 9, 13, 17];
    const sum = ids.reduce((s, i) => ({ x: s.x + points[i].x, y: s.y + points[i].y }), { x: 0, y: 0 });
    return { x: sum.x / ids.length, y: sum.y / ids.length };
  }

  // Remembers one hand between frames, to remove jitter and notice "fist, then open".
  class HandTracker {
    constructor() {
      this.gesture = "move";
      this.candidate = "move";
      this.frames = 0;
      this.x = this.y = null;
      this.vx = this.vy = 0;
      this.fistEndedAt = -Infinity;
      this.lastTime = 0;
      this.burst = false;
    }

    // `points` are in screen pixels and `time` is in milliseconds.
    update(points, time) {
      // A new gesture must last 3 frames, so one bad frame cannot change it.
      const seen = classify(points);
      this.frames = seen === this.candidate ? this.frames + 1 : 1;
      this.candidate = seen;
      if (this.frames >= 3 && seen !== this.gesture) {
        if (this.gesture === "fist") this.fistEndedAt = time;
        if (seen === "open" && time - this.fistEndedAt < 700) this.burst = true;
        this.gesture = seen;
      }

      const target =
        this.gesture === "pinch"
          ? { x: (points[4].x + points[8].x) / 2, y: (points[4].y + points[8].y) / 2 }
          : palmCenter(points);
      if (this.x === null) {
        this.x = target.x;
        this.y = target.y;
      } else {
        // Move 45% of the way to the new position: smooth, but still quick.
        const seconds = Math.max((time - this.lastTime) / 1000, 0.008);
        const nx = this.x + (target.x - this.x) * 0.45;
        const ny = this.y + (target.y - this.y) * 0.45;
        this.vx = (nx - this.x) / seconds;
        this.vy = (ny - this.y) / seconds;
        this.x = nx;
        this.y = ny;
      }
      this.lastTime = time;
    }

    // True once after each burst.
    takeBurst() {
      const burst = this.burst;
      this.burst = false;
      return burst;
    }
  }

  const api = { classify, countStraightFingers, palmCenter, HandTracker };
  if (typeof module !== "undefined") module.exports = api;
  else root.Gestures = api;
})(this);
