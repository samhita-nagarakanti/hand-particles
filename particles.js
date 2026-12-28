/*
 * The particle simulation. It knows nothing about cameras or TensorFlow.js:
 * it only receives hands as {x, y, vx, vy, gesture}.
 */
(function (root) {
  const SPEED_STEPS = 16; // particles are drawn in groups that share one color

  class ParticleField {
    constructor(count) {
      this.count = count;
      this.x = new Float32Array(count);
      this.y = new Float32Array(count);
      this.vx = new Float32Array(count);
      this.vy = new Float32Array(count);
      // Fixed random numbers give every particle its own path, so they don't clump.
      this.seed = Float32Array.from({ length: count }, Math.random);
      this.spread = Float32Array.from({ length: count }, Math.random);
      this.homeX = Float32Array.from({ length: count }, Math.random); // 0 to 1 across the screen
      this.homeY = Float32Array.from({ length: count }, Math.random);
      this.width = this.height = 0;
    }

    resize(width, height) {
      const first = !this.width;
      for (let i = 0; i < this.count; i++) {
        this.x[i] = first ? this.homeX[i] * width : (this.x[i] * width) / this.width;
        this.y[i] = first ? this.homeY[i] * height : (this.y[i] * height) / this.height;
      }
      this.width = width;
      this.height = height;
    }

    burst(x, y) {
      const size = Math.min(this.width, this.height);
      for (let i = 0; i < this.count; i++) {
        const dx = this.x[i] - x, dy = this.y[i] - y;
        const d = Math.hypot(dx, dy) + 1;
        const angle = Math.atan2(dy, dx) + (this.seed[i] - 0.5);
        const speed = size * (0.5 + 2.4 * this.spread[i]) * Math.exp(-d / (size * 0.6));
        this.vx[i] += Math.cos(angle) * speed;
        this.vy[i] += Math.sin(angle) * speed;
      }
    }

    step(dt, time, hands) {
      const { x, y, vx, vy, seed, spread, homeX, homeY, width, height } = this;
      const size = Math.min(width, height);
      const reach = size * 0.38;
      const two = hands.length === 2;

      for (let i = 0; i < this.count; i++) {
        // A slow current keeps the screen alive when there are no hands in view.
        let ax = Math.sin(y[i] * 0.006 + time * 0.5 + seed[i] * 3) * size * 0.1;
        let ay = Math.cos(x[i] * 0.005 - time * 0.4 + seed[i] * 3) * size * 0.1;
        let drag = 1.4;
        let goHome = 1.6; // how strongly a particle returns to its own spot

        if (two && seed[i] < 0.5) {
          // Two hands: these particles flow along a ribbon from one hand to the other.
          const [a, b] = hands;
          const t = (seed[i] * 2 + time * (0.1 + 0.08 * spread[i])) % 1;
          if (t < 0.02) {
            // Starting again: jump to the first hand instead of flying back across.
            x[i] = a.x;
            y[i] = a.y;
            vx[i] = vy[i] = 0;
          }
          const middle = Math.sin(t * Math.PI); // 0 at each hand, 1 halfway
          const strand = (spread[i] + homeX[i] - 1) * 0.16; // thin edges, dense center
          const wave = Math.sin(t * 7 - time * 1.8) * 0.035;
          const offset = (0.02 * (homeY[i] - 0.5) + middle * (strand + wave)) * size;
          const length = Math.hypot(b.x - a.x, b.y - a.y) + 1;
          ax += (a.x + (b.x - a.x) * t - ((b.y - a.y) / length) * offset - x[i]) * 40;
          ay += (a.y + (b.y - a.y) * t + ((b.x - a.x) / length) * offset - y[i]) * 40;
          drag = 10;
          goHome = 0;
        } else {
          for (const hand of hands) {
            const dx = hand.x - x[i], dy = hand.y - y[i];
            const d = Math.hypot(dx, dy) + 1;
            const near = Math.exp(-(d * d) / (reach * reach)); // 1 at the hand, 0 far away
            const ux = dx / d, uy = dy / d;

            if (hand.gesture === "pinch" || hand.gesture === "fist") {
              // Pull in to an orbit. A pinch makes a small ball; a fist makes a wide, fast spin.
              const fist = hand.gesture === "fist";
              const orbit = size * (fist ? 0.06 + 0.17 * spread[i] : 0.075 * Math.sqrt(spread[i]));
              const pull = Math.max(-1, Math.min((d - orbit) / (size * 0.1), 1)) * size * (fist ? 6 : 9);
              const spin = size * (fist ? 2.6 : 0.9) * (0.4 + 0.6 * seed[i]) * near;
              ax += ux * pull - uy * spin;
              ay += uy * pull + ux * spin;
              drag = fist ? 4 : 5;
              goHome = 0;
            } else if (hand.gesture === "open") {
              // Push away like a force field.
              ax += (hand.vx * 1.2 - ux * size * 2.8) * near;
              ay += (hand.vy * 1.2 - uy * size * 2.8) * near;
              drag = 3;
            } else {
              // Swirl around the hand and get dragged along with it.
              ax += (hand.vx * 2.4 - uy * size * 2.4 + ux * size * 0.9) * near;
              ay += (hand.vy * 2.4 + ux * size * 2.4 + uy * size * 0.9) * near;
              drag = 2;
            }
          }
        }
        ax += (homeX[i] * width - x[i]) * goHome;
        ay += (homeY[i] * height - y[i]) * goHome;

        const keep = Math.exp(-drag * dt);
        vx[i] = (vx[i] + ax * dt) * keep;
        vy[i] = (vy[i] + ay * dt) * keep;
        x[i] += vx[i] * dt;
        y[i] += vy[i] * dt;
      }
    }

    draw(ctx, colors) {
      const fast = Math.min(this.width, this.height) * 1.6;
      const groups = Array.from({ length: SPEED_STEPS }, () => []);
      for (let i = 0; i < this.count; i++) {
        const speed = Math.min(Math.hypot(this.vx[i], this.vy[i]) / fast, 0.999);
        groups[Math.floor(speed ** 0.6 * SPEED_STEPS)].push(i);
      }
      ctx.globalCompositeOperation = "lighter"; // overlapping particles glow
      ctx.lineCap = "round";
      groups.forEach((group, step) => {
        if (!group.length) return;
        ctx.strokeStyle = colors[step];
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        for (const i of group) {
          // Each particle is a short streak in the direction it is moving.
          ctx.moveTo(this.x[i], this.y[i]);
          ctx.lineTo(this.x[i] - this.vx[i] * 0.014 + 0.1, this.y[i] - this.vy[i] * 0.014);
        }
        ctx.stroke();
      });
      ctx.globalCompositeOperation = "source-over";
    }
  }

  // Blend a theme's colors into one color for each speed, slow to fast.
  function makeRamp(stops) {
    return Array.from({ length: SPEED_STEPS }, (_, step) => {
      const at = (step / (SPEED_STEPS - 1)) * (stops.length - 1);
      const i = Math.min(Math.floor(at), stops.length - 2);
      const mix = stops[i].map((c, k) => Math.round(c + (stops[i + 1][k] - c) * (at - i)));
      return `rgba(${mix.join(",")},${(0.6 + (0.2 * step) / SPEED_STEPS).toFixed(2)})`;
    });
  }

  const api = { ParticleField, makeRamp, SPEED_STEPS };
  if (typeof module !== "undefined") module.exports = api;
  else root.Particles = api;
})(this);
