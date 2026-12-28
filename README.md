# Hand Particles

Thousands of glowing particles that react to your hands through a webcam. It runs in the browser with TensorFlow.js.

| Your hand | What happens |
|---|---|
| Move | Particles swirl after your hand |
| Pinch | They gather into a small, bright ball |
| Open palm | They are pushed away |
| Fist, then open | They pull in and spin, then burst |
| Two hands | A stream of light flows between them |

The video is processed on your own device and is never uploaded. If you don't have a webcam, there is a mouse mode.

## Run it

The page has to come from a web server, so that the browser can load the models:

```
python3 -m http.server 8000
```

Then open http://localhost:8000 in Chrome.

## How it works

1. **Find the hands** (`main.js`). TensorFlow.js runs two neural networks on each camera frame. The first finds palms, and the second places 21 points on each hand.
2. **Recognize the gesture** (`gestures.js`). A finger is straight when its tip is farther from the wrist than its middle joint. A pinch is when the thumb and index tips are close together. Distances are divided by palm length, so gestures work near or far from the camera. A gesture has to last three frames, which stops flickering.
3. **Move the particles** (`particles.js`). Each gesture is a different force. Every frame, forces change each particle's velocity, and velocity changes its position.

Tracking and drawing run in separate loops, so the animation doesn't have to wait for the model.

## Tests

```
node --test
```

## The models

`models/` holds Google's MediaPipe hand models (Apache License 2.0). I use TensorFlow.js copies converted from the official TFLite files with `tools/convert_models.py`, so the project doesn't depend on an outside model host. The converted models' outputs match the originals to within 0.0002 on a test image.

## Ideas for next steps

- A new gesture, such as a peace sign that changes the colors
- Sound that follows the speed of the particles
- A custom color theme: see `THEMES` in `main.js`

Built with help from Claude, an AI assistant.
