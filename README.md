# Fire & Smoke Detection (Computer Vision)

Real-time fire and smoke detection from a webcam, video file, or image, using
two complementary methods:

- **Classical CV** — HSV color thresholding + background-subtraction motion.
  No training or model download required, works immediately.
- **YOLOv8 (deep learning)** — higher accuracy, fewer false positives, but
  needs a model trained on a fire/smoke dataset (see [Getting YOLO weights](#getting-yolo-weights)).

Run either method alone, or both together (`--method both`) so YOLO's higher
precision and the classical detector's zero-setup coverage back each other up.

## Demo

```
python main.py --source webcam --method both
```

Detected regions are boxed and labeled `FIRE` / `SMOKE` with a confidence
score, and every detection is also printed to the console as an alert, e.g.:

```
[ALERT] FIRE detected in webcam (1 region(s))
```

## Installation

```bash
git clone https://github.com/<your-username>/fire-smoke-detection.git
cd fire-smoke-detection
pip install -r requirements.txt
```

Requires Python 3.9+. Tested with OpenCV 4.8 and Ultralytics 8.2.

## Usage

```bash
# Webcam, classical detector only (default, no weights needed)
python main.py --source webcam --method classical

# Video file, both detectors combined
python main.py --source samples/fire_test.mp4 --method both --weights yolov8n_fire.pt

# Single image, YOLO only, save the annotated result
python main.py --source samples/fire.jpg --method yolo --weights yolov8n_fire.pt --output result.jpg

# Headless (no preview window), e.g. on a server, saving annotated video
python main.py --source samples/fire_test.mp4 --method both --output out.mp4 --no-display
```

### CLI options

| Flag           | Default             | Description                                                   |
|----------------|----------------------|----------------------------------------------------------------|
| `--source`     | `webcam`             | `webcam`, a path to a video file, or a path to an image file  |
| `--method`     | `classical`          | `classical`, `yolo`, or `both`                                 |
| `--weights`    | `yolov8n_fire.pt`    | Path to YOLOv8 weights trained for fire/smoke                 |
| `--conf`       | `0.35`               | YOLO confidence threshold                                      |
| `--cam-index`  | `0`                  | Webcam device index                                             |
| `--output`     | `None`               | Path to save the annotated image/video                         |
| `--no-display` | off                  | Disable the live preview window                                 |

Press **`q`** or **Esc** to stop a live/video stream.

## How it works

### Classical detector (`classical_detector.py`)
1. Converts each frame to HSV and thresholds two hue ranges that cover
   red/orange/yellow flame colors.
2. Thresholds a separate low-saturation, mid-to-bright range for
   grayish-white smoke, and suppresses high-edge-density regions (smoke is
   soft/blurred, unlike most textured backgrounds).
3. Runs background subtraction (`cv2.createBackgroundSubtractorMOG2`) and
   uses motion to confirm smoke (which drifts) and reinforce fire (which
   flickers), without requiring motion for fire so a static flame is still
   caught on the very first frame.
4. Cleans masks with morphological open/close, extracts contours, and
   filters by area (too small = noise, more than half the frame = probably
   just a plain-colored background, not a real plume).

This needs no training and works out of the box, but — like any color-based
method — it can be fooled by fire-colored or smoke-colored objects that
aren't actually fire/smoke (e.g. an orange jacket, a gray wall), especially
on single still images where there's no motion to help disambiguate. Treat
it as a fast first-pass filter, not a certified detector.

### YOLO detector (`yolo_detector.py`)
A thin wrapper around [Ultralytics YOLOv8](https://docs.ultralytics.com/)
that runs inference and returns bounding boxes with class labels and
confidence scores. Far more robust than the classical method, but only as
good as the dataset it was trained on.

## Getting YOLO weights

The stock COCO-pretrained `yolov8n.pt` does **not** include fire/smoke
classes — you need weights trained specifically for this task. Two options:

**Option A — use a public fire/smoke dataset and train your own:**
```bash
pip install ultralytics
yolo detect train data=fire_smoke.yaml model=yolov8n.pt epochs=100 imgsz=640
```
Good public datasets to point `data=` at (search these on Roboflow
Universe or Kaggle, export in YOLOv8 format):
- "Fire and Smoke Detection" / "Fire Detection" datasets on Roboflow Universe
- Kaggle's "Fire and Smoke Detection" datasets

After training, copy `runs/detect/train/weights/best.pt` to the project
root (or pass its path via `--weights`).

**Option B — download a community-trained checkpoint** from Roboflow
Universe or Hugging Face (search "fire smoke detection YOLOv8") and point
`--weights` at the downloaded `.pt` file.

Model weights are intentionally excluded from this repo via `.gitignore`
(they're large binaries) — host them as a GitHub Release asset, on
Hugging Face, or with Git LFS if you want to distribute your trained model.

## Project structure

```
fire-smoke-detection/
├── main.py                # CLI entry point
├── classical_detector.py  # HSV + motion based detector
├── yolo_detector.py       # YOLOv8 wrapper
├── utils.py                # Drawing, FPS counter, alert logging
├── requirements.txt
├── LICENSE
└── README.md
```

## Limitations & next steps

- Classical detection is sensitive to lighting and can false-positive on
  fire/smoke-colored objects; it's best used as a fast pre-filter or
  combined with YOLO (`--method both`).
- No temporal smoothing/tracking yet — each frame is detected independently,
  so a real alerting system should require N consecutive positive frames
  before triggering an alarm to reduce flicker/false alarms.
- No notification integration (email/SMS/webhook) is included; `log_alert()`
  in `utils.py` is the natural place to add one.

## License

MIT — see [LICENSE](LICENSE).
