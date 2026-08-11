#!/usr/bin/env python3
"""
main.py
Fire & Smoke Detection using Computer Vision.

Supports two detection methods (usable separately or together):
  - "classical": HSV color + motion based detection, no training required.
  - "yolo":       YOLOv8 deep-learning detection, requires trained weights.

Supports three input sources:
  - webcam
  - video file
  - single image

Examples
--------
    python main.py --source webcam --method classical
    python main.py --source samples/fire_test.mp4 --method both --weights yolov8n_fire.pt
    python main.py --source samples/fire.jpg --method yolo --weights yolov8n_fire.pt --output out.jpg
"""
import argparse
import os
import sys

import cv2

from classical_detector import ClassicalFireSmokeDetector
from utils import draw_detections, FPSCounter, log_alert

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def parse_args():
    parser = argparse.ArgumentParser(description="Fire & Smoke Detection (Classical + YOLOv8)")
    parser.add_argument(
        "--source", default="webcam", help="'webcam', a video file path, or an image file path"
    )
    parser.add_argument(
        "--method",
        choices=["classical", "yolo", "both"],
        default="classical",
        help="Detection method to use (default: classical)",
    )
    parser.add_argument(
        "--weights",
        default="yolov8n_fire.pt",
        help="Path to YOLOv8 weights trained for fire/smoke (only used with --method yolo/both)",
    )
    parser.add_argument("--conf", type=float, default=0.35, help="YOLO confidence threshold")
    parser.add_argument("--cam-index", type=int, default=0, help="Webcam device index")
    parser.add_argument(
        "--output", default=None, help="Optional path to save the annotated video/image"
    )
    parser.add_argument(
        "--no-display", action="store_true", help="Disable the live preview window"
    )
    return parser.parse_args()


def build_detectors(args):
    classical, yolo = None, None
    if args.method in ("classical", "both"):
        classical = ClassicalFireSmokeDetector()
    if args.method in ("yolo", "both"):
        from yolo_detector import YoloFireSmokeDetector  # lazy import: only needed for this path

        if not os.path.isfile(args.weights):
            print(
                f"[WARN] YOLO weights not found at '{args.weights}'. "
                f"See README.md for how to get/train fire-smoke weights."
            )
        yolo = YoloFireSmokeDetector(weights_path=args.weights, conf_threshold=args.conf)
    return classical, yolo


def run_on_frame(frame, classical, yolo):
    detections = []
    if classical is not None:
        detections += classical.detect(frame)
    if yolo is not None:
        detections += yolo.detect(frame)
    return detections


def process_image(path, classical, yolo, args):
    frame = cv2.imread(path)
    if frame is None:
        print(f"[ERROR] Could not read image: {path}")
        sys.exit(1)

    detections = run_on_frame(frame, classical, yolo)
    draw_detections(frame, detections)
    log_alert(detections, source_label=os.path.basename(path))

    if args.output:
        cv2.imwrite(args.output, frame)
        print(f"[INFO] Saved annotated image to {args.output}")

    if not args.no_display:
        cv2.imshow("Fire & Smoke Detection", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def process_stream(source, classical, yolo, args):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video source: {source}")
        sys.exit(1)

    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = cap.get(cv2.CAP_PROP_FPS) or 20
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    fps_counter = FPSCounter()
    label = "webcam" if source == args.cam_index else os.path.basename(str(source))

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            detections = run_on_frame(frame, classical, yolo)
            draw_detections(frame, detections)
            log_alert(detections, source_label=label)

            fps = fps_counter.tick()
            cv2.putText(
                frame, f"FPS: {fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
            )

            if writer is not None:
                writer.write(frame)

            if not args.no_display:
                cv2.imshow("Fire & Smoke Detection", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):  # 'q' or ESC
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


def main():
    args = parse_args()
    classical, yolo = build_detectors(args)

    if args.source == "webcam":
        process_stream(args.cam_index, classical, yolo, args)
    elif args.source.lower().endswith(IMAGE_EXTENSIONS):
        process_image(args.source, classical, yolo, args)
    elif os.path.isfile(args.source):
        process_stream(args.source, classical, yolo, args)
    else:
        print(f"[ERROR] Source not found: {args.source}")
        sys.exit(1)


if __name__ == "__main__":
    main()
