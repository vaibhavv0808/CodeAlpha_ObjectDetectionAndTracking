"""
Real-Time Object Detection and Tracking CLI using YOLOv8 and SORT.

Supports live webcam feeds (--source 0) or video files (--source video.mp4),
adjustable confidence thresholding (--conf), and annotated video export (--save).

Author: Vaibhav Verma
Project: CodeAlpha_ObjectDetectionAndTracking (CodeAlpha AI Internship - Task 4)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from tracker import Sort


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Real-time object detection and tracking with YOLOv8 and SORT."
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Video source: camera index (e.g. '0') or path to video file (default: '0').",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.4,
        help="Detection confidence threshold between 0.0 and 1.0 (default: 0.4).",
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Optional output file path to save annotated video (e.g. 'output.mp4').",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="YOLOv8 model weights path or name (default: 'yolov8n.pt').",
    )
    parser.add_argument(
        "--max-age",
        type=int,
        default=15,
        help="Maximum missed frames before dropping a track (default: 15).",
    )
    parser.add_argument(
        "--min-hits",
        type=int,
        default=3,
        help="Minimum hits before displaying a new track (default: 3).",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.3,
        help="IoU threshold for SORT Hungarian matching (default: 0.3).",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable OpenCV preview window (useful for headless processing with --save).",
    )
    return parser.parse_args()


def get_track_color(track_id: int) -> tuple[int, int, int]:
    """Generate a deterministic, high-contrast BGR color for a given track ID."""
    hue = (track_id * 47) % 180
    hsv = np.uint8([[[hue, 220, 240]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def resolve_source(source_arg: str) -> int | str:
    """Convert numeric camera index strings to integers; keep file/stream paths as strings."""
    return int(source_arg) if source_arg.isdigit() else source_arg


def draw_hud(
    frame: np.ndarray,
    active_count: int,
    unique_count: int,
    fps: float,
) -> None:
    """Draw a semi-transparent HUD showing active tracks, total IDs, and FPS."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (12, 12), (310, 96), (18, 22, 30), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.rectangle(frame, (12, 12), (310, 96), (72, 149, 239), 1)

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}  |  Active: {active_count}",
        (24, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (240, 244, 248),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Unique IDs Seen: {unique_count}",
        (24, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (130, 220, 255),
        1,
        cv2.LINE_AA,
    )


def draw_tracked_object(
    frame: np.ndarray,
    box: np.ndarray,
    track_id: int,
    label: str,
    conf: float,
) -> None:
    """Draw a color-coded bounding box and label badge for a tracked object."""
    h, w = frame.shape[:2]
    x1 = max(0, min(int(round(box[0])), w - 1))
    y1 = max(0, min(int(round(box[1])), h - 1))
    x2 = max(0, min(int(round(box[2])), w - 1))
    y2 = max(0, min(int(round(box[3])), h - 1))

    color = get_track_color(track_id)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    caption = f"ID: {track_id} | {label} {conf * 100:.0f}%"
    (text_w, text_h), baseline = cv2.getTextSize(
        caption, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
    )
    badge_top = max(0, y1 - text_h - baseline - 8)
    badge_bottom = badge_top + text_h + baseline + 8
    badge_right = min(w - 1, x1 + text_w + 10)

    cv2.rectangle(frame, (x1, badge_top), (badge_right, badge_bottom), color, -1)
    cv2.putText(
        frame,
        caption,
        (x1 + 5, badge_bottom - baseline - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (15, 15, 20),
        2,
        cv2.LINE_AA,
    )


def run() -> int:
    """Run the real-time YOLOv8 + SORT detection and tracking pipeline."""
    args = parse_args()

    if not 0.0 <= args.conf <= 1.0:
        print("Error: --conf must be between 0.0 and 1.0", file=sys.stderr)
        return 1

    source = resolve_source(args.source)
    if isinstance(source, str) and not source.startswith(("rtsp://", "http://", "https://")):
        if not Path(source).exists():
            print(f"Error: Video file not found: {source}", file=sys.stderr)
            return 1

    print(f"Loading YOLOv8 model ({args.model})...")
    model = YOLO(args.model)
    tracker = Sort(
        max_age=args.max_age,
        min_hits=args.min_hits,
        iou_threshold=args.iou_threshold,
    )

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Unable to open video source '{args.source}'.", file=sys.stderr)
        return 1

    writer: cv2.VideoWriter | None = None
    seen_ids: set[int] = set()
    ema_fps = 0.0
    prev_time = time.perf_counter()

    try:
        if args.save:
            out_path = Path(args.save)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            src_fps = cap.get(cv2.CAP_PROP_FPS)
            out_fps = src_fps if src_fps and src_fps > 1.0 else 30.0
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, out_fps, (width, height))
            if not writer.isOpened():
                print(
                    f"Error: Could not open output video writer for '{args.save}'.",
                    file=sys.stderr,
                )
                return 1
            print(f"Saving annotated output to: {out_path}")

        print("Starting detection and tracking. Press 'q' to quit.")
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame, conf=args.conf, verbose=False)
            detections = []
            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy()
                for box, score, cls_id in zip(xyxy, confs, clss):
                    detections.append(
                        [box[0], box[1], box[2], box[3], float(score), float(cls_id)]
                    )

            tracks = tracker.update(detections)

            for trk in tracks:
                track_id = int(trk[4])
                score = float(trk[5])
                cls_id = int(trk[6])
                label = (
                    model.names.get(cls_id, f"class_{cls_id}")
                    if isinstance(model.names, dict)
                    else str(cls_id)
                )
                seen_ids.add(track_id)
                draw_tracked_object(frame, trk[:4], track_id, label, score)

            now = time.perf_counter()
            inst_fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            ema_fps = inst_fps if ema_fps == 0.0 else (0.85 * ema_fps + 0.15 * inst_fps)

            draw_hud(frame, len(tracks), len(seen_ids), ema_fps)

            if writer is not None:
                writer.write(frame)

            if not args.no_display:
                cv2.imshow("CodeAlpha - YOLOv8 + SORT Object Tracking", frame)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    print(f"Done. Total unique object IDs tracked: {len(seen_ids)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
