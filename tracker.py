"""
Self-contained SORT (Simple Online and Realtime Tracking) implementation.

Uses a constant-velocity linear Kalman filter implemented directly with NumPy
and optimal bipartite assignment via ``scipy.optimize.linear_sum_assignment``.
Zero dependency on external legacy packages such as ``filterpy``.

Author: Vaibhav Verma
Project: CodeAlpha_ObjectDetectionAndTracking (CodeAlpha AI Internship - Task 4)
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def _bbox_to_z(bbox: np.ndarray) -> np.ndarray:
    """Convert [x1, y1, x2, y2] bounding box to Kalman measurement [cx, cy, s, r]."""
    w = max(float(bbox[2] - bbox[0]), 1e-6)
    h = max(float(bbox[3] - bbox[1]), 1e-6)
    cx = float(bbox[0]) + 0.5 * w
    cy = float(bbox[1]) + 0.5 * h
    s = w * h
    r = w / h
    return np.array([[cx], [cy], [s], [r]], dtype=np.float64)


def _x_to_bbox(x: np.ndarray) -> np.ndarray:
    """Convert Kalman state [cx, cy, s, r, ...] back to [x1, y1, x2, y2]."""
    s = max(float(x[2, 0]), 1e-6)
    r = max(float(x[3, 0]), 1e-6)
    w = np.sqrt(s * r)
    h = s / max(w, 1e-6)
    cx = float(x[0, 0])
    cy = float(x[1, 0])
    return np.array(
        [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h],
        dtype=np.float64,
    )


def iou_batch(bb_test: np.ndarray, bb_gt: np.ndarray) -> np.ndarray:
    """
    Compute pairwise Intersection-over-Union (IoU) between two sets of boxes.

    Args:
        bb_test: Array of shape (N, 4+) with [x1, y1, x2, y2, ...].
        bb_gt: Array of shape (M, 4+) with [x1, y1, x2, y2, ...].

    Returns:
        IoU matrix of shape (N, M).
    """
    if len(bb_test) == 0 or len(bb_gt) == 0:
        return np.zeros((len(bb_test), len(bb_gt)), dtype=np.float64)

    bb_test = np.asarray(bb_test, dtype=np.float64)[:, :4]
    bb_gt = np.asarray(bb_gt, dtype=np.float64)[:, :4]

    xx1 = np.maximum(bb_test[:, 0:1], bb_gt[:, 0:1].T)
    yy1 = np.maximum(bb_test[:, 1:2], bb_gt[:, 1:2].T)
    xx2 = np.minimum(bb_test[:, 2:3], bb_gt[:, 2:3].T)
    yy2 = np.minimum(bb_test[:, 3:4], bb_gt[:, 3:4].T)

    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    intersection = w * h

    area_test = np.maximum(0.0, bb_test[:, 2] - bb_test[:, 0]) * np.maximum(
        0.0, bb_test[:, 3] - bb_test[:, 1]
    )
    area_gt = np.maximum(0.0, bb_gt[:, 2] - bb_gt[:, 0]) * np.maximum(
        0.0, bb_gt[:, 3] - bb_gt[:, 1]
    )

    union = area_test[:, None] + area_gt[None, :] - intersection
    return np.where(union > 0.0, intersection / union, 0.0)


class KalmanBoxTracker:
    """
    Tracks an individual bounding box using a 7-state constant-velocity Kalman filter.

    State vector x = [cx, cy, s, r, vx, vy, vs]^T
      - cx, cy: bounding box center coordinates
      - s: bounding box area (w * h)
      - r: bounding box aspect ratio (w / h)
      - vx, vy, vs: first-order velocities of cx, cy, and s
    """

    # Constant-velocity transition matrix (7x7)
    _F = np.array(
        [
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1],
        ],
        dtype=np.float64,
    )

    # Measurement matrix mapping state -> [cx, cy, s, r] (4x7)
    _H = np.array(
        [
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
        ],
        dtype=np.float64,
    )

    # Measurement noise covariance (4x4)
    _R = np.diag([1.0, 1.0, 10.0, 10.0]).astype(np.float64)

    # Process noise covariance (7x7)
    _Q = np.diag([1.0, 1.0, 1.0, 1.0, 0.01, 0.01, 0.0001]).astype(np.float64)

    _I7 = np.eye(7, dtype=np.float64)

    def __init__(
        self,
        bbox: np.ndarray,
        track_id: int,
        score: float = 1.0,
        class_id: int = -1,
    ) -> None:
        """Initialize a Kalman tracker from an initial detection."""
        self.id = int(track_id)
        self.score = float(score)
        self.class_id = int(class_id)

        self.x = np.zeros((7, 1), dtype=np.float64)
        self.x[:4] = _bbox_to_z(bbox)

        # High initial uncertainty on unobservable velocities
        self.P = np.diag([10.0, 10.0, 10.0, 10.0, 10000.0, 10000.0, 10000.0]).astype(
            np.float64
        )

        self.time_since_update = 0
        self.hits = 1
        self.hit_streak = 1
        self.age = 0
        self.history: list[np.ndarray] = []

    def predict(self) -> np.ndarray:
        """Advance the state by one time step and return the predicted [x1, y1, x2, y2]."""
        # Guard against negative predicted area (s + vs <= 0)
        if self.x[6, 0] + self.x[2, 0] <= 0.0:
            self.x[6, 0] = 0.0

        self.x = self._F @ self.x
        self.P = self._F @ self.P @ self._F.T + self._Q

        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1

        predicted_box = _x_to_bbox(self.x)
        self.history.append(predicted_box)
        return predicted_box

    def update(
        self,
        bbox: np.ndarray,
        score: float | None = None,
        class_id: int | None = None,
    ) -> None:
        """Update the Kalman state with a matched detection."""
        self.time_since_update = 0
        self.history.clear()
        self.hits += 1
        self.hit_streak += 1

        if score is not None:
            self.score = float(score)
        if class_id is not None:
            self.class_id = int(class_id)

        z = _bbox_to_z(bbox)
        y = z - (self._H @ self.x)
        S = self._H @ self.P @ self._H.T + self._R
        K = np.linalg.solve(S.T, (self.P @ self._H.T).T).T

        self.x = self.x + (K @ y)
        I_KH = self._I7 - (K @ self._H)
        # Joseph-form covariance update for numerical stability
        self.P = I_KH @ self.P @ I_KH.T + K @ self._R @ K.T

    def get_state(self) -> np.ndarray:
        """Return current bounding box estimate as [x1, y1, x2, y2]."""
        return _x_to_bbox(self.x)


def associate_detections_to_trackers(
    detections: np.ndarray,
    trackers: np.ndarray,
    iou_threshold: float = 0.3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Match detections to predicted tracker boxes using Hungarian assignment on IoU.

    Returns:
        matches: (K, 2) array of (detection_idx, tracker_idx) pairs.
        unmatched_detections: 1D array of unmatched detection indices.
        unmatched_trackers: 1D array of unmatched tracker indices.
    """
    if len(trackers) == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.arange(len(detections), dtype=int),
            np.empty((0,), dtype=int),
        )
    if len(detections) == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.empty((0,), dtype=int),
            np.arange(len(trackers), dtype=int),
        )

    iou_matrix = iou_batch(detections, trackers)
    row_ind, col_ind = linear_sum_assignment(-iou_matrix)

    matches = []
    matched_det = set()
    matched_trk = set()
    for d_idx, t_idx in zip(row_ind, col_ind):
        if iou_matrix[d_idx, t_idx] >= iou_threshold:
            matches.append([d_idx, t_idx])
            matched_det.add(int(d_idx))
            matched_trk.add(int(t_idx))

    unmatched_detections = np.array(
        [i for i in range(len(detections)) if i not in matched_det], dtype=int
    )
    unmatched_trackers = np.array(
        [i for i in range(len(trackers)) if i not in matched_trk], dtype=int
    )

    if matches:
        return np.array(matches, dtype=int), unmatched_detections, unmatched_trackers
    return np.empty((0, 2), dtype=int), unmatched_detections, unmatched_trackers


class Sort:
    """
    Simple Online and Realtime Tracking (SORT) multi-object tracker.

    Args:
        max_age: Maximum frames to keep a track alive without a matched detection.
        min_hits: Minimum consecutive hits before a track is reported (after startup).
        iou_threshold: Minimum IoU required to match a detection to an existing track.
    """

    def __init__(
        self,
        max_age: int = 15,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
    ) -> None:
        if max_age < 1:
            raise ValueError("max_age must be >= 1")
        if min_hits < 1:
            raise ValueError("min_hits must be >= 1")
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be between 0.0 and 1.0")

        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self.iou_threshold = float(iou_threshold)
        self.trackers: list[KalmanBoxTracker] = []
        self.frame_count = 0
        self._next_id = 1

    def reset(self) -> None:
        """Reset all active tracks, frame counter, and ID sequence."""
        self.trackers.clear()
        self.frame_count = 0
        self._next_id = 1

    def update(self, detections: np.ndarray | list[list[float]] | None = None) -> np.ndarray:
        """
        Update tracker state for the current frame.

        Args:
            detections: Array-like of shape (N, 4), (N, 5), or (N, 6):
                - [x1, y1, x2, y2]
                - [x1, y1, x2, y2, score]
                - [x1, y1, x2, y2, score, class_id]

        Returns:
            Array of shape (M, 7) with rows [x1, y1, x2, y2, track_id, score, class_id].
        """
        self.frame_count += 1

        if detections is None or len(detections) == 0:
            dets = np.empty((0, 6), dtype=np.float64)
        else:
            raw = np.asarray(detections, dtype=np.float64)
            if raw.ndim == 1:
                raw = raw.reshape(1, -1)
            if raw.shape[1] < 4:
                raise ValueError("Each detection must have at least 4 coordinates [x1, y1, x2, y2]")
            dets = np.zeros((raw.shape[0], 6), dtype=np.float64)
            dets[:, :4] = raw[:, :4]
            dets[:, 4] = raw[:, 4] if raw.shape[1] >= 5 else 1.0
            dets[:, 5] = raw[:, 5] if raw.shape[1] >= 6 else -1.0

        # Predict new locations for existing tracks and prune invalid states
        predicted_boxes = []
        valid_trackers: list[KalmanBoxTracker] = []
        for trk in self.trackers:
            pos = trk.predict()
            if not np.any(np.isnan(pos)):
                valid_trackers.append(trk)
                predicted_boxes.append(pos)
        self.trackers = valid_trackers

        trk_array = (
            np.asarray(predicted_boxes, dtype=np.float64)
            if predicted_boxes
            else np.empty((0, 4), dtype=np.float64)
        )

        matches, unmatched_dets, _ = associate_detections_to_trackers(
            dets[:, :4], trk_array, self.iou_threshold
        )

        for d_idx, t_idx in matches:
            det = dets[d_idx]
            self.trackers[t_idx].update(
                det[:4], score=float(det[4]), class_id=int(det[5])
            )

        for d_idx in unmatched_dets:
            det = dets[d_idx]
            self.trackers.append(
                KalmanBoxTracker(
                    bbox=det[:4],
                    track_id=self._next_id,
                    score=float(det[4]),
                    class_id=int(det[5]),
                )
            )
            self._next_id += 1

        # Collect active confirmed tracks and prune expired ones
        outputs = []
        surviving: list[KalmanBoxTracker] = []
        for trk in self.trackers:
            if trk.time_since_update <= self.max_age:
                surviving.append(trk)

            if trk.time_since_update < 1 and (
                trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits
            ):
                box = trk.get_state()
                outputs.append(
                    [
                        box[0],
                        box[1],
                        box[2],
                        box[3],
                        float(trk.id),
                        trk.score,
                        float(trk.class_id),
                    ]
                )

        self.trackers = surviving
        if outputs:
            return np.asarray(outputs, dtype=np.float64)
        return np.empty((0, 7), dtype=np.float64)
