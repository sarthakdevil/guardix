"""Adaptive YOLO + Optical Flow Computer Vision Engine for Conveyor Belt Monitoring.

Zero hardcoded video-specific ROIs, area thresholds, or peak distances.
Automatically:
1. Detects and tracks objects using YOLOv8 + ByteTrack (excluding background people).
2. Learns the active conveyor belt corridor and travel direction from live motion.
3. Measures belt speed via CLAHE-normalized Farneback optical flow on the belt surface.
4. Computes per-object speed (cm/s, m/s) and total objects crossing the virtual line.
"""

from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).parent / ".yolo_config"))

import cv2
import numpy as np

if not hasattr(cv2, "imshow"):
    cv2.imshow = lambda *args, **kwargs: None

from ultralytics import YOLO


DirectionMode = Literal["auto", "left_to_right", "right_to_left", "top_to_bottom", "bottom_to_top"]


@dataclass
class EngineConfig:
    direction: DirectionMode = "auto"
    pixels_per_meter: float = 420.0
    line_pos_frac: float = 0.50
    conf_threshold: float = 0.15


@dataclass
class TrackState:
    track_id: int
    label: str
    centroid: tuple[float, float]
    bbox: tuple[int, int, int, int]  # x, y, w, h
    history: deque = field(default_factory=lambda: deque(maxlen=15))
    speed_px_s: float = 0.0
    speed_cm_s: float = 0.0
    speed_m_s: float = 0.0
    counted: bool = False
    last_side: int = 0
    hits: int = 1
    last_seen_frame: int = 0


class ConveyorCVEngine:
    """Detective, zero-preset real-time conveyor belt CV engine."""

    def __init__(
        self,
        config: EngineConfig | None = None,
        fps: float = 30.0,
        model_path: str = "yolov8n.pt",
    ) -> None:
        self.config = config or EngineConfig()
        self.fps = max(1.0, float(fps))
        self.model = YOLO(model_path)
        self.clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))

        self.prev_flow_gray: np.ndarray | None = None
        self.belt_activity_map: np.ndarray | None = None
        self.motion_vec_ema = np.array([0.0, 0.0], dtype=np.float32)
        self.detected_direction: str = "left_to_right"

        self.belt_speed_px_frame: float = 0.0
        self.belt_speed_cm_s: float = 0.0
        self.belt_speed_m_s: float = 0.0
        self.belt_state: str = "INITIALIZING"
        self.flow_samples: list[tuple[int, int, float, float]] = []

        self.tracks: dict[int, TrackState] = {}
        self.total_passed: int = 0
        self.counted_ids: set[int] = set()
        self.recent_passed: deque[dict] = deque(maxlen=25)
        self.frame_idx: int = 0
        self.flash_frames: int = 0

    def reset(self) -> None:
        """Reset all tracking, counters, and learned belt corridor state."""
        self.prev_flow_gray = None
        self.belt_activity_map = None
        self.motion_vec_ema[:] = 0.0
        self.detected_direction = "left_to_right"
        self.belt_speed_px_frame = 0.0
        self.belt_speed_cm_s = 0.0
        self.belt_speed_m_s = 0.0
        self.belt_state = "INITIALIZING"
        self.flow_samples.clear()
        self.tracks.clear()
        self.total_passed = 0
        self.counted_ids.clear()
        self.recent_passed.clear()
        self.frame_idx = 0
        self.flash_frames = 0
        # Reset ByteTrack predictor state cleanly
        if hasattr(self.model, "predictor") and self.model.predictor is not None:
            self.model.predictor.trackers = []

    def _active_direction(self) -> str:
        if self.config.direction != "auto":
            return self.config.direction
        return self.detected_direction

    def _is_horizontal(self) -> bool:
        return self._active_direction() in ("left_to_right", "right_to_left")

    def _travel_sign(self) -> float:
        return 1.0 if self._active_direction() in ("left_to_right", "top_to_bottom") else -1.0

    def _update_auto_direction(self, dx_samples: list[float], dy_samples: list[float]) -> None:
        if not dx_samples:
            return
        med_dx = float(np.median(dx_samples))
        med_dy = float(np.median(dy_samples))
        if np.hypot(med_dx, med_dy) < 0.35:
            return
        self.motion_vec_ema = 0.85 * self.motion_vec_ema + 0.15 * np.array([med_dx, med_dy], dtype=np.float32)
        ax, ay = float(self.motion_vec_ema[0]), float(self.motion_vec_ema[1])
        if abs(ax) >= abs(ay):
            self.detected_direction = "left_to_right" if ax >= 0 else "right_to_left"
        else:
            self.detected_direction = "top_to_bottom" if ay >= 0 else "bottom_to_top"

    def _estimate_belt_speed(self, frame: np.ndarray, object_boxes: list[tuple[int, int, int, int]]) -> None:
        """Estimate belt speed from optical flow inside the auto-learned moving corridor."""
        h, w = frame.shape[:2]
        fw, fh = 320, 180
        sx_scale, sy_scale = fw / w, fh / h

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (fw, fh), interpolation=cv2.INTER_AREA)
        small_clahe = self.clahe.apply(small)

        if self.prev_flow_gray is None:
            self.prev_flow_gray = small_clahe
            self.belt_activity_map = np.zeros((fh, fw), dtype=np.float32)
            self.belt_state = "INITIALIZING"
            return

        flow = cv2.calcOpticalFlowFarneback(
            self.prev_flow_gray,
            small_clahe,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        self.prev_flow_gray = small_clahe

        # Build object exclusion mask at flow resolution
        obj_mask = np.zeros((fh, fw), dtype=np.uint8)
        for bx, by, bw, bh in object_boxes:
            x1 = max(0, int(bx * sx_scale) - 3)
            y1 = max(0, int(by * sy_scale) - 3)
            x2 = min(fw, int((bx + bw) * sx_scale) + 3)
            y2 = min(fh, int((by + bh) * sy_scale) + 3)
            obj_mask[y1:y2, x1:x2] = 255

        # Update sustained motion corridor map (learns where the conveyor belt is!)
        mag = np.hypot(flow[:, :, 0], flow[:, :, 1])
        active_now = ((mag > 0.35) | (obj_mask > 0)).astype(np.float32)
        if self.belt_activity_map is None:
            self.belt_activity_map = active_now
        else:
            self.belt_activity_map = 0.96 * self.belt_activity_map + 0.04 * active_now

        corridor = self.belt_activity_map > 0.14
        bare_belt = corridor & (obj_mask == 0)
        if np.sum(bare_belt) < 120:
            bare_belt = obj_mask == 0

        horiz = self._is_horizontal()
        sign = self._travel_sign()
        axis_idx = 0 if horiz else 1
        scale_factor = (1.0 / sx_scale) if horiz else (1.0 / sy_scale)

        raw_axis_flow = flow[:, :, axis_idx][bare_belt] * scale_factor * sign
        if raw_axis_flow.size == 0:
            return

        moving = raw_axis_flow[raw_axis_flow > 0.30]
        if moving.size >= 0.10 * raw_axis_flow.size:
            median_px_frame = float(np.median(moving))
        else:
            median_px_frame = 0.0

        alpha = 0.28
        self.belt_speed_px_frame = (1.0 - alpha) * self.belt_speed_px_frame + alpha * median_px_frame
        if abs(self.belt_speed_px_frame) < 0.22:
            self.belt_speed_px_frame = 0.0

        px_s = max(0.0, self.belt_speed_px_frame * self.fps)
        m_s = px_s / max(1.0, self.config.pixels_per_meter)
        cm_s = m_s * 100.0

        self.belt_speed_m_s = m_s
        self.belt_speed_cm_s = cm_s

        if cm_s < 1.2:
            self.belt_state = "STOPPED"
        elif cm_s < 7.0:
            self.belt_state = "SLOW"
        else:
            self.belt_state = "RUNNING"

        # Sample flow vectors inside the learned belt corridor for visual HUD
        self.flow_samples.clear()
        for sy in range(18, fh, 26):
            for sx in range(20, fw, 36):
                if bare_belt[sy, sx]:
                    fx_val = float(flow[sy, sx, 0]) / sx_scale
                    fy_val = float(flow[sy, sx, 1]) / sy_scale
                    if np.hypot(fx_val, fy_val) > 0.35:
                        self.flow_samples.append((int(sx / sx_scale), int(sy / sy_scale), fx_val, fy_val))

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        """Run YOLO+ByteTrack detection, auto-corridor optical flow, and counting."""
        self.frame_idx += 1
        h, w = frame.shape[:2]

        # Run YOLOv8 + ByteTrack (ignore class 0 = person so workers/diners are excluded)
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.config.conf_threshold,
            imgsz=416,
            verbose=False,
        )

        object_boxes: list[tuple[int, int, int, int]] = []
        dx_samples: list[float] = []
        dy_samples: list[float] = []

        horiz = self._is_horizontal()
        sign = self._travel_sign()
        line_coord = (w * self.config.line_pos_frac) if horiz else (h * self.config.line_pos_frac)

        res = results[0]
        if res.boxes is not None and res.boxes.id is not None:
            boxes_xyxy = res.boxes.xyxy.cpu().numpy()
            track_ids = res.boxes.id.int().cpu().tolist()
            classes = res.boxes.cls.int().cpu().tolist()

            for xyxy, tid, cls_id in zip(boxes_xyxy, track_ids, classes):
                if cls_id == 0:  # ignore 'person'
                    continue
                x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
                bw, bh = max(1, x2 - x1), max(1, y2 - y1)
                # Ignore huge background false positives (>45% of frame)
                if bw * bh > 0.45 * w * h:
                    continue

                cx = x1 + bw * 0.5
                cy = y1 + bh * 0.5
                label = self.model.names.get(cls_id, "object")
                object_boxes.append((x1, y1, bw, bh))

                if tid not in self.tracks:
                    pos_axis = cx if horiz else cy
                    side = 1 if (pos_axis - line_coord) * sign >= 0 else -1
                    tr = TrackState(
                        track_id=tid,
                        label=label,
                        centroid=(cx, cy),
                        bbox=(x1, y1, bw, bh),
                        last_side=side,
                        last_seen_frame=self.frame_idx,
                    )
                    tr.history.append((self.frame_idx, cx, cy))
                    self.tracks[tid] = tr
                else:
                    tr = self.tracks[tid]
                    prev_cx, prev_cy = tr.centroid
                    dx_samples.append(cx - prev_cx)
                    dy_samples.append(cy - prev_cy)

                    tr.label = label
                    tr.centroid = (cx, cy)
                    tr.bbox = (x1, y1, bw, bh)
                    tr.hits += 1
                    tr.last_seen_frame = self.frame_idx
                    tr.history.append((self.frame_idx, cx, cy))

                    if len(tr.history) >= 2:
                        f0, hx0, hy0 = tr.history[0]
                        f1, hx1, hy1 = tr.history[-1]
                        dt = max(1, f1 - f0) / self.fps
                        disp = float(np.hypot(hx1 - hx0, hy1 - hy0))
                        inst_px_s = disp / dt
                        if inst_px_s < 8.0:
                            inst_px_s = 0.0
                        tr.speed_px_s = 0.65 * tr.speed_px_s + 0.35 * inst_px_s
                        tr.speed_m_s = tr.speed_px_s / max(1.0, self.config.pixels_per_meter)
                        tr.speed_cm_s = tr.speed_m_s * 100.0

                    pos_axis = cx if horiz else cy
                    curr_side = 1 if (pos_axis - line_coord) * sign >= 0 else -1
                    if (
                        not tr.counted
                        and tr.hits >= 3
                        and tr.last_side == -1
                        and curr_side == 1
                        and tid not in self.counted_ids
                    ):
                        tr.counted = True
                        self.counted_ids.add(tid)
                        self.total_passed += 1
                        self.flash_frames = 6
                        self.recent_passed.appendleft(
                            {
                                "id": tid,
                                "label": tr.label,
                                "speed_cm_s": round(tr.speed_cm_s, 1),
                                "speed_m_s": round(tr.speed_m_s, 3),
                                "timestamp": time.strftime("%H:%M:%S"),
                            }
                        )
                    tr.last_side = curr_side

        # Prune old tracks
        for tid in list(self.tracks.keys()):
            if self.frame_idx - self.tracks[tid].last_seen_frame > 25:
                del self.tracks[tid]

        self._update_auto_direction(dx_samples, dy_samples)
        self._estimate_belt_speed(frame, object_boxes)

        annotated = self._render_overlay(frame, line_coord, horiz)

        active_list = [
            {
                "id": tr.track_id,
                "label": tr.label,
                "speed_cm_s": round(tr.speed_cm_s, 1),
                "speed_m_s": round(tr.speed_m_s, 3),
                "counted": tr.counted,
                "bbox": tr.bbox,
            }
            for tr in sorted(self.tracks.values(), key=lambda t: t.track_id)
            if (self.frame_idx - tr.last_seen_frame) <= 2 and tr.hits >= 2
        ]

        telemetry = {
            "total_passed": self.total_passed,
            "belt_speed_cm_s": round(self.belt_speed_cm_s, 1),
            "belt_speed_m_s": round(self.belt_speed_m_s, 3),
            "belt_state": self.belt_state,
            "detected_direction": self._active_direction(),
            "active_objects": active_list,
            "recent_passed": list(self.recent_passed)[:12],
            "frame_idx": self.frame_idx,
            "fps": round(self.fps, 1),
        }
        return annotated, telemetry

    def _render_overlay(self, frame: np.ndarray, line_coord: float, horiz: bool) -> np.ndarray:
        out = frame.copy()
        h, w = out.shape[:2]

        # Belt optical flow vectors
        for px, py, fx_val, fy_val in self.flow_samples:
            ex = int(px + fx_val * 4.5)
            ey = int(py + fy_val * 4.5)
            cv2.arrowedLine(out, (px, py), (ex, ey), (0, 210, 170), 1, tipLength=0.35)

        # Virtual counting line
        line_color = (0, 255, 140) if self.flash_frames > 0 else (0, 215, 255)
        if self.flash_frames > 0:
            self.flash_frames -= 1
        lc = int(round(line_coord))
        if horiz:
            cv2.line(out, (lc, 0), (lc, h - 42), line_color, 2)
        else:
            cv2.line(out, (0, lc), (w, lc), line_color, 2)

        # Active YOLO tracked objects
        for tr in self.tracks.values():
            if (self.frame_idx - tr.last_seen_frame) > 2 or tr.hits < 2:
                continue
            bx, by, bw, bh = tr.bbox
            color = (80, 230, 120) if tr.counted else (255, 175, 45)
            cv2.rectangle(out, (bx, by), (bx + bw, by + bh), color, 2)
            cx, cy = int(round(tr.centroid[0])), int(round(tr.centroid[1]))
            cv2.circle(out, (cx, cy), 4, color, -1)

            label = f"#{tr.track_id} {tr.label} {tr.speed_cm_s:.1f} cm/s"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            ly = max(18, by - 6)
            cv2.rectangle(out, (bx, ly - th - 6), (bx + tw + 8, ly + 2), (20, 24, 30), -1)
            cv2.putText(out, label, (bx + 4, ly - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)

        # Bottom telemetry bar
        overlay = out.copy()
        cv2.rectangle(overlay, (0, h - 42), (w, h), (15, 18, 24), -1)
        cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)
        active_cnt = sum(
            1 for t in self.tracks.values() if (self.frame_idx - t.last_seen_frame) <= 2 and t.hits >= 2
        )
        hud = (
            f"PASSED: {self.total_passed}   |   "
            f"BELT: {self.belt_speed_cm_s:.1f} cm/s ({self.belt_speed_m_s:.2f} m/s) [{self.belt_state}]   |   "
            f"DIR: {self._active_direction()}   |   ACTIVE: {active_cnt}"
        )
        cv2.putText(out, hud, (16, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 242, 248), 1, cv2.LINE_AA)
        return out
