"""OpenCV + MediaPipe Hands finger tracker with homography calibration and gesture triggers."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

import cv2
import mediapipe as mp
import numpy as np
import requests

INDEX_FINGER_TIP = 8
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
CORNER_LABELS = ["Top-Left", "Top-Right", "Bottom-Right", "Bottom-Left"]
SPREAD_CORNER_PROMPTS = [
    "Click Open Book Top-Left",
    "Click Open Book Top-Right",
    "Click Open Book Bottom-Right",
    "Click Open Book Bottom-Left",
]
SPINE_MIN_X = 0.485
SPINE_MAX_X = 0.515
SPINE_ENTER_MIN_X = 0.488
SPINE_ENTER_MAX_X = 0.512
SPINE_EXIT_MIN_X = 0.480
SPINE_EXIT_MAX_X = 0.520
DEFAULT_PAGE_DEADBAND = 0.0025
PAGE_TURN_PIXEL_DELTA = 14.0
PAGE_TURN_AREA_FRAC = 0.08
PAGE_TURN_HAND_AREA_FRAC = 0.25
PAGE_STILL_AREA_FRAC = 0.035
PAGE_REF_CHANGE_DELTA = 18.0
PAGE_REF_CHANGE_FRAC = 0.12
PAGE_SETTLE_CHANGE_FRAC = 0.08
PAGE_SETTLE_STILL_SECONDS = 0.40
PAGE_SETTLE_FRAMES = 3
PAGE_DST_CORNERS = np.array(
    [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
    dtype=np.float32,
)


class OneEuroFilter2D:
    """Adaptive One-Euro low-pass filter with micro-deadband for 2D page-local coordinates."""

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.04,
        d_cutoff: float = 1.0,
        deadband: float = DEFAULT_PAGE_DEADBAND,
    ) -> None:
        self.min_cutoff = max(0.05, float(min_cutoff))
        self.beta = max(0.0, float(beta))
        self.d_cutoff = max(0.05, float(d_cutoff))
        self.deadband = max(0.0, float(deadband))
        self._t_prev: float | None = None
        self._x_prev: float | None = None
        self._y_prev: float | None = None
        self._dx_prev: float = 0.0
        self._dy_prev: float = 0.0
        self._last_emitted: tuple[float, float] | None = None

    def configure(
        self,
        min_cutoff: float | None = None,
        beta: float | None = None,
        d_cutoff: float | None = None,
        deadband: float | None = None,
    ) -> None:
        """Update filter cutoff, speed slope, or spatial deadband at runtime."""
        if min_cutoff is not None:
            self.min_cutoff = max(0.05, float(min_cutoff))
        if beta is not None:
            self.beta = max(0.0, float(beta))
        if d_cutoff is not None:
            self.d_cutoff = max(0.05, float(d_cutoff))
        if deadband is not None:
            self.deadband = max(0.0, float(deadband))

    def reset(self) -> None:
        """Reset filter state and spatial deadband anchor."""
        self._t_prev = None
        self._x_prev = None
        self._y_prev = None
        self._dx_prev = 0.0
        self._dy_prev = 0.0
        self._last_emitted = None

    @staticmethod
    def _smoothing_factor(cutoff: float, dt: float) -> float:
        r = 2.0 * math.pi * max(1e-6, cutoff) * dt
        return r / (r + 1.0)

    @staticmethod
    def _exp_smooth(alpha: float, x: float, prev: float) -> float:
        return alpha * x + (1.0 - alpha) * prev

    def filter(self, x: float, y: float, timestamp: float) -> tuple[float, float]:
        """Filter (x, y) at monotonic timestamp and suppress micro-jitter within deadband."""
        fx_in = float(x)
        fy_in = float(y)
        t = float(timestamp)

        if self._t_prev is None or self._x_prev is None or self._y_prev is None:
            self._t_prev = t
            self._x_prev = fx_in
            self._y_prev = fy_in
            self._dx_prev = 0.0
            self._dy_prev = 0.0
            self._last_emitted = (fx_in, fy_in)
            return fx_in, fy_in

        dt = max(1e-4, t - self._t_prev)
        self._t_prev = t

        a_d = self._smoothing_factor(self.d_cutoff, dt)
        dx = (fx_in - self._x_prev) / dt
        dy = (fy_in - self._y_prev) / dt
        dx_hat = self._exp_smooth(a_d, dx, self._dx_prev)
        dy_hat = self._exp_smooth(a_d, dy, self._dy_prev)
        self._dx_prev = dx_hat
        self._dy_prev = dy_hat

        cutoff_x = self.min_cutoff + self.beta * abs(dx_hat)
        cutoff_y = self.min_cutoff + self.beta * abs(dy_hat)
        ax = self._smoothing_factor(cutoff_x, dt)
        ay = self._smoothing_factor(cutoff_y, dt)

        x_hat = self._exp_smooth(ax, fx_in, self._x_prev)
        y_hat = self._exp_smooth(ay, fy_in, self._y_prev)
        self._x_prev = x_hat
        self._y_prev = y_hat

        if self._last_emitted is not None and self.deadband > 0.0:
            if math.hypot(x_hat - self._last_emitted[0], y_hat - self._last_emitted[1]) < self.deadband:
                return self._last_emitted

        self._last_emitted = (x_hat, y_hat)
        return x_hat, y_hat


class VisionTrackerError(RuntimeError):
    """Raised when camera initialization, model loading, or calibration fails."""


def ensure_hand_landmarker_model(
    model_path: str | Path = "./cache/hand_landmarker.task",
) -> Path:
    """Ensure the MediaPipe HandLandmarker .task asset exists locally."""
    dest = Path(model_path)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(HAND_LANDMARKER_URL, timeout=60)
    if not response.ok:
        raise VisionTrackerError(
            f"Failed to download hand_landmarker.task ({response.status_code})."
        )
    tmp = dest.with_suffix(".task.part")
    tmp.write_bytes(response.content)
    tmp.replace(dest)
    return dest


class _HandLandmarkBackend(Protocol):
    """Unified interface for MediaPipe Hands (legacy solutions or Tasks API)."""

    def detect_index_tip(
        self,
        rgb_frame: np.ndarray,
        timestamp_ms: int,
    ) -> tuple[float, float, float] | None:
        ...

    def close(self) -> None:
        ...


class _SolutionsHandsBackend:
    """MediaPipe legacy mp.solutions.hands backend."""

    def __init__(self) -> None:
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.last_hand_landmarks: list[tuple[float, float]] | None = None

    def detect_index_tip(
        self,
        rgb_frame: np.ndarray,
        timestamp_ms: int,
    ) -> tuple[float, float, float] | None:
        del timestamp_ms
        result = self._hands.process(rgb_frame)
        if not result.multi_hand_landmarks:
            self.last_hand_landmarks = None
            return None
        lms = result.multi_hand_landmarks[0].landmark
        self.last_hand_landmarks = [(float(lm.x), float(lm.y)) for lm in lms]
        tip = lms[INDEX_FINGER_TIP]
        return float(tip.x), float(tip.y), float(tip.z)

    def close(self) -> None:
        self._hands.close()


class _TasksHandLandmarkerBackend:
    """MediaPipe Tasks API HandLandmarker backend (mediapipe >= 0.10.30 / 1.x)."""

    def __init__(self, model_path: Path) -> None:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        resolved = ensure_hand_landmarker_model(model_path)
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(resolved)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self.last_hand_landmarks: list[tuple[float, float]] | None = None

    def detect_index_tip(
        self,
        rgb_frame: np.ndarray,
        timestamp_ms: int,
    ) -> tuple[float, float, float] | None:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        if not result.hand_landmarks:
            self.last_hand_landmarks = None
            return None
        lms = result.hand_landmarks[0]
        self.last_hand_landmarks = [(float(lm.x), float(lm.y)) for lm in lms]
        tip = lms[INDEX_FINGER_TIP]
        return float(tip.x), float(tip.y), float(tip.z)

    def close(self) -> None:
        self._landmarker.close()


def create_hand_backend(model_path: str | Path = "./cache/hand_landmarker.task") -> _HandLandmarkBackend:
    """Select mp.solutions.hands if available, otherwise mediapipe.tasks.vision.HandLandmarker."""
    if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
        return _SolutionsHandsBackend()
    return _TasksHandLandmarkerBackend(Path(model_path))


class PageLayout:
    """Loads normalized verse and word bounding boxes for a Mushaf page."""

    def __init__(self, layout_path: str | Path = "./page_layouts/page_1.json") -> None:
        self.layout_path = Path(layout_path)
        if not self.layout_path.is_file():
            raise FileNotFoundError(f"Page layout file not found: {self.layout_path}")

        data = json.loads(self.layout_path.read_text(encoding="utf-8"))
        self.page: int = int(data.get("page", 1))
        self.surah: int = int(data.get("surah", 1))
        self.name: str = str(data.get("name", ""))
        self.verses: list[dict[str, Any]] = data.get("verses", [])
        self._verse_map: dict[str, dict[str, Any]] = {
            str(v["verse_key"]): v for v in self.verses if v.get("verse_key")
        }

    @classmethod
    def for_page(
        cls,
        page_number: int,
        layouts_dir: str | Path = "./page_layouts",
    ) -> PageLayout:
        """Load prebuilt layout for page_number, or generate via QCF with char-weighted fallback."""
        page_num = int(page_number)
        if not (1 <= page_num <= 604):
            raise ValueError(f"page_number must be between 1 and 604, got {page_num}.")

        target_dir = Path(layouts_dir)
        layout_file = target_dir / f"page_{page_num}.json"
        if layout_file.is_file():
            return cls(layout_file)

        try:
            from qf_client import generate_standard_page_layout

            generate_standard_page_layout(page_num, output_dir=target_dir)
            return cls(layout_file)
        except Exception:
            cache_root = target_dir.parent / "cache"
            qcf_api_file = cache_root / "qcf" / "api_pages" / f"page_{page_num}.json"
            qcf_font_file = cache_root / "qcf" / "fonts" / "v2" / f"p{page_num}.ttf"
            if qcf_api_file.is_file() and qcf_font_file.is_file():
                from qf_client import QuranFoundationClient

                api_verses = json.loads(qcf_api_file.read_text(encoding="utf-8"))
                payload = QuranFoundationClient.build_qcf_layout_payload(
                    page_num, api_verses=api_verses, font_path=qcf_font_file, version="v2"
                )
                layout_file.parent.mkdir(parents=True, exist_ok=True)
                layout_file.write_text(
                    json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                return cls(layout_file)

            cached_page_file = cache_root / "pages" / f"page_{page_num}.json"
            if cached_page_file.is_file():
                cls._build_layout_from_cached_page(page_num, cached_page_file, layout_file)
                return cls(layout_file)

            if page_num == 1:
                raise FileNotFoundError(
                    f"Custom layout not found for Page {page_num}: {layout_file}"
                )
            raise

    @staticmethod
    def _build_layout_from_cached_page(
        page_num: int,
        cached_page_file: Path,
        out_path: Path,
    ) -> None:
        """Build a standard 15-line RTL PageLayout JSON from cached page verse data."""
        verses_data = json.loads(cached_page_file.read_text(encoding="utf-8"))
        lines: dict[int, list[tuple[str, dict[str, Any]]]] = {ln: [] for ln in range(1, 16)}
        verse_order: list[str] = []
        verse_words_out: dict[str, list[dict[str, Any]]] = {}

        for verse in verses_data:
            vk = str(verse["verse_key"])
            verse_order.append(vk)
            verse_words_out[vk] = []
            for word in verse.get("words", []):
                line_num = max(1, min(15, int(word.get("line_number") or 1)))
                lines[line_num].append((vk, word))

        row_height = 1.0 / 15.0
        for line_num in range(1, 16):
            line_items = lines[line_num]
            if not line_items:
                continue
            y_min = (line_num - 1) * row_height
            y_max = line_num * row_height
            weights = [
                max(1, len(str(w.get("text_uthmani") or w.get("text") or "").strip()))
                for _, w in line_items
            ]
            total_weight = sum(weights)
            x_cursor = 1.0
            for idx, ((vk, word), weight) in enumerate(zip(line_items, weights)):
                x_max = x_cursor
                x_min = 0.0 if idx == len(line_items) - 1 else max(0.0, x_cursor - (weight / total_weight))
                x_cursor = x_min
                verse_words_out[vk].append(
                    {
                        "word_index": int(word["word_index"]),
                        "text": str(word.get("text_uthmani") or word.get("text") or ""),
                        "line_number": line_num,
                        "bbox": [round(x_min, 4), round(y_min, 4), round(x_max, 4), round(y_max, 4)],
                    }
                )

        verses_payload: list[dict[str, Any]] = []
        for vk in verse_order:
            words_list = sorted(verse_words_out[vk], key=lambda item: item["word_index"])
            if not words_list:
                continue
            v_bbox = [
                round(min(w["bbox"][0] for w in words_list), 4),
                round(min(w["bbox"][1] for w in words_list), 4),
                round(max(w["bbox"][2] for w in words_list), 4),
                round(max(w["bbox"][3] for w in words_list), 4),
            ]
            verses_payload.append({"verse_key": vk, "bbox": v_bbox, "words": words_list})

        first_surah = int(verse_order[0].split(":")[0]) if verse_order else 1
        payload = {
            "page": page_num,
            "surah": first_surah,
            "name": f"Page {page_num}",
            "reading_direction": "rtl",
            "generated": True,
            "verses": verses_payload,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @staticmethod
    def _contains(bbox: list[float] | tuple[float, ...], x: float, y: float) -> bool:
        x_min, y_min, x_max, y_max = bbox
        return x_min <= x <= x_max and y_min <= y <= y_max

    def resolve(self, page_x: float, page_y: float) -> tuple[str | None, int | None]:
        """Resolve normalized page coordinates (0..1, 0..1) to (verse_key, word_index)."""
        if not (0.0 <= page_x <= 1.0 and 0.0 <= page_y <= 1.0):
            return None, None

        # Pass 1: exact word bounding box match (avoids multi-line verse bbox overlap)
        for verse in self.verses:
            verse_key = str(verse["verse_key"])
            for word in verse.get("words", []):
                w_bbox = word.get("bbox")
                if w_bbox and self._contains(w_bbox, page_x, page_y):
                    return verse_key, int(word["word_index"])

        # Pass 2: fallback to outer verse bounding box
        for verse in self.verses:
            v_bbox = verse.get("bbox")
            if v_bbox and self._contains(v_bbox, page_x, page_y):
                return str(verse["verse_key"]), None

        return None, None

    def get_verse_bbox(self, verse_key: str) -> list[float] | None:
        verse = self._verse_map.get(verse_key)
        return verse.get("bbox") if verse else None

    def get_word_bbox(self, verse_key: str, word_index: int) -> list[float] | None:
        verse = self._verse_map.get(verse_key)
        if not verse:
            return None
        for word in verse.get("words", []):
            if int(word["word_index"]) == int(word_index):
                return word.get("bbox")
        return None

    def update_verse_layout(
        self,
        verse_key: str,
        verse_bbox: list[float],
        word_bboxes: dict[int, list[float]],
    ) -> None:
        """Update normalized bounding boxes for a verse and its words in memory."""
        verse = self._verse_map.get(verse_key)
        if verse is None:
            raise KeyError(f"Verse '{verse_key}' not found in layout.")
        verse["bbox"] = [round(float(v), 4) for v in verse_bbox]
        for word in verse.get("words", []):
            wi = int(word["word_index"])
            if wi in word_bboxes:
                word["bbox"] = [round(float(v), 4) for v in word_bboxes[wi]]

    def save(self, target_path: str | Path | None = None) -> Path:
        """Persist the current layout back to JSON."""
        dest = Path(target_path) if target_path is not None else self.layout_path
        payload = {
            "page": self.page,
            "surah": self.surah,
            "name": self.name,
            "reading_direction": "rtl",
            "verses": self.verses,
        }
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return dest


DEFAULT_Y_OFFSET = 0.06


class PageCalibrator:
    """Manages 4-corner homography calibration and vertical pointer offset persistence."""

    def __init__(
        self,
        calibration_path: str | Path = "./calibration.json",
        default_y_offset: float = DEFAULT_Y_OFFSET,
        default_spread_mode: bool = True,
    ) -> None:
        self.calibration_path = Path(calibration_path)
        self._lock = threading.RLock()
        self.src_corners_norm: list[list[float]] = []
        self.homography: np.ndarray | None = None
        self.inv_homography: np.ndarray | None = None
        self.y_offset: float = float(default_y_offset)
        self.spread_mode: bool = bool(default_spread_mode)
        self._last_spread_side: str | None = None
        self.calibrating: bool = False
        self.pending_corners: list[list[float]] = []
        self.load()

    @property
    def is_calibrated(self) -> bool:
        with self._lock:
            return self.homography is not None

    def load(self) -> bool:
        """Load homography matrix, y_offset, and spread_mode from calibration.json if present."""
        if not self.calibration_path.is_file():
            return False
        try:
            payload = json.loads(self.calibration_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False

        loaded_offset = payload.get("y_offset")
        loaded_spread = payload.get("spread_mode")
        matrix: np.ndarray | None = None
        inv: np.ndarray | None = None
        corners: list[list[float]] = []

        if "homography" in payload:
            try:
                candidate = np.array(payload["homography"], dtype=np.float64)
                if candidate.shape == (3, 3):
                    inv = np.linalg.inv(candidate)
                    matrix = candidate
                    corners = payload.get("src_corners_norm", [])
            except (ValueError, TypeError, np.linalg.LinAlgError):
                matrix = None
                inv = None

        with self._lock:
            if loaded_offset is not None:
                self.y_offset = float(loaded_offset)
            if loaded_spread is not None:
                self.spread_mode = bool(loaded_spread)
            if matrix is not None and inv is not None:
                self.homography = matrix
                self.inv_homography = inv
                self.src_corners_norm = corners
                return True
        return loaded_offset is not None or loaded_spread is not None

    def save(self) -> None:
        """Persist homography matrix (if calibrated), y_offset, and spread_mode to calibration.json."""
        with self._lock:
            payload: dict[str, Any] = {
                "y_offset": round(float(self.y_offset), 4),
                "spread_mode": bool(self.spread_mode),
            }
            if self.homography is not None:
                payload["src_corners_norm"] = self.src_corners_norm
                payload["dst_corners_norm"] = PAGE_DST_CORNERS.tolist()
                payload["homography"] = self.homography.tolist()
        self.calibration_path.parent.mkdir(parents=True, exist_ok=True)
        self.calibration_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def set_y_offset(self, offset: float, persist: bool = True) -> float:
        """Set and optionally persist y_offset (clamped to 0.0..0.25)."""
        clamped = round(min(0.25, max(0.0, float(offset))), 4)
        with self._lock:
            self.y_offset = clamped
        if persist:
            self.save()
        return clamped

    def set_spread_mode(self, enabled: bool, persist: bool = True) -> bool:
        """Enable or disable two-page spread mode and optionally persist to calibration.json."""
        flag = bool(enabled)
        with self._lock:
            self.spread_mode = flag
        if persist:
            self.save()
        return flag

    def start_calibration(self) -> None:
        """Enter 4-corner click calibration mode."""
        with self._lock:
            self.calibrating = True
            self.pending_corners = []

    def reset_calibration(self) -> None:
        """Clear the active homography matrix and remove calibration.json if present."""
        with self._lock:
            self.calibrating = False
            self.pending_corners = []
            self.src_corners_norm = []
            self.homography = None
            self.inv_homography = None
        if self.calibration_path.is_file():
            self.calibration_path.unlink()

    def add_corner(self, cam_x_norm: float, cam_y_norm: float) -> bool:
        """Record a clicked corner (0..1); computes and saves homography on the 4th click."""
        with self._lock:
            if not self.calibrating:
                return False
            self.pending_corners.append([float(cam_x_norm), float(cam_y_norm)])
            if len(self.pending_corners) < 4:
                return False

            src = np.array(self.pending_corners[:4], dtype=np.float32)
            matrix, _ = cv2.findHomography(src, PAGE_DST_CORNERS)
            if matrix is None:
                self.pending_corners = []
                raise VisionTrackerError("Failed to compute homography from clicked corners.")
            inv = np.linalg.inv(matrix)
            self.src_corners_norm = self.pending_corners[:4]
            self.homography = matrix
            self.inv_homography = inv
            self.pending_corners = []
            self.calibrating = False

        self.save()
        return True

    def set_corners(self, corners_norm: list[list[float]] | np.ndarray) -> None:
        """Apply 4 normalized corners (TL, TR, BR, BL) directly and persist homography."""
        pts = [[float(c[0]), float(c[1])] for c in corners_norm][:4]
        if len(pts) != 4:
            raise VisionTrackerError("Expected exactly 4 corners for homography calibration.")
        src = np.array(pts, dtype=np.float32)
        matrix, _ = cv2.findHomography(src, PAGE_DST_CORNERS)
        if matrix is None:
            raise VisionTrackerError("Failed to compute homography from detected border corners.")
        inv = np.linalg.inv(matrix)
        with self._lock:
            self.src_corners_norm = pts
            self.homography = matrix
            self.inv_homography = inv
            self.pending_corners = []
            self.calibrating = False
        self.save()

    def camera_to_page(self, cam_x: float, cam_y: float) -> tuple[float, float]:
        """Map normalized camera (x, y) to normalized Mushaf page (0..1, 0..1) coords."""
        with self._lock:
            matrix = self.homography
        if matrix is None:
            return float(cam_x), float(cam_y)

        pts = np.array([[[cam_x, cam_y]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pts, matrix)[0][0]
        return float(mapped[0]), float(mapped[1])

    def reset_spread_state(self) -> None:
        """Clear cached spine hysteresis side state."""
        with self._lock:
            self._last_spread_side = None

    @staticmethod
    def resolve_spread_point(
        mapped_x: float,
        mapped_y: float,
        prev_side: str | None = None,
    ) -> tuple[str | None, float | None, float]:
        """Split normalized spread coords into ('right'|'left'|'spine'|None, local_x, local_y) with spine hysteresis."""
        mx = float(mapped_x)
        my = float(mapped_y)
        if mx < 0.0 or mx > 1.0:
            return None, None, my

        if prev_side == "spine":
            if mx < SPINE_EXIT_MIN_X:
                local_x = min(1.0, max(0.0, mx * 2.0))
                return "left", local_x, my
            if mx > SPINE_EXIT_MAX_X:
                local_x = min(1.0, max(0.0, (mx - 0.50) * 2.0))
                return "right", local_x, my
            return "spine", None, my

        if SPINE_ENTER_MIN_X <= mx <= SPINE_ENTER_MAX_X:
            return "spine", None, my
        if mx > SPINE_ENTER_MAX_X:
            local_x = min(1.0, max(0.0, (mx - 0.50) * 2.0))
            return "right", local_x, my
        local_x = min(1.0, max(0.0, mx * 2.0))
        return "left", local_x, my

    def map_point(
        self,
        cam_x: float,
        cam_y: float,
        apply_y_offset: bool = True,
        prev_side: str | None = None,
    ) -> tuple[str | None, float | None, float]:
        """Map normalized camera (x, y) to (side, local_x, target_y) respecting spread_mode and spine hysteresis."""
        mapped_x, mapped_y = self.camera_to_page(cam_x, cam_y)
        with self._lock:
            spread = self.spread_mode
            offset = self.y_offset if apply_y_offset else 0.0
            prior_side = self._last_spread_side if prev_side is None else prev_side

        if not spread:
            with self._lock:
                self._last_spread_side = None
            local_x = float(mapped_x) if (0.0 <= mapped_x <= 1.0) else None
            return None, local_x, float(mapped_y) - offset

        side, local_x, local_y = self.resolve_spread_point(
            mapped_x, mapped_y, prev_side=prior_side
        )
        with self._lock:
            self._last_spread_side = side
        return side, local_x, local_y - offset

    @staticmethod
    def to_spread_bbox(bbox: list[float], side: str | None) -> list[float]:
        """Project a single-page bbox [x1, y1, x2, y2] into open-book spread coords."""
        x1, y1, x2, y2 = bbox
        if side == "right":
            return [x1 * 0.5 + 0.5, y1, x2 * 0.5 + 0.5, y2]
        if side == "left":
            return [x1 * 0.5, y1, x2 * 0.5, y2]
        return [x1, y1, x2, y2]

    def page_bbox_to_camera_poly(
        self,
        bbox: list[float],
        frame_width: int,
        frame_height: int,
        side: str | None = None,
    ) -> np.ndarray:
        """Project a normalized page bbox [x_min, y_min, x_max, y_max] onto camera pixels."""
        spread_bbox = self.to_spread_bbox(bbox, side) if self.spread_mode else bbox
        x1, y1, x2, y2 = spread_bbox
        corners = np.array(
            [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]],
            dtype=np.float32,
        )
        with self._lock:
            inv = self.inv_homography

        cam_norm = cv2.perspectiveTransform(corners, inv)[0] if inv is not None else corners[0]
        pts = np.column_stack([cam_norm[:, 0] * frame_width, cam_norm[:, 1] * frame_height])
        return np.round(pts).astype(np.int32)

    def page_to_camera_px(
        self,
        page_x: float,
        page_y: float,
        frame_width: int,
        frame_height: int,
    ) -> tuple[int, int]:
        """Project a normalized page coordinate (0..1, 0..1) back to camera pixels."""
        with self._lock:
            inv = self.inv_homography
        if inv is not None:
            pts = np.array([[[page_x, page_y]]], dtype=np.float32)
            cam_norm = cv2.perspectiveTransform(pts, inv)[0][0]
            cx, cy = float(cam_norm[0]), float(cam_norm[1])
        else:
            cx, cy = float(page_x), float(page_y)
        return int(round(cx * frame_width)), int(round(cy * frame_height))


@dataclass
class GestureUpdate:
    """Snapshot of gesture detector state for visual feedback."""

    dwell_progress: float = 0.0
    dwell_triggered: bool = False
    latched_verse_key: str | None = None
    word_triggered: tuple[str, int] | None = None
    ayah_just_finished: bool = False


class GestureDetector:
    """Tracks Ayah-Flow dwell/pause/resume and double-tap word rescue gestures."""

    def __init__(
        self,
        dwell_seconds: float = 0.5,
        double_tap_window: float = 0.55,
        leave_pause_seconds: float = 0.4,
        word_cooldown: float = 1.5,
        tap_dip_threshold: float = 0.012,
        rewind_dwell_seconds: float = 0.35,
        is_audio_playing: Callable[[], bool] | None = None,
        is_ayah_paused: Callable[[], bool] | None = None,
        is_word_playing: Callable[[], bool] | None = None,
        on_ayah_trigger: Callable[[str, int | None], None] | Callable[[str], None] | None = None,
        on_ayah_pause: Callable[[], None] | None = None,
        on_ayah_resume: Callable[[], None] | None = None,
        on_word_trigger: Callable[[str, int], None] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.dwell_seconds = float(dwell_seconds)
        self.double_tap_window = float(double_tap_window)
        self.leave_pause_seconds = float(leave_pause_seconds)
        self.word_cooldown = float(word_cooldown)
        self.tap_dip_threshold = float(tap_dip_threshold)
        self.rewind_dwell_seconds = float(rewind_dwell_seconds)
        self.is_audio_playing = is_audio_playing
        self.is_ayah_paused = is_ayah_paused
        self.is_word_playing = is_word_playing
        self.on_ayah_trigger = on_ayah_trigger
        self.on_ayah_pause = on_ayah_pause
        self.on_ayah_resume = on_ayah_resume
        self.on_word_trigger = on_word_trigger

        # Ayah-Flow state
        self._active_ayah: str | None = None
        self._pending_ayah: str | None = None
        self._pending_ayah_start: float = 0.0
        self._left_page_since: float | None = None
        self._paused_by_leave: bool = False
        self._paused_for_word: tuple[str, int, tuple[float, float]] | None = None
        self._was_ayah_playing: bool = False
        self._ayah_just_finished: bool = False
        self._max_word_reached: int = 0
        self._pending_rewind_start: float | None = None

        # Double-tap word rescue state (vertical y-dips only + 1.5s cooldown)
        self._active_word: tuple[str, int] | None = None
        self._word_tap_times: dict[tuple[str, int], deque[float]] = {}
        self._y_history: deque[tuple[float, float]] = deque(maxlen=15)
        self._last_dip_tap_time: float = -1.0
        self._last_word_trigger_time: float = -float("inf")

    def configure(
        self,
        dwell_seconds: float | None = None,
        double_tap_window: float | None = None,
        leave_pause_seconds: float | None = None,
        word_cooldown: float | None = None,
        tap_dip_threshold: float | None = None,
        rewind_dwell_seconds: float | None = None,
    ) -> None:
        """Update gesture timer thresholds at runtime."""
        with self._lock:
            if dwell_seconds is not None:
                self.dwell_seconds = max(0.05, float(dwell_seconds))
            if double_tap_window is not None:
                self.double_tap_window = max(0.05, float(double_tap_window))
            if leave_pause_seconds is not None:
                self.leave_pause_seconds = max(0.05, float(leave_pause_seconds))
            if word_cooldown is not None:
                self.word_cooldown = max(0.0, float(word_cooldown))
            if tap_dip_threshold is not None:
                self.tap_dip_threshold = max(0.003, float(tap_dip_threshold))
            if rewind_dwell_seconds is not None:
                self.rewind_dwell_seconds = max(0.05, float(rewind_dwell_seconds))

    def reset(self) -> None:
        """Reset all active Ayah-Flow and double-tap gesture states."""
        with self._lock:
            self._active_ayah = None
            self._pending_ayah = None
            self._pending_ayah_start = 0.0
            self._left_page_since = None
            self._paused_by_leave = False
            self._paused_for_word = None
            self._was_ayah_playing = False
            self._ayah_just_finished = False
            self._max_word_reached = 0
            self._pending_rewind_start = None
            self._active_word = None
            self._word_tap_times.clear()
            self._y_history.clear()

    @property
    def ayah_just_finished(self) -> bool:
        """Return True when the active ayah has finished playing naturally."""
        with self._lock:
            return self._ayah_just_finished

    def trigger_word(
        self,
        now: float,
        verse_key: str,
        word_index: int,
        page_xy: tuple[float, float] | None = None,
    ) -> bool:
        """Manually trigger word rescue (e.g. Space key) respecting 1.5s cooldown."""
        with self._lock:
            if (now - self._last_word_trigger_time) < self.word_cooldown:
                return False
            self._last_word_trigger_time = now
            self._word_tap_times.clear()
            self._pending_ayah = None
            self._pending_ayah_start = now
            if page_xy is not None:
                self._paused_for_word = (verse_key, word_index, page_xy)
            else:
                self._paused_for_word = (verse_key, word_index, (0.0, 0.0))

        if self.on_word_trigger is not None:
            self.on_word_trigger(verse_key, word_index)
        return True

    def _invoke_ayah_trigger(self, verse_key: str, word_index: int | None) -> None:
        if self.on_ayah_trigger is None:
            return
        try:
            sig = inspect.signature(self.on_ayah_trigger)
            params = sig.parameters.values()
            accepts_varargs = any(
                p.kind == inspect.Parameter.VAR_POSITIONAL for p in params
            )
            positional_count = sum(
                1
                for p in params
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            )
        except (TypeError, ValueError):
            accepts_varargs = True
            positional_count = 2

        if accepts_varargs or positional_count >= 2:
            self.on_ayah_trigger(verse_key, word_index)
        else:
            self.on_ayah_trigger(verse_key)

    def update(
        self,
        now: float,
        page_xy: tuple[float, float] | None,
        raw_y: float | None,
        verse_key: str | None,
        word_index: int | None,
    ) -> GestureUpdate:
        """Advance Ayah-Flow tracking, natural-finish replay, and double-tap word rescue."""
        ayah_to_fire: tuple[str, int | None] | None = None
        pause_to_fire: bool = False
        resume_to_fire: bool = False
        word_to_fire: tuple[str, int] | None = None
        result = GestureUpdate()

        audio_playing = bool(self.is_audio_playing and self.is_audio_playing())
        ayah_paused = bool(self.is_ayah_paused and self.is_ayah_paused())
        word_playing = bool(self.is_word_playing and self.is_word_playing())
        on_calibrated_page = (
            page_xy is not None
            and 0.0 <= page_xy[0] <= 1.0
            and 0.0 <= page_xy[1] <= 1.0
        )

        with self._lock:
            if self._active_ayah is not None:
                if audio_playing:
                    self._was_ayah_playing = True
                    self._ayah_just_finished = False
                elif (
                    self._was_ayah_playing
                    and not ayah_paused
                    and not word_playing
                    and not self._paused_by_leave
                    and self._paused_for_word is None
                ):
                    self._was_ayah_playing = False
                    self._ayah_just_finished = True
            else:
                self._was_ayah_playing = False
                self._ayah_just_finished = False

            # 1. Left calibrated page area -> pause_ayah() after > 0.4s
            if not on_calibrated_page:
                self._pending_ayah = None
                self._pending_rewind_start = None
                self._active_word = None
                self._y_history.clear()

                if self._active_ayah is not None:
                    if self._left_page_since is None:
                        self._left_page_since = now
                    elif (
                        not self._paused_by_leave
                        and (now - self._left_page_since) > self.leave_pause_seconds
                    ):
                        self._paused_by_leave = True
                        self._was_ayah_playing = False
                        self._ayah_just_finished = False
                        self._max_word_reached = 0
                        pause_to_fire = True

                result.latched_verse_key = self._active_ayah
                result.dwell_triggered = (
                    self._active_ayah is not None and not self._paused_by_leave
                )
                result.ayah_just_finished = self._ayah_just_finished
            else:
                self._left_page_since = None

                if verse_key is None:
                    # Inside page margins/header (between ayahs): keep active_ayah latched
                    self._pending_ayah = None
                    self._pending_rewind_start = None
                    self._active_word = None
                    self._y_history.clear()
                    result.latched_verse_key = self._active_ayah
                    result.dwell_triggered = (
                        self._active_ayah is not None and not self._paused_by_leave
                    )
                    result.ayah_just_finished = self._ayah_just_finished
                elif verse_key == self._active_ayah and not self._paused_by_leave:
                    # Gliding across words inside the active ayah: never restarts unless rewound
                    self._pending_ayah = None
                    if word_index is not None:
                        self._max_word_reached = max(self._max_word_reached, int(word_index))

                    if not word_playing and self._paused_for_word is not None:
                        w_vk, w_idx, w_xy = self._paused_for_word
                        slid_away = (
                            (word_index is not None and (verse_key, word_index) != (w_vk, w_idx))
                            or math.hypot(page_xy[0] - w_xy[0], page_xy[1] - w_xy[1]) > 0.025
                        )
                        if slid_away:
                            self._paused_for_word = None
                            if ayah_paused:
                                resume_to_fire = True

                    in_rewind_zone = (
                        self._ayah_just_finished
                        and not audio_playing
                        and not ayah_paused
                        and not word_playing
                        and self._paused_for_word is None
                        and word_index is not None
                        and self._max_word_reached >= 3
                        and (
                            int(word_index) == 1
                            or (self._max_word_reached >= 4 and int(word_index) <= 2)
                        )
                    )
                    if in_rewind_zone:
                        if self._pending_rewind_start is None:
                            self._pending_rewind_start = now
                        rewind_elapsed = max(0.0, now - self._pending_rewind_start)
                        rewind_progress = (
                            min(1.0, rewind_elapsed / self.rewind_dwell_seconds)
                            if self.rewind_dwell_seconds > 0
                            else 1.0
                        )
                        if rewind_progress >= 1.0:
                            self._pending_rewind_start = None
                            self._ayah_just_finished = False
                            self._was_ayah_playing = False
                            self._max_word_reached = int(word_index)
                            ayah_to_fire = (verse_key, 1)
                        result.dwell_progress = rewind_progress
                        result.dwell_triggered = ayah_to_fire is not None
                    else:
                        self._pending_rewind_start = None
                        result.dwell_progress = 1.0
                        result.dwell_triggered = True

                    result.latched_verse_key = self._active_ayah
                    result.ayah_just_finished = self._ayah_just_finished
                else:
                    # Entered a new verse_key or returned after lifting off the page:
                    # block and reset dwell while word plays
                    self._pending_rewind_start = None
                    if word_playing:
                        self._pending_ayah = None
                        self._pending_ayah_start = now
                        progress = 0.0
                    else:
                        if self._pending_ayah != verse_key:
                            self._pending_ayah = verse_key
                            self._pending_ayah_start = now

                        elapsed = max(0.0, now - self._pending_ayah_start)
                        progress = (
                            min(1.0, elapsed / self.dwell_seconds)
                            if self.dwell_seconds > 0
                            else 1.0
                        )
                        if progress >= 1.0:
                            self._active_ayah = verse_key
                            self._pending_ayah = None
                            self._paused_by_leave = False
                            self._paused_for_word = None
                            self._was_ayah_playing = False
                            self._ayah_just_finished = False
                            self._max_word_reached = (
                                int(word_index) if word_index is not None else 0
                            )
                            ayah_to_fire = (verse_key, word_index)

                    result.dwell_progress = progress
                    result.dwell_triggered = ayah_to_fire is not None
                    result.latched_verse_key = self._active_ayah
                    result.ayah_just_finished = self._ayah_just_finished

                # 2. Double-tap word rescue ONLY (two downward y dips > 0.012 within 0.55s)
                current_word = (verse_key, word_index) if (verse_key and word_index is not None) else None
                if current_word is None:
                    self._active_word = None
                    self._y_history.clear()
                else:
                    if current_word != self._active_word:
                        self._active_word = current_word
                        self._y_history.clear()

                    if raw_y is not None:
                        self._y_history.append((now, raw_y))
                        if self._detect_y_dip_locked(now):
                            word_to_fire = self._record_tap_locked(current_word, now)
                            if word_to_fire is not None:
                                self._pending_ayah = None
                                self._pending_ayah_start = now
                                self._pending_rewind_start = None
                                ayah_to_fire = None
                                resume_to_fire = False
                                if page_xy is not None:
                                    self._paused_for_word = (word_to_fire[0], word_to_fire[1], page_xy)
                                result.word_triggered = word_to_fire

        if word_to_fire is not None:
            if self.on_word_trigger is not None:
                self.on_word_trigger(word_to_fire[0], word_to_fire[1])
        else:
            if pause_to_fire and self.on_ayah_pause is not None:
                self.on_ayah_pause()
            if not word_playing:
                if resume_to_fire and self.on_ayah_resume is not None:
                    self.on_ayah_resume()
                if ayah_to_fire is not None:
                    self._invoke_ayah_trigger(ayah_to_fire[0], ayah_to_fire[1])

        return result

    def _detect_y_dip_locked(self, now: float) -> bool:
        """Detect a rapid downward y dip (> tap_dip_threshold) and rebound."""
        if now - self._last_dip_tap_time < 0.08 or len(self._y_history) < 3:
            return False

        recent = [pt for pt in self._y_history if now - pt[0] <= 0.30]
        if len(recent) < 3:
            return False

        ys = [pt[1] for pt in recent]
        y_peak = max(ys[:-1])
        cur_y = ys[-1]
        if (y_peak - ys[0] > self.tap_dip_threshold) and (
            y_peak - cur_y >= self.tap_dip_threshold * 0.4
        ):
            self._last_dip_tap_time = now
            self._y_history.clear()
            self._y_history.append((now, cur_y))
            return True
        return False

    def _record_tap_locked(self, word_key: tuple[str, int], now: float) -> tuple[str, int] | None:
        if (now - self._last_word_trigger_time) < self.word_cooldown:
            self._word_tap_times.pop(word_key, None)
            return None

        taps = self._word_tap_times.setdefault(word_key, deque(maxlen=4))
        while taps and now - taps[0] > self.double_tap_window:
            taps.popleft()

        if taps and now - taps[-1] < 0.04:
            return None

        taps.append(now)
        if len(taps) >= 2:
            taps.clear()
            self._last_word_trigger_time = now
            return word_key
        return None


class PageBoxMapper:
    """Interactive mouse mapping mode ('m') for 7 ayahs + RTL word centers."""

    def __init__(self, layout: PageLayout, calibrator: PageCalibrator) -> None:
        self._layout = layout
        self._calibrator = calibrator
        self._lock = threading.RLock()
        self.active: bool = False
        self._verse_idx: int = 0
        self._stage: str = "drag_ayah"  # 'drag_ayah' | 'click_words'
        self._drag_start_cam: tuple[float, float] | None = None
        self._drag_cur_cam: tuple[float, float] | None = None
        self._current_ayah_bbox: list[float] | None = None
        self._word_centers: list[tuple[float, float]] = []
        self._mapped: dict[str, tuple[list[float], dict[int, list[float]]]] = {}

    def start(self, layout: PageLayout) -> None:
        with self._lock:
            self._layout = layout
            self.active = True
            self._verse_idx = 0
            self._stage = "drag_ayah"
            self._drag_start_cam = None
            self._drag_cur_cam = None
            self._current_ayah_bbox = None
            self._word_centers = []
            self._mapped = {}

    def cancel(self) -> None:
        with self._lock:
            self.active = False
            self._drag_start_cam = None
            self._drag_cur_cam = None
            self._current_ayah_bbox = None
            self._word_centers = []

    def handle_mouse(self, event: int, cam_x: float, cam_y: float) -> bool:
        """Handle OpenCV mouse drag/click events; returns True when all verses finish."""
        with self._lock:
            if not self.active or self._verse_idx >= len(self._layout.verses):
                return False

            verse = self._layout.verses[self._verse_idx]
            word_count = len(verse.get("words", []))

            if self._stage == "drag_ayah":
                if event == cv2.EVENT_LBUTTONDOWN:
                    self._drag_start_cam = (cam_x, cam_y)
                    self._drag_cur_cam = (cam_x, cam_y)
                elif event == cv2.EVENT_MOUSEMOVE and self._drag_start_cam is not None:
                    self._drag_cur_cam = (cam_x, cam_y)
                elif event == cv2.EVENT_LBUTTONUP and self._drag_start_cam is not None:
                    x1, y1 = self._calibrator.camera_to_page(*self._drag_start_cam)
                    x2, y2 = self._calibrator.camera_to_page(cam_x, cam_y)
                    self._drag_start_cam = None
                    self._drag_cur_cam = None
                    bbox = [
                        max(0.0, min(1.0, min(x1, x2))),
                        max(0.0, min(1.0, min(y1, y2))),
                        max(0.0, min(1.0, max(x1, x2))),
                        max(0.0, min(1.0, max(y1, y2))),
                    ]
                    if (bbox[2] - bbox[0]) < 0.02 or (bbox[3] - bbox[1]) < 0.01:
                        return False
                    self._current_ayah_bbox = bbox
                    self._word_centers = []
                    if word_count == 0:
                        return self._commit_current_verse_locked({})
                    self._stage = "click_words"
                elif event == cv2.EVENT_RBUTTONDOWN and self._verse_idx > 0:
                    self._verse_idx -= 1
                    prev_vk = str(self._layout.verses[self._verse_idx]["verse_key"])
                    self._mapped.pop(prev_vk, None)
                    self._current_ayah_bbox = None
                    self._word_centers = []
                return False

            # stage == "click_words"
            if event == cv2.EVENT_LBUTTONDOWN:
                px, py = self._calibrator.camera_to_page(cam_x, cam_y)
                self._word_centers.append((px, py))
                if len(self._word_centers) >= word_count:
                    word_boxes = self.compute_word_boxes(
                        self._current_ayah_bbox or [0.0, 0.0, 1.0, 1.0],
                        self._word_centers,
                    )
                    return self._commit_current_verse_locked(word_boxes)
            elif event == cv2.EVENT_RBUTTONDOWN:
                if self._word_centers:
                    self._word_centers.pop()
                else:
                    self._stage = "drag_ayah"
                    self._current_ayah_bbox = None
            return False

    def auto_split_current_words(self) -> bool:
        """Evenly split the current ayah box RTL across its words ('s' shortcut)."""
        with self._lock:
            if not self.active or self._stage != "click_words" or self._current_ayah_bbox is None:
                return False
            verse = self._layout.verses[self._verse_idx]
            n = len(verse.get("words", []))
            ax1, ay1, ax2, ay2 = self._current_ayah_bbox
            step = (ax2 - ax1) / max(1, n)
            word_boxes = {
                i + 1: [ax2 - (i + 1) * step, ay1, ax2 - i * step, ay2]
                for i in range(n)
            }
            return self._commit_current_verse_locked(word_boxes)

    def _commit_current_verse_locked(self, word_boxes: dict[int, list[float]]) -> bool:
        verse = self._layout.verses[self._verse_idx]
        vk = str(verse["verse_key"])
        assert self._current_ayah_bbox is not None
        self._mapped[vk] = (self._current_ayah_bbox, word_boxes)
        self._current_ayah_bbox = None
        self._word_centers = []
        self._stage = "drag_ayah"
        self._verse_idx += 1

        if self._verse_idx >= len(self._layout.verses):
            for mapped_vk, (v_bbox, w_boxes) in self._mapped.items():
                self._layout.update_verse_layout(mapped_vk, v_bbox, w_boxes)
            self._layout.save()
            self.active = False
            return True
        return False

    @staticmethod
    def compute_word_boxes(
        ayah_bbox: list[float],
        rtl_centers: list[tuple[float, float]],
    ) -> dict[int, list[float]]:
        """Partition ayah_bbox into non-overlapping RTL word boxes from clicked word centers."""
        ax1, ay1, ax2, ay2 = ayah_bbox
        if not rtl_centers:
            return {}

        rows: list[list[tuple[int, float, float]]] = [[(1, rtl_centers[0][0], rtl_centers[0][1])]]
        line_y_tol = max(0.025, (ay2 - ay1) * 0.28)
        for idx, (cx, cy) in enumerate(rtl_centers[1:], start=2):
            prev_row = rows[-1]
            row_mean_y = sum(item[2] for item in prev_row) / len(prev_row)
            prev_cx = prev_row[-1][1]
            if (cx > prev_cx + 0.15) or (abs(cy - row_mean_y) > line_y_tol):
                rows.append([(idx, cx, cy)])
            else:
                prev_row.append((idx, cx, cy))

        rows.sort(key=lambda r: sum(item[2] for item in r) / len(r))
        row_ys = [sum(item[2] for item in r) / len(r) for r in rows]

        boxes: dict[int, list[float]] = {}
        for r_idx, row in enumerate(rows):
            ry1 = ay1 if r_idx == 0 else (row_ys[r_idx - 1] + row_ys[r_idx]) / 2.0
            ry2 = ay2 if r_idx == len(rows) - 1 else (row_ys[r_idx] + row_ys[r_idx + 1]) / 2.0
            row_rtl = sorted(row, key=lambda item: item[1], reverse=True)
            for j, (word_index, cx, _) in enumerate(row_rtl):
                wx2 = ax2 if j == 0 else (row_rtl[j - 1][1] + cx) / 2.0
                wx1 = ax1 if j == len(row_rtl) - 1 else (cx + row_rtl[j + 1][1]) / 2.0
                boxes[word_index] = [
                    max(ax1, min(wx1, wx2)),
                    max(ay1, min(ry1, ry2)),
                    min(ax2, max(wx1, wx2)),
                    min(ay2, max(ry1, ry2)),
                ]
        return boxes

    def draw_overlay(self, canvas: np.ndarray) -> None:
        """Render current box-mapping progress, drag rectangle, and word clicks onto canvas."""
        h, w = canvas.shape[:2]
        with self._lock:
            if not self.active or self._verse_idx >= len(self._layout.verses):
                return

            for v_bbox, w_boxes in self._mapped.values():
                v_poly = self._calibrator.page_bbox_to_camera_poly(v_bbox, w, h)
                cv2.polylines(canvas, [v_poly], True, (180, 180, 60), 1)
                for wb in w_boxes.values():
                    w_poly = self._calibrator.page_bbox_to_camera_poly(wb, w, h)
                    cv2.polylines(canvas, [w_poly], True, (80, 200, 120), 1)

            if self._current_ayah_bbox is not None:
                c_poly = self._calibrator.page_bbox_to_camera_poly(self._current_ayah_bbox, w, h)
                cv2.polylines(canvas, [c_poly], True, (0, 215, 255), 2)

            if self._drag_start_cam is not None and self._drag_cur_cam is not None:
                p1 = (int(self._drag_start_cam[0] * w), int(self._drag_start_cam[1] * h))
                p2 = (int(self._drag_cur_cam[0] * w), int(self._drag_cur_cam[1] * h))
                cv2.rectangle(canvas, p1, p2, (0, 215, 255), 2)

            for idx, (cx, cy) in enumerate(self._word_centers, start=1):
                px, py = self._calibrator.page_to_camera_px(cx, cy, w, h)
                cv2.circle(canvas, (px, py), 5, (50, 235, 100), -1)
                cv2.putText(
                    canvas, str(idx), (px + 6, py - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 235, 100), 2,
                )

            verse = self._layout.verses[self._verse_idx]
            vk = verse["verse_key"]
            n_words = len(verse.get("words", []))
            if self._stage == "drag_ayah":
                msg = (
                    f"MAP {self._verse_idx + 1}/{len(self._layout.verses)} ({vk}): "
                    "Drag box around Ayah (Right-click=back, Esc=cancel)"
                )
            else:
                msg = (
                    f"MAP {vk} word {len(self._word_centers) + 1}/{n_words} (RTL): "
                    "Click word center ('s'=even split, Right-click=undo)"
                )
            cv2.putText(canvas, msg, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 215, 255), 2)


def _order_quad_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points as [Top-Left, Top-Right, Bottom-Right, Bottom-Left]."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def detect_page_border(frame: np.ndarray) -> list[list[float]] | None:
    """Detect the largest quadrilateral inner/outer Mushaf page border in normalized coords."""
    if frame is None or frame.size == 0:
        return None
    h, w = frame.shape[:2]
    if h <= 0 or w <= 0:
        return None

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 120)
    kernel = np.ones((3, 3), np.uint8)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    frame_area = float(w * h)
    best_quad: np.ndarray | None = None
    best_area = 0.0

    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:15]:
        area = float(cv2.contourArea(cnt))
        if area < frame_area * 0.10 or area > frame_area * 0.96:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx) and area > best_area:
            best_area = area
            best_quad = approx.reshape(4, 2).astype(np.float32)

    if best_quad is None:
        return None

    ordered = _order_quad_corners(best_quad)
    return [
        [round(max(0.0, min(1.0, float(pt[0]) / float(w))), 5),
         round(max(0.0, min(1.0, float(pt[1]) / float(h))), 5)]
        for pt in ordered
    ]


class VisionTracker:
    """Captures webcam frames in a background thread and resolves Mushaf finger gestures."""

    WINDOW_NAME = "IqraLens - Mushaf Vision Tracker"

    def __init__(
        self,
        camera_index: int = 0,
        layout_path: str | Path | None = None,
        page_number: int = 1,
        left_page_number: int | None = None,
        layouts_dir: str | Path = "./page_layouts",
        calibration_path: str | Path = "./calibration.json",
        model_path: str | Path = "./cache/hand_landmarker.task",
        dwell_seconds: float = 0.5,
        double_tap_window: float = 0.55,
        leave_pause_seconds: float = 0.4,
        word_cooldown: float = 1.5,
        ema_alpha: float = 0.35,
        min_cutoff: float = 1.2,
        beta: float = 0.04,
        d_cutoff: float = 1.0,
        deadband: float = DEFAULT_PAGE_DEADBAND,
        y_offset: float | None = None,
        live_border_enabled: bool = False,
        auto_white_balance: bool = True,
        auto_page_detect: bool = True,
        on_frame: Callable[[np.ndarray, dict[str, Any]], None] | None = None,
        on_page_detected: Callable[[int, int | None], None] | None = None,
        is_audio_playing: Callable[[], bool] | None = None,
        is_ayah_paused: Callable[[], bool] | None = None,
        is_word_playing: Callable[[], bool] | None = None,
        on_ayah_trigger: Callable[[str, int | None], None] | Callable[[str], None] | None = None,
        on_ayah_pause: Callable[[], None] | None = None,
        on_ayah_resume: Callable[[], None] | None = None,
        on_word_trigger: Callable[[str, int], None] | None = None,
    ) -> None:
        self.camera_index = int(camera_index)
        self.layouts_dir = Path(layouts_dir)
        self.calibrator = PageCalibrator(calibration_path)
        self.right_layout: PageLayout = (
            PageLayout(layout_path)
            if layout_path is not None
            else PageLayout.for_page(page_number, layouts_dir=self.layouts_dir)
        )
        self.left_layout: PageLayout | None = (
            PageLayout.for_page(left_page_number, layouts_dir=self.layouts_dir)
            if left_page_number is not None
            else None
        )
        self.layout = self.right_layout
        self.mapper = PageBoxMapper(self.right_layout, self.calibrator)
        self.model_path = Path(model_path)
        self.ema_alpha = float(ema_alpha)
        self.auto_white_balance = bool(auto_white_balance)
        self._wb_gains: np.ndarray = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        self._wb_lut_ramp: np.ndarray = np.arange(256, dtype=np.float32)[:, None]
        if y_offset is not None:
            self.calibrator.set_y_offset(y_offset, persist=False)
        self.y_offset = self.calibrator.y_offset
        self._ema_xy: tuple[float, float] | None = None
        self._page_filter = OneEuroFilter2D(
            min_cutoff=min_cutoff,
            beta=beta,
            d_cutoff=d_cutoff,
            deadband=deadband,
        )
        self._last_filter_side: str | None = None
        self._last_spread_side: str | None = None
        self.gestures = GestureDetector(
            dwell_seconds=dwell_seconds,
            double_tap_window=double_tap_window,
            leave_pause_seconds=leave_pause_seconds,
            word_cooldown=word_cooldown,
            is_audio_playing=is_audio_playing,
            is_ayah_paused=is_ayah_paused,
            is_word_playing=is_word_playing,
            on_ayah_trigger=on_ayah_trigger,
            on_ayah_pause=on_ayah_pause,
            on_ayah_resume=on_ayah_resume,
            on_word_trigger=on_word_trigger,
        )

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest_frame: np.ndarray | None = None
        self._latest_raw_frame: np.ndarray | None = None
        self._detected_border_corners: list[list[float]] | None = None
        self.live_border_enabled: bool = bool(live_border_enabled)
        self._on_frame: Callable[[np.ndarray, dict[str, Any]], None] | None = on_frame
        self._on_page_detected: Callable[[int, int | None], None] | None = on_page_detected
        self.auto_page_detect: bool = bool(auto_page_detect)
        self._detect_state: str = "LOCKED"
        self._prev_book_thumb: np.ndarray | None = None
        self._prev_book_mask: np.ndarray | None = None
        self._locked_book_thumb: np.ndarray | None = None
        self._page_thumb_history: dict[tuple[int, int | None], np.ndarray] = {}
        self._turn_motion_samples: list[tuple[float, float, float]] = []
        self._ref_change_streak: int = 0
        self._turn_still_since: float | None = None
        self._settling_still_count: int = 0
        self._last_error: str | None = None
        self._state: dict[str, Any] = {
            "hand_detected": False,
            "cam_xy": None,
            "page_xy": None,
            "active_side": None,
            "active_page_num": None,
            "right_page": self.right_layout.page,
            "left_page": self.left_layout.page if self.left_layout is not None else None,
            "spread_mode": self.calibrator.spread_mode,
            "verse_key": None,
            "word_index": None,
            "dwell_progress": 0.0,
            "latched_verse_key": None,
            "ayah_just_finished": False,
            "calibrated": self.calibrator.is_calibrated,
            "calibrating": False,
            "pending_corners": 0,
            "mapping": False,
            "live_border_enabled": self.live_border_enabled,
            "border_detected": False,
            "auto_page_detect": self.auto_page_detect,
            "page_detect_state": self._detect_state,
        }

    def set_dwell_seconds(self, seconds: float) -> None:
        """Update the ayah dwell trigger duration at runtime."""
        self.gestures.configure(dwell_seconds=seconds)

    def set_double_tap_window(self, seconds: float) -> None:
        """Update the word double-tap detection window at runtime."""
        self.gestures.configure(double_tap_window=seconds)

    def set_word_cooldown(self, seconds: float) -> None:
        """Update the cooldown between double-tap word triggers at runtime."""
        self.gestures.configure(word_cooldown=seconds)

    def set_ema_alpha(self, alpha: float) -> None:
        """Update the EMA smoothing factor (0..1) at runtime."""
        with self._lock:
            self.ema_alpha = min(1.0, max(0.05, float(alpha)))

    def set_smoothing(
        self,
        min_cutoff: float | None = None,
        beta: float | None = None,
        d_cutoff: float | None = None,
        deadband: float | None = None,
    ) -> None:
        """Update the page-local One-Euro filter and micro-deadband parameters at runtime."""
        with self._lock:
            self._page_filter.configure(
                min_cutoff=min_cutoff,
                beta=beta,
                d_cutoff=d_cutoff,
                deadband=deadband,
            )

    def set_y_offset(self, offset: float, persist: bool = True) -> float:
        """Update the upward vertical pointer offset (subtracted from mapped_y) at runtime."""
        updated = self.calibrator.set_y_offset(offset, persist=persist)
        with self._lock:
            self.y_offset = updated
        return updated

    def _reset_page_detector_locked(self, clear_history: bool = False) -> None:
        self._detect_state = "LOCKED"
        self._prev_book_thumb = None
        self._prev_book_mask = None
        self._locked_book_thumb = None
        self._turn_motion_samples.clear()
        if clear_history:
            self._page_thumb_history.clear()
        self._ref_change_streak = 0
        self._turn_still_since = None
        self._settling_still_count = 0
        self._state["page_detect_state"] = "LOCKED"

    def set_spread_mode(self, enabled: bool, persist: bool = True) -> bool:
        """Enable or disable two-page spread routing at runtime."""
        updated = self.calibrator.set_spread_mode(enabled, persist=persist)
        self.calibrator.reset_spread_state()
        with self._lock:
            self._state["spread_mode"] = updated
            self._page_filter.reset()
            self._last_filter_side = None
            self._last_spread_side = None
            self._reset_page_detector_locked(clear_history=True)
        self.gestures.reset()
        return updated

    def set_live_border(self, enabled: bool) -> bool:
        """Enable or disable live inner-border detection overlay."""
        with self._lock:
            self.live_border_enabled = bool(enabled)
            if not self.live_border_enabled:
                self._detected_border_corners = None
            self._state["live_border_enabled"] = self.live_border_enabled
            if not self.live_border_enabled:
                self._state["border_detected"] = False
            return self.live_border_enabled

    def set_auto_page_detect(self, enabled: bool) -> bool:
        """Enable or disable automatic page-turn detection."""
        with self._lock:
            self.auto_page_detect = bool(enabled)
            if not self.auto_page_detect:
                self._reset_page_detector_locked()
            self._state["auto_page_detect"] = self.auto_page_detect
            self._state["page_detect_state"] = self._detect_state
            return self.auto_page_detect

    def set_on_page_detected(
        self, callback: Callable[[int, int | None], None] | None
    ) -> None:
        """Register or clear a callback invoked with (right_page, left_page) when a page turns."""
        with self._lock:
            self._on_page_detected = callback

    def set_on_frame(self, callback: Callable[[np.ndarray, dict[str, Any]], None] | None) -> None:
        """Register or clear a callback invoked with (annotated_bgr, state_dict) per frame."""
        with self._lock:
            self._on_frame = callback

    def capture_border(self) -> bool:
        """Snap the auto-detected inner border into 4-corner homography calibration."""
        with self._lock:
            corners = self._detected_border_corners
            raw = None if self._latest_raw_frame is None else self._latest_raw_frame.copy()
        if corners is None and raw is not None:
            corners = detect_page_border(raw)
        if corners is None:
            return False
        self.calibrator.set_corners(corners)
        self.gestures.reset()
        with self._lock:
            self._state["calibrated"] = self.calibrator.is_calibrated
            self._state["calibrating"] = self.calibrator.calibrating
            self._state["pending_corners"] = len(self.calibrator.pending_corners)
            self._reset_page_detector_locked(clear_history=True)
        return True

    def adjust_y_offset(self, delta: float, persist: bool = True) -> float:
        """Increment or decrement y_offset in real time and save to calibration.json."""
        with self._lock:
            current = self.y_offset
        return self.set_y_offset(current + delta, persist=persist)

    def load_page_layout(
        self,
        layout_path: str | Path,
        left_layout_path: str | Path | None = None,
    ) -> None:
        """Switch the active Mushaf page layout(s) at runtime from JSON file path(s)."""
        new_right = PageLayout(layout_path)
        new_left = PageLayout(left_layout_path) if left_layout_path is not None else None
        with self._lock:
            self.right_layout = new_right
            self.left_layout = new_left
            self.layout = new_right
            left_p = new_left.page if new_left is not None else None
            self._state["right_page"] = new_right.page
            self._state["left_page"] = left_p
            self._page_filter.reset()
            self._last_filter_side = None
            self._last_spread_side = None
            self._reset_page_detector_locked()
            self._locked_book_thumb = self._page_thumb_history.get((new_right.page, left_p))
        self.calibrator.reset_spread_state()
        self.gestures.reset()

    def load_page(
        self,
        page_number: int,
        layouts_dir: str | Path | None = None,
        left_page_number: int | None = None,
    ) -> PageLayout:
        """Load page_layouts/page_{page_number}.json (and optional left_page_number)."""
        right_layout, _ = self.load_spread(
            right_page=page_number,
            left_page=left_page_number,
            layouts_dir=layouts_dir,
        )
        return right_layout

    def load_spread(
        self,
        right_page: int,
        left_page: int | None = None,
        layouts_dir: str | Path | None = None,
    ) -> tuple[PageLayout, PageLayout | None]:
        """Load right_layout (page P) and optional left_layout (page P+1) into VisionTracker."""
        target_dir = self.layouts_dir if layouts_dir is None else Path(layouts_dir)
        new_right = PageLayout.for_page(right_page, layouts_dir=target_dir)
        new_left = (
            PageLayout.for_page(left_page, layouts_dir=target_dir)
            if left_page is not None
            else None
        )
        with self._lock:
            self.right_layout = new_right
            self.left_layout = new_left
            self.layout = new_right
            left_p = new_left.page if new_left is not None else None
            self._state["right_page"] = new_right.page
            self._state["left_page"] = left_p
            self._page_filter.reset()
            self._last_filter_side = None
            self._last_spread_side = None
            self._reset_page_detector_locked()
            self._locked_book_thumb = self._page_thumb_history.get((new_right.page, left_p))
        self.calibrator.reset_spread_state()
        self.gestures.reset()
        return new_right, new_left

    def resolve_point(
        self,
        side: str | None,
        local_x: float | None,
        target_y: float,
    ) -> tuple[int | None, str | None, int | None]:
        """Route local_x, target_y to right_layout or left_layout; return (page_num, verse_key, word_index)."""
        with self._lock:
            spread_mode = self.calibrator.spread_mode
            right_layout = self.right_layout
            left_layout = self.left_layout

        if not spread_mode:
            if local_x is None:
                return None, None, None
            vk, wi = right_layout.resolve(local_x, target_y)
            return right_layout.page, vk, wi

        if side == "right" and local_x is not None:
            vk, wi = right_layout.resolve(local_x, target_y)
            return right_layout.page, vk, wi
        if side == "left" and local_x is not None and left_layout is not None:
            vk, wi = left_layout.resolve(local_x, target_y)
            return left_layout.page, vk, wi
        return None, None, None

    def start(self) -> None:
        """Start the background camera capture and MediaPipe hand tracking thread."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._last_error = None
            self._thread = threading.Thread(
                target=self._capture_loop,
                daemon=True,
                name="iqralens-vision-tracker",
            )
            self._thread.start()

    def stop(self) -> None:
        """Stop the background capture thread and release camera resources."""
        self._stop_event.set()
        with self._lock:
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        with self._lock:
            self._thread = None

    def get_latest_frame_array(self) -> np.ndarray | None:
        """Return a copy of the latest annotated BGR frame as a NumPy array."""
        with self._lock:
            return None if self._latest_frame is None else self._latest_frame.copy()

    def get_latest_frame(self, jpeg_quality: int = 85) -> bytes | None:
        """Return the latest annotated OpenCV frame encoded as JPEG bytes for FastAPI streaming."""
        frame = self.get_latest_frame_array()
        if frame is None:
            return None
        ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
        )
        return encoded.tobytes() if ok else None

    def get_state(self) -> dict[str, Any]:
        """Return the latest fingertip tracking and gesture state."""
        with self._lock:
            return dict(self._state)

    def _open_camera(self) -> cv2.VideoCapture:
        if os.name == "nt":
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_AUTO_WB, 1)
                return cap
            cap.release()
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            cap.release()
            raise VisionTrackerError(
                f"Could not open webcam at camera_index={self.camera_index}."
            )
        return cap

    def _smooth_xy(self, raw_x: float, raw_y: float) -> tuple[float, float]:
        with self._lock:
            alpha = self.ema_alpha
            prev = self._ema_xy
            if prev is None:
                smoothed = (raw_x, raw_y)
            else:
                smoothed = (
                    alpha * raw_x + (1.0 - alpha) * prev[0],
                    alpha * raw_y + (1.0 - alpha) * prev[1],
                )
            self._ema_xy = smoothed
            return smoothed

    def _capture_loop(self) -> None:
        cap: cv2.VideoCapture | None = None
        backend: _HandLandmarkBackend | None = None
        try:
            backend = create_hand_backend(self.model_path)
            cap = self._open_camera()

            t0 = time.monotonic()
            last_ts_ms = -1

            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.01)
                    continue

                now = time.monotonic()
                ts_ms = max(last_ts_ms + 1, int((now - t0) * 1000))
                last_ts_ms = ts_ms

                annotated = self.step_frame(frame, backend, now, ts_ms)
                with self._lock:
                    self._latest_frame = annotated
                    state_snapshot = dict(self._state)
                    cb = self._on_frame
                if cb is not None:
                    cb(annotated, state_snapshot)
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
        finally:
            if cap is not None:
                cap.release()
            if backend is not None:
                backend.close()

    def step_frame(
        self,
        frame: np.ndarray,
        backend: _HandLandmarkBackend,
        now: float,
        timestamp_ms: int,
    ) -> np.ndarray:
        """Process a single BGR camera frame and return the annotated frame."""
        return self._process_frame(frame, backend, now, timestamp_ms)

    def _apply_auto_wb(self, frame: np.ndarray) -> np.ndarray:
        """Apply fast EMA-smoothed highlight white balance to neutralize DirectShow green tint."""
        if not self.auto_white_balance or frame is None or frame.size == 0:
            return frame

        small = cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA)
        lum = small.mean(axis=2)
        lo = float(np.percentile(lum, 70))
        hi = min(245.0, float(np.percentile(lum, 97)))
        if hi > lo:
            mask = (lum >= lo) & (lum <= hi)
            if int(mask.sum()) >= 50:
                means = small[mask].mean(axis=0)
                if float(means.mean()) >= 30.0:
                    target = float(means.mean())
                    raw_gains = np.clip(target / np.maximum(means, 1.0), 0.72, 1.38).astype(np.float32)
                    if np.allclose(self._wb_gains, 1.0):
                        self._wb_gains = raw_gains
                    else:
                        self._wb_gains = 0.15 * raw_gains + 0.85 * self._wb_gains

        lut = np.clip(self._wb_lut_ramp * self._wb_gains[None, :], 0, 255).astype(np.uint8)
        return cv2.LUT(frame, lut.reshape(1, 256, 3))

    def _process_frame(
        self,
        frame: np.ndarray,
        backend: _HandLandmarkBackend,
        now: float,
        timestamp_ms: int,
    ) -> np.ndarray:
        frame = self._apply_auto_wb(frame)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tip = backend.detect_index_tip(rgb, timestamp_ms)
        hand_landmarks: list[tuple[float, float]] | None = (
            getattr(backend, "last_hand_landmarks", None) if tip is not None else None
        )

        with self._lock:
            self._latest_raw_frame = frame
            live_border = self.live_border_enabled

        detected_corners = detect_page_border(frame) if live_border else None
        with self._lock:
            self._detected_border_corners = detected_corners

        cam_xy: tuple[float, float] | None = None
        raw_y: float | None = None
        page_xy: tuple[float, float] | None = None
        spread_xy: tuple[float, float] | None = None
        active_side: str | None = None
        active_page_num: int | None = None
        verse_key: str | None = None
        word_index: int | None = None
        spread_mode = self.calibrator.spread_mode

        mapped_xy: tuple[float, float] | None = None
        if tip is None:
            self.calibrator.reset_spread_state()
            with self._lock:
                self._ema_xy = None
                self._page_filter.reset()
                self._last_filter_side = None
                self._last_spread_side = None
        else:
            cam_xy = self._smooth_xy(tip[0], tip[1])
            raw_y = float(tip[1])
            mapped_x, mapped_y = self.calibrator.camera_to_page(cam_xy[0], cam_xy[1])
            mapped_xy = (mapped_x, mapped_y)
            with self._lock:
                y_offset = self.y_offset
                prev_spread_side = self._last_spread_side
            if spread_mode:
                active_side, local_x, local_y = self.calibrator.resolve_spread_point(
                    mapped_x, mapped_y, prev_side=prev_spread_side
                )
                with self._lock:
                    self._last_spread_side = active_side
                    if active_side in ("right", "left") and local_x is not None:
                        if self._last_filter_side != active_side:
                            self._page_filter.reset()
                            self._last_filter_side = active_side
                        filt_x, filt_y = self._page_filter.filter(local_x, local_y, now)
                        filt_x = min(1.0, max(0.0, filt_x))
                    else:
                        self._page_filter.reset()
                        self._last_filter_side = None
                        filt_x, filt_y = None, local_y

                if filt_x is not None:
                    target_y = filt_y - y_offset
                    spread_x = (filt_x * 0.5 + 0.5) if active_side == "right" else (filt_x * 0.5)
                    spread_xy = (spread_x, target_y)
                    active_page_num, verse_key, word_index = self.resolve_point(
                        active_side, filt_x, target_y
                    )
                    page_xy = (filt_x, target_y) if active_page_num is not None else None
                else:
                    target_y = local_y - y_offset
                    spread_xy = (mapped_x, target_y)
                    page_xy = None
            else:
                with self._lock:
                    self._last_spread_side = None
                    if 0.0 <= mapped_x <= 1.0:
                        if self._last_filter_side != "single":
                            self._page_filter.reset()
                            self._last_filter_side = "single"
                        filt_x, filt_y = self._page_filter.filter(mapped_x, mapped_y, now)
                    else:
                        self._page_filter.reset()
                        self._last_filter_side = None
                        filt_x, filt_y = mapped_x, mapped_y
                target_y = filt_y - y_offset
                spread_xy = (filt_x, target_y)
                page_xy = (filt_x, target_y)
                active_page_num, verse_key, word_index = self.resolve_point(
                    None, filt_x, target_y
                )

        if self.mapper.active or self.calibrator.calibrating:
            gesture = GestureUpdate()
            detect_state = "LOCKED"
        else:
            gesture = self.gestures.update(now, page_xy, raw_y, verse_key, word_index)
            detect_state = self._update_page_detector(
                frame=frame,
                now=now,
                mapped_xy=mapped_xy,
                hand_landmarks=hand_landmarks,
                spread_mode=spread_mode,
            )

        with self._lock:
            right_page = self.right_layout.page
            left_page = self.left_layout.page if self.left_layout is not None else None
            self._state = {
                "hand_detected": cam_xy is not None,
                "cam_xy": cam_xy,
                "page_xy": page_xy,
                "active_side": active_side,
                "active_page_num": active_page_num,
                "right_page": right_page,
                "left_page": left_page,
                "spread_mode": spread_mode,
                "verse_key": verse_key,
                "word_index": word_index,
                "dwell_progress": gesture.dwell_progress,
                "latched_verse_key": gesture.latched_verse_key,
                "ayah_just_finished": gesture.ayah_just_finished,
                "calibrated": self.calibrator.is_calibrated,
                "calibrating": self.calibrator.calibrating,
                "pending_corners": len(self.calibrator.pending_corners),
                "mapping": self.mapper.active,
                "live_border_enabled": live_border,
                "border_detected": detected_corners is not None,
                "auto_page_detect": self.auto_page_detect,
                "page_detect_state": detect_state,
            }

        return self._draw_feedback(
            frame,
            cam_xy=cam_xy,
            page_xy=spread_xy,
            verse_key=verse_key,
            word_index=word_index,
            gesture=gesture,
            active_side=active_side,
            active_page_num=active_page_num,
            detected_corners=detected_corners if live_border else None,
        )

    def _warp_book_thumbnail(self, frame: np.ndarray) -> np.ndarray | None:
        """Warp calibrated book quad into a 160x120 grayscale thumbnail for turn detection."""
        if frame is None or frame.size == 0 or not self.calibrator.is_calibrated:
            return None
        h, w = frame.shape[:2]
        if h <= 0 or w <= 0:
            return None
        thumb_w, thumb_h = 160, 120
        src_pts = self.calibrator.page_bbox_to_camera_poly(
            [0.0, 0.0, 1.0, 1.0], w, h, side=None
        ).astype(np.float32)
        # Note: in spread_mode=True, side=None leaves [0, 0, 1, 1] covering the entire spread
        dst_pts = np.array(
            [[0.0, 0.0], [float(thumb_w), 0.0], [float(thumb_w), float(thumb_h)], [0.0, float(thumb_h)]],
            dtype=np.float32,
        )
        warp_m = cv2.getPerspectiveTransform(src_pts, dst_pts)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        return cv2.warpPerspective(gray, warp_m, (thumb_w, thumb_h))

    @staticmethod
    def _normalized_thumb_diff_frac(
        cur_thumb: np.ndarray,
        ref_thumb: np.ndarray,
        mask: np.ndarray,
        pixel_delta: float,
    ) -> float:
        """Compare two thumbnails after mean-brightness normalization."""
        cur_f = cur_thumb.astype(np.float32)
        ref_f = ref_thumb.astype(np.float32)
        cur_norm = np.clip(cur_f - float(cur_f.mean()) + 128.0, 0.0, 255.0)
        ref_norm = np.clip(ref_f - float(ref_f.mean()) + 128.0, 0.0, 255.0)
        diff = np.abs(cur_norm - ref_norm)
        valid = diff[mask] if np.any(mask) else diff.reshape(-1)
        return float((valid > pixel_delta).mean())

    @staticmethod
    def _step_page_pair(
        cur_right: int,
        spread_mode: bool,
        direction: int,
    ) -> tuple[int, int | None]:
        """Compute adjacent page/spread pair for forward (direction > 0) or backward (< 0)."""
        if not spread_mode:
            next_p = min(604, cur_right + 1) if direction > 0 else max(1, cur_right - 1)
            return next_p, None
        if direction > 0:
            next_r = min(603, cur_right + 2 if cur_right % 2 == 1 else cur_right + 1)
        else:
            next_r = max(1, cur_right - 2 if cur_right % 2 == 1 else cur_right - 3)
        return next_r, min(604, next_r + 1)

    @staticmethod
    def _measure_turn_motion(
        diff: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[float, float, float, float]:
        """Return (moving_frac, motion_centroid_x, left_frac, right_frac)."""
        active = (diff > PAGE_TURN_PIXEL_DELTA) & mask
        valid_count = int(mask.sum()) if np.any(mask) else diff.size
        moving_frac = float(active.sum()) / float(max(1, valid_count))

        w = diff.shape[1]
        half = max(1, w // 2)
        left_mask = mask[:, :half]
        right_mask = mask[:, half:]
        left_valid = int(left_mask.sum()) or left_mask.size
        right_valid = int(right_mask.sum()) or right_mask.size
        left_frac = float(active[:, :half].sum()) / float(max(1, left_valid))
        right_frac = float(active[:, half:].sum()) / float(max(1, right_valid))

        weights = np.where(active, diff.astype(np.float32), 0.0)
        total_w = float(weights.sum())
        if total_w > 1e-3 and w > 1:
            xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
            cx = float((weights * xs).sum() / total_w)
        else:
            cx = 0.5
        return moving_frac, cx, left_frac, right_frac

    def _infer_turn_direction_locked(self) -> int:
        """Infer +1 (forward: L->R in RTL Mushaf) or -1 (backward: R->L) from motion samples."""
        samples = self._turn_motion_samples
        if not samples:
            return 1
        if len(samples) >= 2:
            k = max(1, len(samples) // 3)
            early_cx = sum(s[0] for s in samples[:k]) / float(k)
            late_cx = sum(s[0] for s in samples[-k:]) / float(k)
            dx = late_cx - early_cx
            if dx > 0.06:
                return 1
            if dx < -0.06:
                return -1

        # Fallback for rapid 1-2 frame flips: which half moved first?
        first_k = max(1, min(3, len(samples)))
        early_left = sum(s[1] for s in samples[:first_k]) / float(first_k)
        early_right = sum(s[2] for s in samples[:first_k]) / float(first_k)
        if early_right > early_left + 0.04:
            return -1
        return 1

    def _save_page_history_locked(
        self,
        pair: tuple[int, int | None],
        thumb: np.ndarray,
    ) -> None:
        self._page_thumb_history[pair] = thumb.copy()
        while len(self._page_thumb_history) > 16:
            oldest = next(iter(self._page_thumb_history))
            self._page_thumb_history.pop(oldest, None)

    def _build_hand_exclusion_mask(
        self,
        thumb_shape: tuple[int, int],
        mapped_xy: tuple[float, float] | None,
        hand_landmarks: list[tuple[float, float]] | None,
    ) -> np.ndarray:
        """Build a boolean mask (True = clear book paper, False = hand/wrist/shadow)."""
        h, w = thumb_shape
        mask_u8 = np.full((h, w), 255, dtype=np.uint8)

        if hand_landmarks and len(hand_landmarks) >= 10:
            pts: list[list[float]] = []
            for lx, ly in hand_landmarks:
                mx, my = self.calibrator.camera_to_page(lx, ly)
                pts.append([mx * w, my * h])
            pts_arr = np.array(pts, dtype=np.float32)

            # Extrapolate wrist/forearm shadow backward from middle MCP -> wrist
            wrist = pts_arr[0]
            mid_mcp = pts_arr[9]
            arm_vec = wrist - mid_mcp
            arm_len = float(np.linalg.norm(arm_vec))
            if arm_len > 1.0:
                perp = np.array([-arm_vec[1], arm_vec[0]], dtype=np.float32) * 0.45
                ext1 = wrist + arm_vec * 1.6 + perp
                ext2 = wrist + arm_vec * 1.6 - perp
                pts_arr = np.vstack([pts_arr, ext1, ext2])

            hull = cv2.convexHull(np.round(pts_arr).astype(np.int32))
            cv2.fillConvexPoly(mask_u8, hull, 0)
            kernel = np.ones((21, 21), dtype=np.uint8)
            mask_u8 = cv2.erode(mask_u8, kernel)
        elif mapped_xy is not None and 0.0 <= mapped_xy[0] <= 1.0 and 0.0 <= mapped_xy[1] <= 1.0:
            fx = int(round(mapped_xy[0] * w))
            fy = int(round(mapped_xy[1] * h))
            cv2.circle(mask_u8, (fx, fy), 24, 0, -1)

        return mask_u8 > 0

    def _update_page_detector(
        self,
        frame: np.ndarray,
        now: float,
        mapped_xy: tuple[float, float] | None,
        hand_landmarks: list[tuple[float, float]] | None,
        spread_mode: bool,
    ) -> str:
        """Advance LOCKED -> TURNING -> SETTLING state machine for forward/backward turns."""
        if not self.calibrator.is_calibrated:
            with self._lock:
                self._reset_page_detector_locked()
                return self._detect_state

        thumb = self._warp_book_thumbnail(frame)
        if thumb is None:
            with self._lock:
                return self._detect_state

        blur_thumb = cv2.GaussianBlur(thumb, (5, 5), 0)
        mask = self._build_hand_exclusion_mask(blur_thumb.shape, mapped_xy, hand_landmarks)
        hand_present = (mapped_xy is not None) or (hand_landmarks is not None)

        moving_frac = 0.0
        motion_cx = 0.5
        left_frac = 0.0
        right_frac = 0.0
        ref_changed = False
        with self._lock:
            prev_thumb = self._prev_book_thumb
            prev_mask = self._prev_book_mask
            locked_thumb = self._locked_book_thumb
            self._prev_book_thumb = blur_thumb
            self._prev_book_mask = mask
            auto_enabled = self.auto_page_detect
            state = self._detect_state
            cur_right = self.right_layout.page
            cur_left = self.left_layout.page if self.left_layout is not None else None

        # Exclude pixels covered by the hand on either the previous or current frame
        motion_mask = mask if prev_mask is None else (mask & prev_mask)
        if prev_thumb is not None:
            diff = cv2.absdiff(blur_thumb, prev_thumb)
            moving_frac, motion_cx, left_frac, right_frac = self._measure_turn_motion(
                diff, motion_mask
            )

        # Only compare against the hand-free locked reference when no hand is covering the book
        if locked_thumb is not None and state == "LOCKED" and not hand_present:
            ref_frac = self._normalized_thumb_diff_frac(
                blur_thumb, locked_thumb, mask, PAGE_REF_CHANGE_DELTA
            )
            with self._lock:
                if ref_frac > PAGE_REF_CHANGE_FRAC:
                    self._ref_change_streak += 1
                else:
                    self._ref_change_streak = 0
                ref_changed = self._ref_change_streak >= 2
        else:
            with self._lock:
                self._ref_change_streak = 0

        turn_thresh = PAGE_TURN_HAND_AREA_FRAC if hand_present else PAGE_TURN_AREA_FRAC
        is_turning = (moving_frac > turn_thresh) or ref_changed
        is_still = moving_frac <= PAGE_STILL_AREA_FRAC
        unmasked_frac = float(mask.mean())
        center_obscured = (
            (
                mapped_xy is not None
                and 0.38 <= mapped_xy[0] <= 0.62
                and 0.20 <= mapped_xy[1] <= 0.80
            )
            or unmasked_frac < 0.55
        )

        if not auto_enabled:
            with self._lock:
                self._reset_page_detector_locked()
                return "LOCKED"

        emit_pages: tuple[int, int | None] | None = None

        if state == "LOCKED":
            if locked_thumb is None and is_still and not hand_present:
                with self._lock:
                    self._locked_book_thumb = blur_thumb
                    self._save_page_history_locked((cur_right, cur_left), blur_thumb)
            if is_turning:
                with self._lock:
                    self._detect_state = "TURNING"
                    self._ref_change_streak = 0
                    self._turn_still_since = None
                    self._settling_still_count = 0
                    self._turn_motion_samples.clear()
                    if moving_frac > PAGE_STILL_AREA_FRAC:
                        self._turn_motion_samples.append((motion_cx, left_frac, right_frac))
                    state = "TURNING"

        elif state == "TURNING":
            if moving_frac > PAGE_STILL_AREA_FRAC:
                with self._lock:
                    if len(self._turn_motion_samples) < 60:
                        self._turn_motion_samples.append((motion_cx, left_frac, right_frac))
            if moving_frac > turn_thresh:
                with self._lock:
                    self._turn_still_since = None
            elif is_still:
                with self._lock:
                    if self._turn_still_since is None:
                        self._turn_still_since = now
                    elif (now - self._turn_still_since) >= PAGE_SETTLE_STILL_SECONDS:
                        self._detect_state = "SETTLING"
                        self._turn_still_since = None
                        self._settling_still_count = 0
                        state = "SETTLING"

        elif state == "SETTLING":
            if moving_frac > turn_thresh:
                with self._lock:
                    self._detect_state = "TURNING"
                    self._turn_still_since = None
                    self._settling_still_count = 0
                    if len(self._turn_motion_samples) < 60:
                        self._turn_motion_samples.append((motion_cx, left_frac, right_frac))
                    state = "TURNING"
            elif is_still and not center_obscured:
                with self._lock:
                    self._settling_still_count += 1
                    ready = self._settling_still_count >= PAGE_SETTLE_FRAMES
                    ref_thumb_for_check = self._locked_book_thumb
                if ready:
                    page_changed = True
                    if ref_thumb_for_check is not None:
                        settled_frac = self._normalized_thumb_diff_frac(
                            blur_thumb, ref_thumb_for_check, mask, PAGE_REF_CHANGE_DELTA
                        )
                        page_changed = settled_frac > PAGE_SETTLE_CHANGE_FRAC

                    with self._lock:
                        cur_right = self.right_layout.page
                        cur_left = self.left_layout.page if self.left_layout is not None else None
                        prev_pair = self._step_page_pair(cur_right, spread_mode, -1)
                        next_pair = self._step_page_pair(cur_right, spread_mode, +1)
                        prev_hist = self._page_thumb_history.get(prev_pair) if prev_pair != (cur_right, cur_left) else None
                        next_hist = self._page_thumb_history.get(next_pair) if next_pair != (cur_right, cur_left) else None
                        motion_dir = self._infer_turn_direction_locked()

                        self._detect_state = "LOCKED"
                        if not hand_present:
                            self._locked_book_thumb = blur_thumb
                        self._ref_change_streak = 0
                        self._turn_still_since = None
                        self._settling_still_count = 0
                        self._turn_motion_samples.clear()
                        state = "LOCKED"
                        cb = self._on_page_detected

                    if page_changed:
                        direction = motion_dir
                        prev_diff = (
                            self._normalized_thumb_diff_frac(
                                blur_thumb, prev_hist, mask, PAGE_REF_CHANGE_DELTA
                            )
                            if prev_hist is not None
                            else None
                        )
                        next_diff = (
                            self._normalized_thumb_diff_frac(
                                blur_thumb, next_hist, mask, PAGE_REF_CHANGE_DELTA
                            )
                            if next_hist is not None
                            else None
                        )
                        if prev_diff is not None and prev_diff <= PAGE_SETTLE_CHANGE_FRAC:
                            if next_diff is None or prev_diff + 0.03 < next_diff:
                                direction = -1
                        elif next_diff is not None and next_diff <= PAGE_SETTLE_CHANGE_FRAC:
                            if prev_diff is None or next_diff + 0.03 < prev_diff:
                                direction = 1

                        target_pair = self._step_page_pair(cur_right, spread_mode, direction)
                        if not hand_present:
                            with self._lock:
                                self._save_page_history_locked(target_pair, blur_thumb)
                        if target_pair != (cur_right, cur_left):
                            emit_pages = target_pair
                    elif not hand_present:
                        with self._lock:
                            self._save_page_history_locked((cur_right, cur_left), blur_thumb)

                    if emit_pages is not None and cb is not None:
                        cb(emit_pages[0], emit_pages[1])

        return state

    def _draw_dashed_line(
        self,
        canvas: np.ndarray,
        p1: tuple[int, int],
        p2: tuple[int, int],
        color: tuple[int, int, int],
        thickness: int = 1,
        segments: int = 24,
    ) -> None:
        """Draw a subtle dashed line between two pixel endpoints."""
        for i in range(0, segments, 2):
            t1 = i / segments
            t2 = min(1.0, (i + 1) / segments)
            a = (
                int(round(p1[0] + (p2[0] - p1[0]) * t1)),
                int(round(p1[1] + (p2[1] - p1[1]) * t1)),
            )
            b = (
                int(round(p1[0] + (p2[0] - p1[0]) * t2)),
                int(round(p1[1] + (p2[1] - p1[1]) * t2)),
            )
            cv2.line(canvas, a, b, color, thickness, cv2.LINE_AA)

    def _draw_feedback(
        self,
        frame: np.ndarray,
        cam_xy: tuple[float, float] | None,
        page_xy: tuple[float, float] | None,
        verse_key: str | None,
        word_index: int | None,
        gesture: GestureUpdate,
        active_side: str | None = None,
        active_page_num: int | None = None,
        detected_corners: list[list[float]] | None = None,
    ) -> np.ndarray:
        canvas = frame.copy()
        h, w = canvas.shape[:2]
        spread_mode = self.calibrator.spread_mode

        # 1. Calibrated Mushaf page border, calibration corners, or box-mapping overlay
        if self.calibrator.calibrating:
            pending = list(self.calibrator.pending_corners)
            next_idx = len(pending)
            if next_idx < 4:
                if spread_mode:
                    prompt = f"CALIBRATING: {SPREAD_CORNER_PROMPTS[next_idx]} ({next_idx + 1}/4)"
                else:
                    prompt = f"CALIBRATING: Click {CORNER_LABELS[next_idx]} corner ({next_idx + 1}/4)"
            else:
                prompt = "CALIBRATING..."
            cv2.putText(
                canvas, prompt, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 215, 255), 2
            )
            for idx, (cx, cy) in enumerate(pending):
                px, py = int(cx * w), int(cy * h)
                cv2.circle(canvas, (px, py), 7, (0, 215, 255), -1)
                cv2.putText(
                    canvas, str(idx + 1), (px + 10, py - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 215, 255), 2,
                )
        elif self.mapper.active:
            if self.calibrator.is_calibrated:
                page_poly = self.calibrator.page_bbox_to_camera_poly([0.0, 0.0, 1.0, 1.0], w, h)
                cv2.polylines(canvas, [page_poly], isClosed=True, color=(200, 180, 60), thickness=1)
            self.mapper.draw_overlay(canvas)
        elif self.calibrator.is_calibrated:
            page_poly = self.calibrator.page_bbox_to_camera_poly([0.0, 0.0, 1.0, 1.0], w, h)
            cv2.polylines(canvas, [page_poly], isClosed=True, color=(200, 180, 60), thickness=2)
            if spread_mode:
                spine_poly = self.calibrator.page_bbox_to_camera_poly(
                    [SPINE_MIN_X, 0.0, SPINE_MAX_X, 1.0], w, h
                )
                overlay = canvas.copy()
                cv2.fillPoly(overlay, [spine_poly], (100, 175, 255))
                cv2.addWeighted(overlay, 0.14, canvas, 0.86, 0.0, canvas)
                top_l = self.calibrator.page_to_camera_px(SPINE_MIN_X, 0.0, w, h)
                bot_l = self.calibrator.page_to_camera_px(SPINE_MIN_X, 1.0, w, h)
                top_r = self.calibrator.page_to_camera_px(SPINE_MAX_X, 0.0, w, h)
                bot_r = self.calibrator.page_to_camera_px(SPINE_MAX_X, 1.0, w, h)
                self._draw_dashed_line(canvas, top_l, bot_l, (130, 200, 255), thickness=1)
                self._draw_dashed_line(canvas, top_r, bot_r, (130, 200, 255), thickness=1)
        else:
            cv2.putText(
                canvas,
                "Uncalibrated - press 'c' to calibrate, 'm' to map boxes",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 180, 255),
                2,
            )

        if detected_corners is not None and not self.calibrator.calibrating and not self.mapper.active:
            border_pts = np.array(
                [[int(c[0] * w), int(c[1] * h)] for c in detected_corners],
                dtype=np.int32,
            )
            cv2.polylines(canvas, [border_pts], isClosed=True, color=(255, 80, 220), thickness=2)
            for idx, (bx, by) in enumerate(border_pts):
                cv2.circle(canvas, (int(bx), int(by)), 5, (255, 80, 220), -1)
                cv2.putText(
                    canvas,
                    CORNER_LABELS[idx][:2],
                    (int(bx) + 6, int(by) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 80, 220),
                    1,
                )

        # 2. Active ayah and word bounding boxes (projected into right or left half in spread mode)
        with self._lock:
            right_layout = self.right_layout
            left_layout = self.left_layout
        box_side: str | None = None
        active_layout: PageLayout | None = right_layout
        if spread_mode:
            if active_side == "left" and left_layout is not None:
                box_side = "left"
                active_layout = left_layout
            elif active_side == "right":
                box_side = "right"
                active_layout = right_layout
            else:
                active_layout = None

        if not self.mapper.active and verse_key is not None and active_layout is not None:
            v_bbox = active_layout.get_verse_bbox(verse_key)
            if v_bbox:
                v_poly = self.calibrator.page_bbox_to_camera_poly(v_bbox, w, h, side=box_side)
                cv2.polylines(canvas, [v_poly], isClosed=True, color=(255, 200, 0), thickness=2)

            if word_index is not None:
                w_bbox = active_layout.get_word_bbox(verse_key, word_index)
                if w_bbox:
                    w_poly = self.calibrator.page_bbox_to_camera_poly(w_bbox, w, h, side=box_side)
                    cv2.polylines(canvas, [w_poly], isClosed=True, color=(50, 235, 100), thickness=2)

        # 3. Subtle actual fingertip dot + bright selection crosshair/target ring at (mapped_x, target_y)
        if not self.mapper.active and cam_xy is not None:
            fx = int(cam_xy[0] * w)
            fy = int(cam_xy[1] * h)
            cv2.circle(canvas, (fx, fy), 4, (175, 175, 175), -1)
            cv2.circle(canvas, (fx, fy), 5, (40, 40, 40), 1)

            if page_xy is not None:
                tx, ty = self.calibrator.page_to_camera_px(page_xy[0], page_xy[1], w, h)
                if spread_mode and active_side == "spine":
                    target_color = (140, 180, 220)
                else:
                    target_color = (50, 255, 120) if gesture.dwell_triggered else (0, 235, 255)
                cv2.drawMarker(
                    canvas, (tx, ty), target_color, cv2.MARKER_CROSS, 14, 2
                )
                cv2.circle(canvas, (tx, ty), 11, target_color, 1)

                if gesture.dwell_progress > 0.0 and active_side != "spine":
                    sweep = int(round(360 * gesture.dwell_progress))
                    cv2.ellipse(
                        canvas,
                        (tx, ty),
                        (20, 20),
                        -90,
                        0,
                        sweep,
                        target_color,
                        3,
                    )

        # 4. Status footer
        with self._lock:
            cur_offset = self.y_offset
        if gesture.latched_verse_key:
            latch_state = "FINISHED" if gesture.ayah_just_finished else "LATCHED"
            latch_tag = f" [{latch_state}:{gesture.latched_verse_key}]"
        else:
            latch_tag = ""
        side_tag = ""
        if spread_mode:
            if active_side == "spine":
                side_tag = "SPINE | "
            elif active_side in ("right", "left") and active_page_num is not None:
                side_tag = f"P{active_page_num} ({active_side[0].upper()}) | "
        label = (
            f"{side_tag}Verse: {verse_key or '-'} | Word: {word_index if word_index is not None else '-'}"
            f"{latch_tag} | Offset: {cur_offset:.3f}"
        )
        if page_xy is not None:
            label += f" | Target: ({page_xy[0]:.2f}, {page_xy[1]:.2f})"
        cv2.putText(
            canvas,
            label,
            (16, h - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (240, 240, 240),
            2,
        )
        return canvas

    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        frame = self.get_latest_frame_array()
        if frame is None:
            return
        h, w = frame.shape[:2]
        if w <= 0 or h <= 0:
            return
        cam_x, cam_y = x / float(w), y / float(h)

        if self.calibrator.calibrating:
            if event == cv2.EVENT_LBUTTONDOWN:
                completed = self.calibrator.add_corner(cam_x, cam_y)
                if completed:
                    print(f"Saved 4-corner calibration to {self.calibrator.calibration_path}")
        elif self.mapper.active:
            finished = self.mapper.handle_mouse(event, cam_x, cam_y)
            if finished:
                self.gestures.reset()
                print(f"Saved custom Mushaf layout boxes to {self.layout.layout_path}")

    def trigger_current_word(self) -> bool:
        """Manually trigger double-tap word rescue for the currently hovered word (Space key)."""
        state = self.get_state()
        vk = state.get("verse_key")
        wi = state.get("word_index")
        if vk is None or wi is None:
            return False
        return self.gestures.trigger_word(
            time.monotonic(), str(vk), int(wi), state.get("page_xy")
        )

    def run_preview(self) -> None:
        """Start background tracking and display the interactive OpenCV preview window."""
        self.start()
        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.WINDOW_NAME, self._on_mouse)
        print(
            "Controls: 'Space' = word rescue, 'c' = calibrate 4 corners, "
            "'m' = map boxes, '[' / ']' = tune y_offset (-/+ 0.005), 'r' = reset, 'q' = quit"
        )

        last_target: tuple[str | None, int | None] = (None, None)
        try:
            while True:
                with self._lock:
                    err = self._last_error
                if err:
                    raise VisionTrackerError(err)

                frame = self.get_latest_frame_array()
                if frame is not None:
                    cv2.imshow(self.WINDOW_NAME, frame)

                state = self.get_state()
                target = (state["verse_key"], state["word_index"])
                if not self.mapper.active and target != last_target and target != (None, None):
                    print(f"[HOVER] (verse_key={target[0]}, word_index={target[1]})")
                last_target = target

                key = cv2.waitKey(15) & 0xFF
                if key == ord("q"):
                    break
                if key == 27:
                    if self.mapper.active:
                        self.mapper.cancel()
                        print("Box mapping cancelled.")
                    else:
                        break
                elif key == ord("c"):
                    self.mapper.cancel()
                    self.calibrator.start_calibration()
                    print("Calibration started: click Top-Left, Top-Right, Bottom-Right, Bottom-Left.")
                elif key == ord("m"):
                    if not self.calibrator.is_calibrated:
                        print("Warning: page is uncalibrated. Press 'c' first for accurate page boxes.")
                    with self._lock:
                        layout = self.layout
                    self.mapper.start(layout)
                    print(
                        "Box-mapping mode started: drag rectangle around each ayah, "
                        "then click word centers RTL (or press 's' to split evenly)."
                    )
                elif key == ord("s") and self.mapper.active:
                    if self.mapper.auto_split_current_words():
                        self.gestures.reset()
                        print(f"Saved custom Mushaf layout boxes to {self.layout.layout_path}")
                elif key == ord(" ") and not self.mapper.active:
                    self.trigger_current_word()
                elif key == ord("["):
                    new_off = self.adjust_y_offset(-0.005)
                    print(f"y_offset decreased to {new_off:.3f} (saved to {self.calibrator.calibration_path})")
                elif key == ord("]"):
                    new_off = self.adjust_y_offset(0.005)
                    print(f"y_offset increased to {new_off:.3f} (saved to {self.calibrator.calibration_path})")
                elif key == ord("r"):
                    self.calibrator.reset_calibration()
                    print("Calibration cleared.")
        finally:
            self.stop()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IqraLens live Mushaf finger tracker")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (0=built-in, 1=USB)")
    parser.add_argument("--reciter", type=int, default=7, help="Quran Foundation chapter reciter ID")
    parser.add_argument("--chapter", type=int, default=1, help="Chapter number (default: 1)")
    parser.add_argument("--page", type=int, default=1, help="Mushaf page number 1..604 (default: 1)")
    args = parser.parse_args()

    from audio_player import AudioPlayer
    from qf_client import download_chapter_audio, get_chapter_audio

    print(f"Loading chapter {args.chapter} audio for reciter {args.reciter}...")
    audio_data = get_chapter_audio(args.reciter, args.chapter)
    mp3_path = download_chapter_audio(
        reciter_id=args.reciter,
        chapter_number=args.chapter,
        audio_url=audio_data["audio_url"],
    )

    player = AudioPlayer()
    player.load_chapter(mp3_path, audio_data["timestamps"])

    def _on_ayah_trigger(verse_key: str, word_index: int | None = 1) -> None:
        if player.is_word_playing():
            return
        target_word = 1 if word_index is None else int(word_index)
        print(f"[AYAH FLOW] Start -> {verse_key} (word {target_word})")
        player.play_ayah_from_word(verse_key, target_word)

    def _on_ayah_pause() -> None:
        if player.pause_ayah():
            print("[AYAH FLOW] Paused (left page)")

    def _on_ayah_resume() -> None:
        if player.is_word_playing():
            return
        if player.resume_ayah():
            print("[AYAH FLOW] Resumed")

    def _on_word_trigger(verse_key: str, word_index: int) -> None:
        print(f"[WORD RESCUE] ({verse_key}, {word_index}) -> isolated wbw Sound")
        player.play_word(verse_key, word_index)

    tracker = VisionTracker(
        camera_index=args.camera,
        page_number=args.page,
        is_audio_playing=player.is_playing,
        is_ayah_paused=player.is_paused,
        is_word_playing=player.is_word_playing,
        on_ayah_trigger=_on_ayah_trigger,
        on_ayah_pause=_on_ayah_pause,
        on_ayah_resume=_on_ayah_resume,
        on_word_trigger=_on_word_trigger,
    )
    try:
        tracker.run_preview()
    finally:
        player.stop()