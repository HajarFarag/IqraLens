"""FastAPI companion backend for IqraLens with non-blocking vision & audio orchestration."""

from __future__ import annotations

import asyncio
import html
import json
import mimetypes
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import AliasChoices, BaseModel, Field

from audio_player import AudioPlayer
from qf_client import QuranFoundationClient, QuranFoundationError
from user_store import (
    DEFAULT_Y_OFFSET as USER_DEFAULT_Y_OFFSET,
    UserStore,
    UserStoreError,
    normalize_spread_mode,
    spread_mode_to_bool,
)
from vision_tracker import PageLayout, VisionTracker

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
CACHE_DIR = BASE_DIR / "cache"
PAGE_CACHE_DIR = CACHE_DIR / "pages"
LAYOUTS_DIR = BASE_DIR / "page_layouts"
CALIBRATION_PATH = BASE_DIR / "calibration.json"
MODEL_PATH = CACHE_DIR / "hand_landmarker.task"
DB_PATH = BASE_DIR / "iqralens.db"
SESSION_COOKIE_NAME = "iqralens_session"
SESSION_MAX_AGE_SECONDS = 30 * 24 * 60 * 60

DEFAULT_RECITER_ID = 7
DEFAULT_TRANSLATION_ID = 20
DEFAULT_PAGE_NUMBER = 1

RECITERS: list[dict[str, Any]] = [
    {"id": 7, "name": "Mishari Rashid al-`Afasy", "style": "Murattal"},
    {"id": 2, "name": "Abdul Basit Abdul Samad", "style": "Murattal"},
    {"id": 6, "name": "Mahmoud Khaleel Al-Husary", "style": "Murattal"},
    {"id": 9, "name": "Muhammad Siddiq al-Minshawi", "style": "Murattal"},
    {"id": 3, "name": "Abdur-Rahman as-Sudais", "style": "Murattal"},
]

TRANSLATIONS: list[dict[str, Any]] = [
    {"id": 20, "name": "Saheeh International"},
    {"id": 85, "name": "Abdel Haleem"},
]

SURAH_NAMES: tuple[str, ...] = (
    "",
    "Al-Fatihah",
    "Al-Baqarah",
    "Ali 'Imran",
    "An-Nisa",
    "Al-Ma'idah",
    "Al-An'am",
    "Al-A'raf",
    "Al-Anfal",
    "At-Tawbah",
    "Yunus",
    "Hud",
    "Yusuf",
    "Ar-Ra'd",
    "Ibrahim",
    "Al-Hijr",
    "An-Nahl",
    "Al-Isra",
    "Al-Kahf",
    "Maryam",
    "Taha",
    "Al-Anbya",
    "Al-Hajj",
    "Al-Mu'minun",
    "An-Nur",
    "Al-Furqan",
    "Ash-Shu'ara",
    "An-Naml",
    "Al-Qasas",
    "Al-'Ankabut",
    "Ar-Rum",
    "Luqman",
    "As-Sajdah",
    "Al-Ahzab",
    "Saba",
    "Fatir",
    "Ya-Sin",
    "As-Saffat",
    "Sad",
    "Az-Zumar",
    "Ghafir",
    "Fussilat",
    "Ash-Shuraa",
    "Az-Zukhruf",
    "Ad-Dukhan",
    "Al-Jathiyah",
    "Al-Ahqaf",
    "Muhammad",
    "Al-Fath",
    "Al-Hujurat",
    "Qaf",
    "Adh-Dhariyat",
    "At-Tur",
    "An-Najm",
    "Al-Qamar",
    "Ar-Rahman",
    "Al-Waqi'ah",
    "Al-Hadid",
    "Al-Mujadila",
    "Al-Hashr",
    "Al-Mumtahanah",
    "As-Saf",
    "Al-Jumu'ah",
    "Al-Munafiqun",
    "At-Taghabun",
    "At-Talaq",
    "At-Tahrim",
    "Al-Mulk",
    "Al-Qalam",
    "Al-Haqqah",
    "Al-Ma'arij",
    "Nuh",
    "Al-Jinn",
    "Al-Muzzammil",
    "Al-Muddaththir",
    "Al-Qiyamah",
    "Al-Insan",
    "Al-Mursalat",
    "An-Naba",
    "An-Nazi'at",
    "'Abasa",
    "At-Takwir",
    "Al-Infitar",
    "Al-Mutaffifin",
    "Al-Inshiqaq",
    "Al-Buruj",
    "At-Tariq",
    "Al-A'la",
    "Al-Ghashiyah",
    "Al-Fajr",
    "Al-Balad",
    "Ash-Shams",
    "Al-Layl",
    "Ad-Duhaa",
    "Ash-Sharh",
    "At-Tin",
    "Al-'Alaq",
    "Al-Qadr",
    "Al-Bayyinah",
    "Az-Zalzalah",
    "Al-'Adiyat",
    "Al-Qari'ah",
    "At-Takathur",
    "Al-'Asr",
    "Al-Humazah",
    "Al-Fil",
    "Quraysh",
    "Al-Ma'un",
    "Al-Kawthar",
    "Al-Kafirun",
    "An-Nasr",
    "Al-Masad",
    "Al-Ikhlas",
    "Al-Falaq",
    "An-Nas",
)

JUZ_START_PAGES: tuple[tuple[int, int], ...] = (
    (1, 1),
    (2, 22),
    (3, 42),
    (4, 62),
    (5, 82),
    (6, 102),
    (7, 121),
    (8, 142),
    (9, 162),
    (10, 182),
    (11, 201),
    (12, 222),
    (13, 242),
    (14, 262),
    (15, 282),
    (16, 302),
    (17, 322),
    (18, 342),
    (19, 362),
    (20, 382),
    (21, 402),
    (22, 422),
    (23, 442),
    (24, 462),
    (25, 482),
    (26, 502),
    (27, 522),
    (28, 542),
    (29, 562),
    (30, 582),
)


def _surah_name(chapter_number: int) -> str:
    if 1 <= chapter_number < len(SURAH_NAMES):
        return SURAH_NAMES[chapter_number]
    return f"Surah {chapter_number}"


def _juz_for_page(page_number: int) -> int:
    page_num = max(1, min(604, int(page_number)))
    current_juz = 1
    for juz_num, start_page in JUZ_START_PAGES:
        if page_num >= start_page:
            current_juz = juz_num
        else:
            break
    return current_juz

_SUP_RE = re.compile(r"<sup\b[^>]*>.*?</sup>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")


def _clean_translation_text(raw_text: str) -> str:
    """Strip Quran Foundation footnote markup and HTML tags from translation text."""
    without_sups = _SUP_RE.sub("", raw_text or "")
    without_tags = _TAG_RE.sub("", without_sups)
    return " ".join(html.unescape(without_tags).split())


def _make_placeholder_jpeg(message: str = "Initializing camera stream...") -> bytes:
    """Generate a high-contrast dark placeholder JPEG when the webcam frame is not ready."""
    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    canvas[:] = (22, 27, 34)
    cv2.putText(
        canvas,
        "IqraLens Vision Feed",
        (165, 215),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (94, 234, 212),
        2,
    )
    cv2.putText(
        canvas,
        message[:64],
        (95, 260),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (203, 213, 225),
        1,
    )
    ok, encoded = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return encoded.tobytes() if ok else b""


def normalize_spread_pages(page_number: int, spread_mode: bool) -> tuple[int, int | None]:
    """Normalize a requested page (1..604) to (right_page, left_page) for spread mode."""
    page_num = int(page_number)
    if not (1 <= page_num <= 604):
        raise ValueError(f"page_number must be between 1 and 604, got {page_num}.")
    if not spread_mode:
        return page_num, None
    if page_num == 1:
        return 1, 2
    right_page = page_num if page_num % 2 == 1 else page_num - 1
    left_page = min(604, right_page + 1)
    return right_page, left_page


class SharedDashboardState:
    """Thread-safe shared state protected by threading.Lock for video, vision, and audio."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.latest_jpeg: bytes = _make_placeholder_jpeg()
        self.frame_seq: int = 0

        self.page_number: int = DEFAULT_PAGE_NUMBER
        self.right_page: int = DEFAULT_PAGE_NUMBER
        self.left_page: int | None = 2
        self.spread_mode: bool = True
        self.page_version: int = 1
        self.page_name: str = "Al-Fatihah"
        self.page_verses: list[dict[str, Any]] = []
        self.right_verses: list[dict[str, Any]] = []
        self.left_verses: list[dict[str, Any]] = []

        self.reciter_id: int = DEFAULT_RECITER_ID
        self.translation_id: int = DEFAULT_TRANSLATION_ID
        self.loaded_chapter: int | None = None

        self.playback_state: str = "IDLE"
        self.active_side: str | None = None
        self.verse_key: str | None = None
        self.word_index: int | None = None
        self.hover_verse_key: str | None = None
        self.hover_word_index: int | None = None
        self.audio_verse_key: str | None = None
        self.audio_word_index: int | None = None
        self.last_verse_key: str | None = None

        self.y_offset: float = 0.06
        self.dwell_threshold: float = 0.5
        self.auto_page_detect: bool = True
        self.page_detect_state: str = "LOCKED"
        self.hand_detected: bool = False
        self.dwell_progress: float = 0.0
        self.latched_verse_key: str | None = None
        self.calibrated: bool = False
        self.calibrating: bool = False
        self.pending_corners: int = 0
        self.camera_error: str | None = None
        self.status_message: str = "Ready"


class IqraLensEngine:
    """Coordinates QuranFoundationClient, AudioPlayer, and VisionTracker off the event loop."""

    def __init__(
        self,
        camera_index: int = 0,
        page_number: int = DEFAULT_PAGE_NUMBER,
        reciter_id: int = DEFAULT_RECITER_ID,
        translation_id: int = DEFAULT_TRANSLATION_ID,
        user_store: UserStore | None = None,
    ) -> None:
        self.camera_index = int(camera_index)
        self.user_store = user_store
        self.active_user_id: str | None = None
        self._user_lock = threading.RLock()
        self.state = SharedDashboardState()
        self.state.page_number = int(page_number)
        self.state.reciter_id = int(reciter_id)
        self.state.translation_id = int(translation_id)

        self._qf_client: QuranFoundationClient | None = None
        self._qf_lock = threading.Lock()
        self._audio_cache: dict[tuple[int, int], tuple[Path, list[dict[str, Any]]]] = {}
        self._page_cache: dict[int, list[dict[str, Any]]] = {}
        self._chapter_load_lock = threading.Lock()
        self._page_detect_lock = threading.Lock()
        self._page_detect_switching = False
        self._started = False

        self.player = AudioPlayer(cache_dir=CACHE_DIR)
        self.tracker = VisionTracker(
            camera_index=self.camera_index,
            page_number=page_number,
            layouts_dir=LAYOUTS_DIR,
            calibration_path=CALIBRATION_PATH,
            model_path=MODEL_PATH,
            auto_white_balance=True,
            auto_page_detect=True,
            show_hud_footer=False,
            on_frame=self._on_tracker_frame,
            on_page_detected=self._on_page_detected,
            is_audio_playing=self.player.is_playing,
            is_ayah_paused=self.player.is_paused,
            is_word_playing=self.player.is_word_playing,
            on_ayah_trigger=self._on_ayah_trigger,
            on_ayah_pause=self._on_ayah_pause,
            on_ayah_resume=self._on_ayah_resume,
            on_word_trigger=self._on_word_trigger,
        )

        spread_enabled = bool(self.tracker.calibrator.spread_mode)
        right_page, left_page = normalize_spread_pages(page_number, spread_enabled)
        with self.state.lock:
            self.state.spread_mode = spread_enabled
            self.state.page_number = right_page
            self.state.right_page = right_page
            self.state.left_page = left_page
            self.state.y_offset = float(self.tracker.y_offset)
            self.state.dwell_threshold = float(self.tracker.gestures.dwell_seconds)
            self.state.auto_page_detect = bool(self.tracker.auto_page_detect)
            self.state.calibrated = bool(self.tracker.calibrator.is_calibrated)

    def _get_qf_client(self) -> QuranFoundationClient | None:
        with self._qf_lock:
            if self._qf_client is None:
                try:
                    self._qf_client = QuranFoundationClient(cache_dir=CACHE_DIR)
                except QuranFoundationError:
                    return None
            return self._qf_client

    def start(self) -> None:
        """Load initial page/audio data and start the background vision thread."""
        if self._started:
            return
        self._started = True

        with self.state.lock:
            initial_page = self.state.page_number
            initial_reciter = self.state.reciter_id

        self.load_page(initial_page, preload_audio=False)
        self.tracker.start()

        # Preload chapter audio in a daemon thread so HTTP startup stays instantaneous
        threading.Thread(
            target=self._safe_preload_page_audio,
            args=(initial_page, initial_reciter),
            daemon=True,
            name="iqralens-initial-audio-loader",
        ).start()

    def stop(self) -> None:
        """Stop background vision tracking and active audio playback."""
        self._started = False
        self.tracker.stop()
        self.player.stop()

    def _safe_preload_page_audio(self, page_number: int, reciter_id: int) -> None:
        del page_number
        with self.state.lock:
            verses = list(self.state.page_verses)
        try:
            self._preload_spread_chapters(reciter_id, verses, fallback_chapter=1)
        except Exception as exc:
            with self.state.lock:
                self.state.status_message = f"Audio offline or unavailable: {exc}"

    @staticmethod
    def _chapters_for_verses(
        verses: list[dict[str, Any]],
        fallback: int = 1,
    ) -> list[int]:
        chapters: list[int] = []
        seen: set[int] = set()
        for verse in verses:
            vk = str(verse.get("verse_key", ""))
            if ":" in vk:
                try:
                    ch = int(vk.split(":", 1)[0])
                    if ch not in seen:
                        seen.add(ch)
                        chapters.append(ch)
                except ValueError:
                    pass
        if not chapters:
            chapters.append(fallback)
        return chapters

    @staticmethod
    def _primary_chapter_for_verses(
        verses: list[dict[str, Any]],
        fallback: int = 1,
    ) -> int:
        if not verses:
            return fallback
        vk = str(verses[0].get("verse_key", ""))
        if ":" in vk:
            try:
                return int(vk.split(":", 1)[0])
            except ValueError:
                pass
        return fallback

    def _on_tracker_frame(self, frame: np.ndarray, tracker_state: dict[str, Any]) -> None:
        """Callback invoked on the VisionTracker daemon thread for each processed frame."""
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        jpeg_bytes = encoded.tobytes() if ok else None

        playback_state = self.player.get_playback_state()
        audio_vk, audio_wi = self.player.get_playback_word()

        hover_vk = tracker_state.get("verse_key")
        hover_wi = tracker_state.get("word_index")

        if playback_state in ("AYAH_FLOW", "WORD_RESCUE") and audio_vk is not None:
            active_vk = audio_vk
            if audio_wi is not None:
                active_wi = audio_wi
            elif hover_vk == audio_vk:
                active_wi = hover_wi
            else:
                active_wi = None
        else:
            active_vk = hover_vk or audio_vk
            active_wi = hover_wi if hover_vk is not None else audio_wi

        with self.state.lock:
            if jpeg_bytes is not None:
                self.state.latest_jpeg = jpeg_bytes
                self.state.frame_seq += 1

            self.state.playback_state = playback_state
            self.state.active_side = tracker_state.get("active_side")
            self.state.spread_mode = bool(tracker_state.get("spread_mode", self.state.spread_mode))
            self.state.hover_verse_key = hover_vk
            self.state.hover_word_index = hover_wi
            self.state.audio_verse_key = audio_vk
            self.state.audio_word_index = audio_wi
            self.state.verse_key = active_vk
            self.state.word_index = active_wi
            if active_vk is not None:
                self.state.last_verse_key = active_vk

            self.state.hand_detected = bool(tracker_state.get("hand_detected", False))
            self.state.dwell_progress = float(tracker_state.get("dwell_progress", 0.0))
            self.state.latched_verse_key = tracker_state.get("latched_verse_key")
            self.state.calibrated = bool(tracker_state.get("calibrated", False))
            self.state.calibrating = bool(tracker_state.get("calibrating", False))
            self.state.pending_corners = int(tracker_state.get("pending_corners", 0))
            self.state.auto_page_detect = bool(tracker_state.get("auto_page_detect", self.state.auto_page_detect))
            self.state.page_detect_state = str(tracker_state.get("page_detect_state", self.state.page_detect_state))
            self.state.camera_error = getattr(self.tracker, "_last_error", None)

    def _sync_audio_telemetry(self) -> None:
        """Refresh playback/active-word telemetry even when no camera frame arrived."""
        playback_state = self.player.get_playback_state()
        audio_vk, audio_wi = self.player.get_playback_word()
        tracker_state = self.tracker.get_state()
        hover_vk = tracker_state.get("verse_key")
        hover_wi = tracker_state.get("word_index")

        if playback_state in ("AYAH_FLOW", "WORD_RESCUE") and audio_vk is not None:
            active_vk = audio_vk
            active_wi = audio_wi if audio_wi is not None else (hover_wi if hover_vk == audio_vk else None)
        else:
            active_vk = hover_vk or audio_vk
            active_wi = hover_wi if hover_vk is not None else audio_wi

        with self.state.lock:
            self.state.playback_state = playback_state
            self.state.active_side = tracker_state.get("active_side")
            self.state.spread_mode = bool(tracker_state.get("spread_mode", self.state.spread_mode))
            self.state.hover_verse_key = hover_vk
            self.state.hover_word_index = hover_wi
            self.state.audio_verse_key = audio_vk
            self.state.audio_word_index = audio_wi
            self.state.verse_key = active_vk
            self.state.word_index = active_wi
            if active_vk is not None:
                self.state.last_verse_key = active_vk

            self.state.calibrated = bool(self.tracker.calibrator.is_calibrated)
            self.state.calibrating = bool(self.tracker.calibrator.calibrating)
            self.state.pending_corners = len(self.tracker.calibrator.pending_corners)
            self.state.auto_page_detect = bool(tracker_state.get("auto_page_detect", self.state.auto_page_detect))
            self.state.page_detect_state = str(tracker_state.get("page_detect_state", self.state.page_detect_state))
            self.state.camera_error = getattr(self.tracker, "_last_error", None)

    def _on_page_detected(self, right_page: int, left_page: int | None) -> None:
        """Handle page-turn increment off the vision thread."""
        with self.state.lock:
            cur_right = self.state.right_page
            cur_left = self.state.left_page

        if (right_page, left_page) == (cur_right, cur_left):
            return

        with self._page_detect_lock:
            if self._page_detect_switching:
                return
            self._page_detect_switching = True

        def _apply_detected_page() -> None:
            try:
                self.load_page(right_page, preload_audio=True)
            except Exception as exc:
                with self.state.lock:
                    self.state.status_message = f"Auto page switch failed: {exc}"
            finally:
                with self._page_detect_lock:
                    self._page_detect_switching = False

        threading.Thread(
            target=_apply_detected_page,
            daemon=True,
            name="iqralens-auto-page-switch",
        ).start()

    def _on_ayah_trigger(self, verse_key: str, word_index: int | None = 1) -> None:
        if self.player.is_word_playing():
            return
        chapter = int(verse_key.split(":", 1)[0])
        with self.state.lock:
            reciter_id = self.state.reciter_id
        self.ensure_chapter_loaded(reciter_id, chapter)
        target_word = 1 if word_index is None else int(word_index)
        self.player.play_ayah_from_word(verse_key, target_word)
        with self.state.lock:
            self.state.last_verse_key = verse_key

    def _on_ayah_pause(self) -> None:
        self.player.pause_ayah()

    def _on_ayah_resume(self) -> None:
        if not self.player.is_word_playing():
            self.player.resume_ayah()

    def _on_word_trigger(self, verse_key: str, word_index: int) -> None:
        self.player.play_word(verse_key, word_index)
        with self.state.lock:
            self.state.last_verse_key = verse_key

    def _get_or_download_chapter_audio_locked(
        self,
        reciter_id: int,
        chapter_number: int,
    ) -> tuple[Path, list[dict[str, Any]]]:
        """Return cached (mp3_path, timestamps) for (reciter_id, chapter_number), fetching if needed."""
        cached = self._audio_cache.get((reciter_id, chapter_number))
        if cached is None:
            client = self._get_qf_client()
            if client is None:
                raise QuranFoundationError("QF client credentials unavailable.")
            audio_data = client.get_chapter_audio(reciter_id, chapter_number)
            mp3_path = client.download_chapter_audio(
                reciter_id=reciter_id,
                chapter_number=chapter_number,
                audio_url=audio_data["audio_url"],
            )
            cached = (mp3_path, audio_data["timestamps"])
            self._audio_cache[(reciter_id, chapter_number)] = cached
        return cached

    def preload_chapter_audio(self, reciter_id: int, chapter_number: int) -> None:
        """Download and cache chapter MP3 + timestamps in memory without interrupting active playback."""
        reciter_id = int(reciter_id)
        chapter_number = int(chapter_number)
        with self._chapter_load_lock:
            self._get_or_download_chapter_audio_locked(reciter_id, chapter_number)

    def _preload_spread_chapters(
        self,
        reciter_id: int,
        verses: list[dict[str, Any]],
        fallback_chapter: int = 1,
    ) -> None:
        """Preload MP3s for every chapter appearing across the spread and load the primary chapter."""
        chapters = self._chapters_for_verses(verses, fallback=fallback_chapter)
        for ch in chapters:
            self.preload_chapter_audio(reciter_id, ch)
        if chapters:
            self.ensure_chapter_loaded(reciter_id, chapters[0])

    def ensure_chapter_loaded(self, reciter_id: int, chapter_number: int) -> None:
        """Download (if needed) and load chapter MP3 + timestamps into AudioPlayer."""
        reciter_id = int(reciter_id)
        chapter_number = int(chapter_number)
        with self._chapter_load_lock:
            with self.state.lock:
                already_loaded = (
                    self.state.loaded_chapter == chapter_number
                    and self.state.reciter_id == reciter_id
                    and self.player._mp3_path is not None
                )
            if already_loaded:
                return

            mp3_path, timestamps = self._get_or_download_chapter_audio_locked(
                reciter_id, chapter_number
            )
            self.player.load_chapter(mp3_path, timestamps)
            with self.state.lock:
                self.state.loaded_chapter = chapter_number
                self.state.reciter_id = reciter_id
                self.state.status_message = f"Loaded Surah {chapter_number} audio"

    def _normalize_api_verses(self, api_verses: list[dict[str, Any]]) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        for verse in api_verses:
            vk = str(verse.get("verse_key", ""))
            ch_num = int(vk.split(":")[0]) if ":" in vk else 1
            v_num = int(verse.get("verse_number") or (vk.split(":")[1] if ":" in vk else 1))

            words_out: list[dict[str, Any]] = []
            for word in verse.get("words", []):
                if word.get("char_type_name") != "word":
                    continue
                words_out.append(
                    {
                        "word_index": int(word["position"]),
                        "text_uthmani": word.get("text_uthmani") or word.get("text") or "",
                        "line_number": int(word.get("line_number") or 1),
                    }
                )

            trans_map: dict[str, str] = {}
            for t in verse.get("translations", []):
                res_id = str(t.get("resource_id", ""))
                if res_id:
                    trans_map[res_id] = _clean_translation_text(str(t.get("text", "")))

            text_uthmani = verse.get("text_uthmani") or " ".join(
                w["text_uthmani"] for w in words_out
            )
            normalized.append(
                {
                    "verse_key": vk,
                    "chapter_number": ch_num,
                    "verse_number": v_num,
                    "text_uthmani": text_uthmani,
                    "words": words_out,
                    "translations": trans_map,
                }
            )
        return normalized

    def _load_or_fetch_page_verses(self, page_number: int) -> list[dict[str, Any]]:
        if page_number in self._page_cache:
            return self._page_cache[page_number]

        disk_file = PAGE_CACHE_DIR / f"page_{page_number}.json"
        if disk_file.is_file():
            try:
                cached = json.loads(disk_file.read_text(encoding="utf-8"))
                if isinstance(cached, list) and cached:
                    self._page_cache[page_number] = cached
                    return cached
            except (OSError, ValueError):
                pass

        client = self._get_qf_client()
        if client is not None:
            try:
                api_verses = client.get_page_verses(page_number, translations="20,85", words=True)
                verses = self._normalize_api_verses(api_verses)
                if verses:
                    PAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    disk_file.write_text(
                        json.dumps(verses, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    self._page_cache[page_number] = verses
                    return verses
            except Exception:
                pass

        # Offline fallback from PageLayout JSON
        layout = PageLayout.for_page(page_number, layouts_dir=LAYOUTS_DIR)
        fallback_verses: list[dict[str, Any]] = []
        for verse in layout.verses:
            vk = str(verse["verse_key"])
            ch_num = int(vk.split(":")[0]) if ":" in vk else layout.surah
            v_num = int(vk.split(":")[1]) if ":" in vk else 1
            words_out = [
                {
                    "word_index": int(w["word_index"]),
                    "text_uthmani": str(w.get("text", "")),
                    "line_number": int(w.get("line_number", 1)),
                }
                for w in verse.get("words", [])
            ]
            fallback_verses.append(
                {
                    "verse_key": vk,
                    "chapter_number": ch_num,
                    "verse_number": v_num,
                    "text_uthmani": " ".join(w["text_uthmani"] for w in words_out),
                    "words": words_out,
                    "translations": {},
                }
            )
        return fallback_verses

    def load_page(self, page_number: int, preload_audio: bool = True) -> dict[str, Any]:
        """Switch active Mushaf page/spread (1..604), load layouts & verses, and preload chapter audio."""
        spread_mode = bool(self.tracker.calibrator.spread_mode)
        right_page, left_page = normalize_spread_pages(page_number, spread_mode)

        self.player.stop()
        right_layout, _left_layout = self.tracker.load_spread(
            right_page=right_page,
            left_page=left_page,
            layouts_dir=LAYOUTS_DIR,
        )
        right_verses = [
            {**v, "page_number": right_page}
            for v in self._load_or_fetch_page_verses(right_page)
        ]
        left_verses = (
            [
                {**v, "page_number": left_page}
                for v in self._load_or_fetch_page_verses(left_page)
            ]
            if left_page is not None
            else []
        )
        combined_verses = right_verses + left_verses
        first_vk = combined_verses[0]["verse_key"] if combined_verses else None

        if left_page is not None:
            page_name = f"Pages {right_page} – {left_page}"
            status_msg = f"Switched to Spread: Pages {right_page} – {left_page}"
        else:
            page_name = right_layout.name or f"Page {right_page}"
            status_msg = f"Switched to Page {right_page}"

        with self.state.lock:
            self.state.spread_mode = spread_mode
            self.state.page_number = right_page
            self.state.right_page = right_page
            self.state.left_page = left_page
            self.state.page_version += 1
            self.state.page_name = page_name
            self.state.right_verses = right_verses
            self.state.left_verses = left_verses
            self.state.page_verses = combined_verses
            self.state.active_side = None
            self.state.verse_key = None
            self.state.word_index = None
            self.state.hover_verse_key = None
            self.state.hover_word_index = None
            self.state.audio_verse_key = None
            self.state.audio_word_index = None
            self.state.last_verse_key = first_vk
            self.state.status_message = status_msg
            reciter_id = self.state.reciter_id

        if preload_audio and combined_verses:
            try:
                self._preload_spread_chapters(
                    reciter_id, combined_verses, fallback_chapter=right_layout.surah
                )
            except Exception as exc:
                with self.state.lock:
                    self.state.status_message = f"{page_name} loaded (audio unavailable: {exc})"

        return self.get_state_snapshot(include_verses=True)

    def set_reciter(self, reciter_id: int) -> dict[str, Any]:
        """Switch active chapter reciter and reload current chapter audio/segments."""
        reciter_id = int(reciter_id)
        self.player.stop()
        with self.state.lock:
            self.state.reciter_id = reciter_id
            self.state.loaded_chapter = None
            verses = list(self.state.page_verses)
            active_vk = self.state.last_verse_key or (verses[0]["verse_key"] if verses else "1:1")

        chapter = int(active_vk.split(":", 1)[0]) if ":" in str(active_vk) else 1
        self.ensure_chapter_loaded(reciter_id, chapter)
        other_chapters = [ch for ch in self._chapters_for_verses(verses, fallback=chapter) if ch != chapter]
        if other_chapters:
            def _preload_rest() -> None:
                for ch in other_chapters:
                    try:
                        self.preload_chapter_audio(reciter_id, ch)
                    except Exception:
                        pass

            threading.Thread(
                target=_preload_rest,
                daemon=True,
                name="iqralens-reciter-spread-preload",
            ).start()

        with self.state.lock:
            self.state.status_message = f"Reciter switched to ID {reciter_id}"
        self._sync_active_user(settings={"reciter_id": reciter_id})
        return self.get_state_snapshot(include_verses=False)

    def _sync_active_user(
        self,
        progress: dict[str, Any] | None = None,
        calibration: dict[str, Any] | None = None,
        settings: dict[str, Any] | None = None,
    ) -> None:
        """Persist engine-driven updates to the active signed-in user without touching calibration.json."""
        with self._user_lock:
            uid = self.active_user_id
        if not uid or self.user_store is None:
            return
        try:
            self.user_store.update_user_state(
                uid,
                progress=progress,
                calibration=calibration,
                settings=settings,
            )
        except Exception:
            pass

    def apply_user_profile(
        self,
        profile: dict[str, Any],
        load_saved_page: bool = True,
    ) -> dict[str, Any]:
        """Load a signed-in user's saved calibration, settings, and progress into the engine."""
        with self._user_lock:
            self.active_user_id = str(profile["user_id"])

        cal = profile.get("calibration") or {}
        corners = cal.get("corners") or []
        y_offset = float(cal.get("y_offset", USER_DEFAULT_Y_OFFSET))
        spread_bool = spread_mode_to_bool(cal.get("spread_mode", "two_page_spread"))

        if isinstance(corners, list) and len(corners) == 4:
            self.tracker.calibrator.set_corners(corners, persist=False)
        else:
            # Fall back to root calibration.json without modifying it
            self.tracker.calibrator.reset_calibration(persist=False)
            self.tracker.calibrator.load()

        updated_y = self.tracker.set_y_offset(y_offset, persist=False)
        prev_spread = bool(self.tracker.calibrator.spread_mode)
        updated_spread = self.tracker.set_spread_mode(spread_bool, persist=False)

        settings = profile.get("settings") or {}
        supported_tids = {t["id"] for t in TRANSLATIONS}
        raw_tid = int(settings.get("translation_id", DEFAULT_TRANSLATION_ID))
        tid = raw_tid if raw_tid in supported_tids else DEFAULT_TRANSLATION_ID
        reciter_id = max(1, int(settings.get("reciter_id", DEFAULT_RECITER_ID)))

        with self.state.lock:
            self.state.y_offset = float(updated_y)
            self.state.spread_mode = bool(updated_spread)
            self.state.calibrated = bool(self.tracker.calibrator.is_calibrated)
            self.state.calibrating = False
            self.state.pending_corners = 0
            self.state.translation_id = tid
            if self.state.reciter_id != reciter_id:
                self.state.loaded_chapter = None
            self.state.reciter_id = reciter_id
            current_page = self.state.page_number

        progress = profile.get("progress") or {}
        target_page = max(1, min(604, int(progress.get("last_page") or 1)))
        need_page_load = (load_saved_page and target_page != current_page) or (
            updated_spread != prev_spread
        )
        page_to_load = target_page if load_saved_page else current_page

        if need_page_load:
            self.load_page(page_to_load, preload_audio=False)
            threading.Thread(
                target=self._safe_preload_page_audio,
                args=(page_to_load, reciter_id),
                daemon=True,
                name="iqralens-user-audio-loader",
            ).start()

        last_surah = progress.get("last_surah")
        last_ayah = progress.get("last_ayah")
        if load_saved_page and last_surah and last_ayah:
            candidate_vk = f"{int(last_surah)}:{int(last_ayah)}"
            with self.state.lock:
                if any(v.get("verse_key") == candidate_vk for v in self.state.page_verses):
                    self.state.last_verse_key = candidate_vk

        with self.state.lock:
            self.state.status_message = f"Welcome back, {profile.get('first_name', 'Reader')}"
        return self.get_state_snapshot(include_verses=True)

    def clear_user_session(self) -> dict[str, Any]:
        """Detach active user and restore default calibration.json fallback for guest mode."""
        with self._user_lock:
            self.active_user_id = None

        self.tracker.calibrator.reset_calibration(persist=False)
        loaded = self.tracker.calibrator.load()
        if not loaded:
            self.tracker.set_y_offset(0.06, persist=False)
            self.tracker.set_spread_mode(True, persist=False)
        else:
            self.tracker.set_y_offset(self.tracker.calibrator.y_offset, persist=False)
            self.tracker.set_spread_mode(self.tracker.calibrator.spread_mode, persist=False)

        with self.state.lock:
            prev_spread = self.state.spread_mode
            self.state.y_offset = float(self.tracker.y_offset)
            self.state.spread_mode = bool(self.tracker.calibrator.spread_mode)
            self.state.calibrated = bool(self.tracker.calibrator.is_calibrated)
            self.state.calibrating = False
            self.state.pending_corners = 0
            current_page = self.state.page_number
            self.state.status_message = "Signed out — Guest mode active"

        if self.state.spread_mode != prev_spread:
            return self.load_page(current_page, preload_audio=False)
        return self.get_state_snapshot(include_verses=True)

    def update_settings(
        self,
        dwell_threshold: float | None = None,
        y_offset: float | None = None,
        translation_id: int | None = None,
        spread_mode: bool | None = None,
        auto_page_detect: bool | None = None,
    ) -> dict[str, Any]:
        """Apply tracker and display settings in real time."""
        with self._user_lock:
            persist_disk = self.active_user_id is None
        user_cal_patch: dict[str, Any] = {}
        user_settings_patch: dict[str, Any] = {}

        spread_changed = False
        if dwell_threshold is not None:
            clamped_dwell = round(max(0.05, min(3.0, float(dwell_threshold))), 2)
            self.tracker.set_dwell_seconds(clamped_dwell)
            with self.state.lock:
                self.state.dwell_threshold = clamped_dwell

        if y_offset is not None:
            updated_y = self.tracker.set_y_offset(float(y_offset), persist=persist_disk)
            with self.state.lock:
                self.state.y_offset = float(updated_y)
            user_cal_patch["y_offset"] = float(updated_y)

        if auto_page_detect is not None:
            updated_apd = self.tracker.set_auto_page_detect(bool(auto_page_detect))
            with self.state.lock:
                self.state.auto_page_detect = bool(updated_apd)
                self.state.status_message = (
                    "Auto page detection enabled"
                    if updated_apd
                    else "Auto page detection paused"
                )

        if translation_id is not None:
            tid = int(translation_id)
            if tid not in {t["id"] for t in TRANSLATIONS}:
                raise ValueError(f"Unsupported translation_id '{tid}'.")
            with self.state.lock:
                self.state.translation_id = tid
            user_settings_patch["translation_id"] = tid

        if spread_mode is not None:
            desired = bool(spread_mode)
            prev = bool(self.tracker.calibrator.spread_mode)
            updated_spread = self.tracker.set_spread_mode(desired, persist=persist_disk)
            with self.state.lock:
                self.state.spread_mode = updated_spread
                current_page = self.state.right_page or self.state.page_number
            user_cal_patch["spread_mode"] = normalize_spread_mode(updated_spread)
            if desired != prev:
                spread_changed = True
                self._sync_active_user(
                    calibration=user_cal_patch or None,
                    settings=user_settings_patch or None,
                )
                return self.load_page(current_page, preload_audio=True)

        if user_cal_patch or user_settings_patch:
            self._sync_active_user(
                calibration=user_cal_patch or None,
                settings=user_settings_patch or None,
            )

        return self.get_state_snapshot(include_verses=spread_changed)

    def perform_action(
        self,
        action: str,
        verse_key: str | None = None,
        word_index: int | None = None,
    ) -> dict[str, Any]:
        """Execute quick dashboard action: replay, stop, recalibrate, play_from_word, or play_word."""
        act = action.strip().lower()
        if act == "replay":
            with self.state.lock:
                verses = list(self.state.page_verses)
                target_vk = (
                    self.state.audio_verse_key
                    or self.state.hover_verse_key
                    or self.state.last_verse_key
                    or (verses[0]["verse_key"] if verses else None)
                )
                reciter_id = self.state.reciter_id
            if not target_vk:
                raise ValueError("No verse available to replay on the current page.")
            chapter = int(str(target_vk).split(":", 1)[0])
            self.ensure_chapter_loaded(reciter_id, chapter)
            self.player.play_ayah(str(target_vk))
            with self.state.lock:
                self.state.last_verse_key = str(target_vk)
                self.state.status_message = f"Replaying {target_vk}"

        elif act in ("play_from_word", "play_word"):
            if not verse_key or ":" not in str(verse_key):
                raise ValueError("verse_key (e.g. '1:1') is required for word playback.")
            vk_str = str(verse_key).strip()
            try:
                chapter_str, _ayah_str = vk_str.split(":", 1)
                chapter = int(chapter_str)
            except ValueError as exc:
                raise ValueError(f"Invalid verse_key '{vk_str}'.") from exc

            target_word = 1 if word_index is None else max(1, int(word_index))
            with self.state.lock:
                reciter_id = self.state.reciter_id

            if act == "play_word":
                self.player.play_word(vk_str, target_word)
                msg = f"Word rescue {vk_str} #{target_word}"
            else:
                self.ensure_chapter_loaded(reciter_id, chapter)
                self.player.play_ayah_from_word(vk_str, target_word)
                msg = f"Playing {vk_str} from word #{target_word}"

            with self.state.lock:
                self.state.last_verse_key = vk_str
                self.state.status_message = msg

        elif act == "stop":
            self.player.stop()
            self.tracker.gestures.reset()
            with self.state.lock:
                self.state.status_message = "Playback stopped"

        elif act == "recalibrate":
            with self._user_lock:
                persist_disk = self.active_user_id is None
            if self.tracker.calibrator.calibrating:
                self.tracker.calibrator.reset_calibration(persist=persist_disk)
                msg = "Calibration reset"
                if not persist_disk:
                    self._sync_active_user(calibration={"corners": []})
            else:
                self.tracker.mapper.cancel()
                self.tracker.calibrator.start_calibration()
                if self.tracker.calibrator.spread_mode:
                    msg = (
                        "Click 4 Open Book corners on the video feed "
                        "(Top-Left, Top-Right, Bottom-Right, Bottom-Left)"
                    )
                else:
                    msg = (
                        "Click 4 corners on the video feed "
                        "(Top-Left, Top-Right, Bottom-Right, Bottom-Left)"
                    )
            with self.state.lock:
                self.state.calibrated = self.tracker.calibrator.is_calibrated
                self.state.calibrating = self.tracker.calibrator.calibrating
                self.state.pending_corners = len(self.tracker.calibrator.pending_corners)
                self.state.status_message = msg

        elif act in ("next_page", "prev_page"):
            with self.state.lock:
                spread_mode = bool(self.state.spread_mode)
                base_page = self.state.right_page if spread_mode else self.state.page_number
            step = 2 if spread_mode else 1
            target_page = (
                min(604, base_page + step)
                if act == "next_page"
                else max(1, base_page - step)
            )
            return self.load_page(target_page, preload_audio=True)

        elif act == "reset_calibration":
            with self._user_lock:
                persist_disk = self.active_user_id is None
            self.tracker.calibrator.reset_calibration(persist=persist_disk)
            if not persist_disk:
                self._sync_active_user(calibration={"corners": []})
            with self.state.lock:
                self.state.calibrated = False
                self.state.calibrating = False
                self.state.pending_corners = 0
                self.state.status_message = "Calibration cleared"

        else:
            raise ValueError(f"Unknown action '{action}'.")

        return self.get_state_snapshot(include_verses=False)

    def add_calibration_corner(self, x_norm: float, y_norm: float) -> dict[str, Any]:
        """Record a normalized (0..1) corner click from the web video feed."""
        if not self.tracker.calibrator.calibrating:
            self.tracker.calibrator.start_calibration()
        x_clamped = max(0.0, min(1.0, float(x_norm)))
        y_clamped = max(0.0, min(1.0, float(y_norm)))
        with self._user_lock:
            persist_disk = self.active_user_id is None
        completed = self.tracker.calibrator.add_corner(
            x_clamped, y_clamped, persist=persist_disk
        )
        if completed and not persist_disk:
            self._sync_active_user(
                calibration={
                    "corners": list(self.tracker.calibrator.src_corners_norm),
                    "y_offset": float(self.tracker.calibrator.y_offset),
                    "spread_mode": normalize_spread_mode(self.tracker.calibrator.spread_mode),
                }
            )
        with self.state.lock:
            self.state.calibrated = self.tracker.calibrator.is_calibrated
            self.state.calibrating = self.tracker.calibrator.calibrating
            self.state.pending_corners = len(self.tracker.calibrator.pending_corners)
            self.state.status_message = (
                "4-corner calibration saved"
                if completed
                else f"Corner {self.state.pending_corners}/4 recorded"
            )
        return self.get_state_snapshot(include_verses=False)

    def get_latest_jpeg(self) -> tuple[int, bytes]:
        """Return (frame_seq, jpeg_bytes) safely."""
        with self.state.lock:
            if self.state.camera_error and self.state.frame_seq == 0:
                return 0, _make_placeholder_jpeg(self.state.camera_error)
            return self.state.frame_seq, self.state.latest_jpeg

    def get_state_snapshot(self, include_verses: bool = True) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of shared dashboard state."""
        self._sync_audio_telemetry()
        with self.state.lock:
            tid_key = str(self.state.translation_id)
            display_vk = (
                self.state.verse_key
                or self.state.last_verse_key
                or (self.state.page_verses[0]["verse_key"] if self.state.page_verses else None)
            )
            active_translation = ""
            active_verse_text = ""
            for v in self.state.page_verses:
                if v["verse_key"] == display_vk:
                    active_verse_text = v.get("text_uthmani", "")
                    active_translation = v.get("translations", {}).get(tid_key, "")
                    break

            surah_numbers = self._chapters_for_verses(
                self.state.page_verses, fallback=1
            )
            surah_names = [_surah_name(ch) for ch in surah_numbers]
            juz_pages = [self.state.right_page]
            if self.state.spread_mode and self.state.left_page is not None:
                juz_pages.append(self.state.left_page)
            juz_numbers: list[int] = []
            for p_num in juz_pages:
                juz_val = _juz_for_page(p_num)
                if juz_val not in juz_numbers:
                    juz_numbers.append(juz_val)

            payload: dict[str, Any] = {
                "page_number": self.state.page_number,
                "right_page": self.state.right_page,
                "left_page": self.state.left_page,
                "spread_mode": self.state.spread_mode,
                "active_side": self.state.active_side,
                "page_version": self.state.page_version,
                "page_name": self.state.page_name,
                "surah_numbers": surah_numbers,
                "surah_names": surah_names,
                "juz_numbers": juz_numbers,
                "juz_number": juz_numbers[0] if juz_numbers else 1,
                "verse_key": self.state.verse_key,
                "word_index": self.state.word_index,
                "display_verse_key": display_vk,
                "active_verse_text": active_verse_text,
                "active_translation": active_translation,
                "hover_verse_key": self.state.hover_verse_key,
                "hover_word_index": self.state.hover_word_index,
                "audio_verse_key": self.state.audio_verse_key,
                "audio_word_index": self.state.audio_word_index,
                "last_verse_key": self.state.last_verse_key,
                "playback_state": self.state.playback_state,
                "reciter_id": self.state.reciter_id,
                "translation_id": self.state.translation_id,
                "y_offset": self.state.y_offset,
                "dwell_threshold": self.state.dwell_threshold,
                "auto_page_detect": self.state.auto_page_detect,
                "page_detect_state": self.state.page_detect_state,
                "hand_detected": self.state.hand_detected,
                "dwell_progress": round(self.state.dwell_progress, 3),
                "latched_verse_key": self.state.latched_verse_key,
                "calibrated": self.state.calibrated,
                "calibrating": self.state.calibrating,
                "pending_corners": self.state.pending_corners,
                "camera_error": self.state.camera_error,
                "status_message": self.state.status_message,
                "reciters": RECITERS,
                "translations": TRANSLATIONS,
            }
            if include_verses:
                payload["verses"] = [
                    {
                        "verse_key": v["verse_key"],
                        "chapter_number": v["chapter_number"],
                        "verse_number": v["verse_number"],
                        "page_number": v.get("page_number", self.state.page_number),
                        "text_uthmani": v["text_uthmani"],
                        "words": v["words"],
                        "translation_text": v.get("translations", {}).get(tid_key, ""),
                        "translations": v.get("translations", {}),
                    }
                    for v in self.state.page_verses
                ]
            return payload


class PageRequest(BaseModel):
    page: int = Field(..., ge=1, le=604, validation_alias=AliasChoices("page", "page_number"))


class ReciterRequest(BaseModel):
    reciter_id: int = Field(..., ge=1)


class SettingsRequest(BaseModel):
    dwell_threshold: float | None = Field(
        default=None,
        ge=0.05,
        le=3.0,
        validation_alias=AliasChoices("dwell_threshold", "dwell_seconds"),
    )
    y_offset: float | None = Field(default=None, ge=0.0, le=0.25)
    translation_id: int | None = None
    spread_mode: bool | None = None
    auto_page_detect: bool | None = None


class ActionRequest(BaseModel):
    action: str
    verse_key: str | None = None
    word_index: int | None = None


class CornerRequest(BaseModel):
    x: float = Field(..., ge=0.0, le=1.0)
    y: float = Field(..., ge=0.0, le=1.0)


class SignupRequest(BaseModel):
    first_name: str
    last_name: str
    email: str
    password: str
    accept_terms: bool = False
    theme: str | None = None


class SigninRequest(BaseModel):
    email: str
    password: str


class UserStatePatchRequest(BaseModel):
    progress: dict[str, Any] | None = None
    calibration: dict[str, Any] | None = None
    settings: dict[str, Any] | None = None


user_store = UserStore(db_path=DB_PATH)
engine = IqraLensEngine(user_store=user_store)


def _extract_session_token(request: Request) -> str | None:
    cookie_token = request.cookies.get(SESSION_COOKIE_NAME)
    if cookie_token:
        return cookie_token
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    header_token = request.headers.get("X-Session-Token")
    return header_token.strip() if header_token else None


def _require_authenticated_user(request: Request) -> dict[str, Any]:
    token = _extract_session_token(request)
    profile = user_store.get_user_by_session(token)
    if profile is None:
        raise HTTPException(status_code=401, detail="Authentication required.")
    return profile


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_MAX_AGE_SECONDS,
        httponly=True,
        samesite="lax",
        path="/",
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.start()
    try:
        yield
    finally:
        engine.stop()


app = FastAPI(title="IqraLens Companion Dashboard", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

mimetypes.add_type("font/woff2", ".woff2")
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index() -> FileResponse:
    """Serve the IqraLens companion web dashboard."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="static/index.html not found")
    return FileResponse(index_path)


@app.get("/login")
async def login_page() -> FileResponse:
    """Serve the IqraLens first-time landing and auth gate."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="static/index.html not found")
    return FileResponse(index_path)


@app.post("/api/auth/signup")
async def auth_signup(req: SignupRequest, response: Response) -> dict[str, Any]:
    """Create a new user account, start a session, and initialize per-user state."""
    try:
        profile = await asyncio.to_thread(
            user_store.create_user,
            first_name=req.first_name,
            last_name=req.last_name,
            email=req.email,
            password=req.password,
            accept_terms=req.accept_terms,
            initial_theme=req.theme or "light",
        )
    except UserStoreError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    token = await asyncio.to_thread(user_store.create_session, profile["user_id"])
    _set_session_cookie(response, token)
    snapshot = await asyncio.to_thread(engine.apply_user_profile, profile, False)
    return {
        "authenticated": True,
        "token": token,
        "user": profile,
        "state": snapshot,
    }


@app.post("/api/auth/signin")
async def auth_signin(req: SigninRequest, response: Response) -> dict[str, Any]:
    """Sign in an existing user, restore their calibration & settings, and return progress."""
    profile = await asyncio.to_thread(
        user_store.authenticate_user,
        req.email,
        req.password,
    )
    if profile is None:
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    token = await asyncio.to_thread(user_store.create_session, profile["user_id"])
    _set_session_cookie(response, token)
    snapshot = await asyncio.to_thread(engine.apply_user_profile, profile, True)
    return {
        "authenticated": True,
        "token": token,
        "user": profile,
        "state": snapshot,
    }


@app.post("/api/auth/logout")
async def auth_logout(request: Request, response: Response) -> dict[str, Any]:
    """Invalidate the current session and restore the calibration.json guest fallback."""
    token = _extract_session_token(request)
    await asyncio.to_thread(user_store.delete_session, token)
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    snapshot = await asyncio.to_thread(engine.clear_user_session)
    return {"authenticated": False, "ok": True, "state": snapshot}


@app.get("/api/auth/me")
async def auth_me(request: Request) -> dict[str, Any]:
    """Return the active signed-in user profile, or {authenticated: false} for guests."""
    token = _extract_session_token(request)
    profile = await asyncio.to_thread(user_store.get_user_by_session, token)
    if profile is None:
        return {"authenticated": False, "user": None}

    with engine._user_lock:
        needs_apply = engine.active_user_id != profile["user_id"]
    if needs_apply:
        await asyncio.to_thread(engine.apply_user_profile, profile, True)

    return {"authenticated": True, "user": profile}


async def _apply_user_state_patch(
    profile: dict[str, Any],
    progress: dict[str, Any] | None = None,
    calibration: dict[str, Any] | None = None,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    try:
        updated = await asyncio.to_thread(
            user_store.update_user_state,
            profile["user_id"],
            progress=progress,
            calibration=calibration,
            settings=settings,
        )
    except UserStoreError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if calibration or settings:
        with engine._user_lock:
            is_active = engine.active_user_id == updated["user_id"]
        if is_active:
            if calibration:
                if "corners" in calibration or "src_points" in calibration or "src_corners_norm" in calibration:
                    corners = updated["calibration"].get("corners") or []
                    if len(corners) == 4:
                        await asyncio.to_thread(
                            engine.tracker.calibrator.set_corners, corners, False
                        )
                if "y_offset" in calibration and calibration["y_offset"] is not None:
                    val = await asyncio.to_thread(
                        engine.tracker.set_y_offset,
                        float(updated["calibration"]["y_offset"]),
                        False,
                    )
                    with engine.state.lock:
                        engine.state.y_offset = float(val)
                if "spread_mode" in calibration and calibration["spread_mode"] is not None:
                    desired_spread = spread_mode_to_bool(updated["calibration"]["spread_mode"])
                    val_s = await asyncio.to_thread(
                        engine.tracker.set_spread_mode,
                        desired_spread,
                        False,
                    )
                    with engine.state.lock:
                        engine.state.spread_mode = bool(val_s)
            if settings:
                if "translation_id" in settings and settings["translation_id"] is not None:
                    tid = int(updated["settings"]["translation_id"])
                    if tid in {t["id"] for t in TRANSLATIONS}:
                        with engine.state.lock:
                            engine.state.translation_id = tid
                if "reciter_id" in settings and settings["reciter_id"] is not None:
                    rid = int(updated["settings"]["reciter_id"])
                    with engine.state.lock:
                        if engine.state.reciter_id != rid:
                            engine.state.reciter_id = rid
                            engine.state.loaded_chapter = None

    return {"ok": True, "user": updated}


@app.patch("/api/user/state")
async def patch_user_state(req: UserStatePatchRequest, request: Request) -> dict[str, Any]:
    """Auto-sync user reading progress, calibration coordinates, and settings."""
    profile = await asyncio.to_thread(_require_authenticated_user, request)
    return await _apply_user_state_patch(
        profile,
        progress=req.progress,
        calibration=req.calibration,
        settings=req.settings,
    )


@app.patch("/api/user/progress")
async def patch_user_progress(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    profile = await asyncio.to_thread(_require_authenticated_user, request)
    return await _apply_user_state_patch(profile, progress=payload)


@app.patch("/api/user/calibration")
async def patch_user_calibration(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    profile = await asyncio.to_thread(_require_authenticated_user, request)
    return await _apply_user_state_patch(profile, calibration=payload)


@app.patch("/api/user/settings")
async def patch_user_settings(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    profile = await asyncio.to_thread(_require_authenticated_user, request)
    return await _apply_user_state_patch(profile, settings=payload)


@app.get("/video_feed")
async def video_feed() -> StreamingResponse:
    """Stream the live annotated OpenCV feed as MJPEG without blocking Uvicorn."""

    async def frame_generator():
        last_seq = -1
        last_sent_at = 0.0
        while True:
            seq, jpeg_bytes = engine.get_latest_jpeg()
            now = time.monotonic()
            if jpeg_bytes and (seq != last_seq or (now - last_sent_at) >= 1.0):
                last_seq = seq
                last_sent_at = now
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpeg_bytes)).encode("ascii") + b"\r\n\r\n"
                    + jpeg_bytes
                    + b"\r\n"
                )
            await asyncio.sleep(0.03)

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/state")
async def get_state() -> dict[str, Any]:
    """Return full current dashboard state, page verses, words, and translations."""
    return engine.get_state_snapshot(include_verses=True)


@app.get("/events")
async def events_stream() -> StreamingResponse:
    """Push real-time state updates via Server-Sent Events at ~12.5 Hz."""

    async def event_generator():
        sent_page_version = -1
        while True:
            with engine.state.lock:
                cur_page_version = engine.state.page_version
            need_verses = cur_page_version != sent_page_version
            snapshot = engine.get_state_snapshot(include_verses=need_verses)
            if need_verses:
                sent_page_version = snapshot["page_version"]
            yield f"data: {json.dumps(snapshot, ensure_ascii=False)}\n\n"
            await asyncio.sleep(0.08)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/page")
async def set_page(req: PageRequest) -> dict[str, Any]:
    """Switch active Mushaf page (1..604) and load layout/verses/audio."""
    try:
        return await asyncio.to_thread(engine.load_page, req.page, True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/reciter")
async def set_reciter(req: ReciterRequest) -> dict[str, Any]:
    """Switch active chapter reciter and reload chapter audio/segments."""
    try:
        return await asyncio.to_thread(engine.set_reciter, req.reciter_id)
    except QuranFoundationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/settings")
async def update_settings(req: SettingsRequest) -> dict[str, Any]:
    """Update dwell_threshold, y_offset, translation_id, spread_mode, or auto_page_detect in real time."""
    try:
        return await asyncio.to_thread(
            engine.update_settings,
            dwell_threshold=req.dwell_threshold,
            y_offset=req.y_offset,
            translation_id=req.translation_id,
            spread_mode=req.spread_mode,
            auto_page_detect=req.auto_page_detect,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/action")
async def trigger_action(req: ActionRequest) -> dict[str, Any]:
    """Trigger replay, stop, recalibrate, or play_from_word actions."""
    try:
        return await asyncio.to_thread(
            engine.perform_action,
            req.action,
            req.verse_key,
            req.word_index,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except QuranFoundationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/calibrate_corner")
async def calibrate_corner(req: CornerRequest) -> dict[str, Any]:
    """Record a 4-corner calibration click normalized to (0..1, 0..1)."""
    try:
        return await asyncio.to_thread(engine.add_calibration_corner, req.x, req.y)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
