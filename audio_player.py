"""Non-blocking chapter MP3 audio player with ayah pause/resume and isolated wbw word rescue."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pygame
import requests

WBW_AUDIO_BASES = (
    "https://audio.qurancdn.com",
    "https://verses.quran.com",
)


class AudioPlayerError(RuntimeError):
    """Raised when audio initialization, chapter loading, or timestamp lookup fails."""


class AudioPlayer:
    """Manages Ayah-Flow playback (pause/resume) and isolated wbw word Sound rescue."""

    def __init__(
        self,
        frequency: int = 44100,
        cache_dir: str | Path = "./cache",
        timeout: float = 15.0,
    ) -> None:
        self._frequency = frequency
        self._cache_dir = Path(cache_dir)
        self._timeout = timeout
        self._lock = threading.RLock()
        self._mp3_path: Path | None = None
        self._timestamps: dict[str, dict[str, Any]] = {}

        # Active ayah playback session state
        self._session_id: int = 0
        self._active_verse_key: str | None = None
        self._play_start_ms: float = 0.0
        self._play_end_ms: float = 0.0
        self._deadline: float = 0.0
        self._paused: bool = False
        self._pause_started_at: float | None = None
        self._cancel_event: threading.Event | None = None
        self._done_event: threading.Event = threading.Event()
        self._done_event.set()
        self._monitor_thread: threading.Thread | None = None

        # Isolated word-by-word Sound cache and active Sound tracking
        self._word_sounds: dict[tuple[str, int], pygame.mixer.Sound] = {}
        self.current_word_sound: pygame.mixer.Sound | None = None
        self.word_playing_until: float = 0.0
        self._active_word_rescue: tuple[str, int] | None = None
        self._word_channel: pygame.mixer.Channel | None = None
        self._http = requests.Session()

    def _ensure_mixer(self) -> None:
        if not pygame.mixer.get_init():
            try:
                pygame.mixer.init(frequency=self._frequency)
            except pygame.error as exc:
                raise AudioPlayerError(f"Failed to initialize pygame.mixer: {exc}") from exc

    def load_chapter(
        self,
        mp3_path: str | Path,
        timestamps: list[dict[str, Any]],
    ) -> None:
        """Load a chapter MP3 file and index its timestamps by verse_key."""
        resolved_path = Path(mp3_path)
        if not resolved_path.is_file():
            raise FileNotFoundError(f"Chapter MP3 not found: {resolved_path}")

        with self._lock:
            self._stop_locked()
            self._ensure_mixer()
            try:
                pygame.mixer.music.unload()
            except pygame.error:
                pass
            try:
                pygame.mixer.music.load(str(resolved_path))
            except pygame.error as exc:
                raise AudioPlayerError(f"Failed to load MP3 '{resolved_path}': {exc}") from exc

            self._mp3_path = resolved_path
            self._timestamps = {
                str(entry["verse_key"]): entry
                for entry in timestamps
                if entry.get("verse_key")
            }

    def play_ayah(self, verse_key: str) -> None:
        """Stop any active word sound and playback, seek to timestamp_from, and play ayah."""
        self.play_ayah_from_word(verse_key, word_index=1)

    def play_ayah_from_word(self, verse_key: str, word_index: int | None = 1) -> None:
        """Play an ayah starting from the given word's segment start_ms through timestamp_to."""
        with self._lock:
            self._stop_word_sound_locked()
            entry = self._get_verse_entry_locked(verse_key)
            timestamp_from = entry.get("timestamp_from")
            timestamp_to = entry.get("timestamp_to")
            if timestamp_from is None or timestamp_to is None:
                raise AudioPlayerError(f"Missing timestamp_from/timestamp_to for verse '{verse_key}'.")

            start_ms = float(timestamp_from)
            end_ms = float(timestamp_to)
            target_word = 1 if word_index is None else int(word_index)
            if target_word > 1:
                for segment in entry.get("segments") or ():
                    if (
                        isinstance(segment, (list, tuple))
                        and len(segment) >= 3
                        and segment[0] is not None
                        and segment[1] is not None
                        and int(segment[0]) == target_word
                    ):
                        start_ms = float(segment[1])
                        break

            self._play_range_locked(verse_key, start_ms, end_ms)

    def pause_ayah(self) -> bool:
        """Pause active ayah playback and freeze its monotonic stop timer."""
        with self._lock:
            if self._done_event.is_set() or self._paused:
                return False
            if pygame.mixer.get_init():
                pygame.mixer.music.pause()
            self._paused = True
            self._pause_started_at = time.monotonic()
            return True

    def resume_ayah(self) -> bool:
        """Stop any active word sound, resume a paused ayah, and extend its stop timer."""
        with self._lock:
            self._stop_word_sound_locked()
            if self._done_event.is_set() or not self._paused:
                return False
            if self._pause_started_at is not None:
                paused_duration = max(0.0, time.monotonic() - self._pause_started_at)
                self._deadline += paused_duration
            self._paused = False
            self._pause_started_at = None
            if pygame.mixer.get_init():
                pygame.mixer.music.unpause()
            return True

    def play_word(self, verse_key: str, word_index: int) -> None:
        """Pause active ayah, stop any prior word Sound, and play isolated wbw word Sound."""
        sound = self._load_word_sound(verse_key, int(word_index))
        with self._lock:
            self.pause_ayah()
            if pygame.mixer.get_init():
                pygame.mixer.music.pause()
            self._stop_word_sound_locked()
            self._ensure_mixer()
            self.current_word_sound = sound
            self.word_playing_until = time.monotonic() + float(sound.get_length())
            self._active_word_rescue = (str(verse_key), int(word_index))
            self._word_channel = sound.play()

    def stop(self) -> None:
        """Immediately halt active ayah and word playback and cancel the monitor session."""
        with self._lock:
            self._stop_locked()
            self._stop_word_sound_locked()

    def is_playing(self) -> bool:
        """Return True while ayah playback is actively running (not paused/stopped)."""
        with self._lock:
            return (not self._done_event.is_set()) and (not self._paused)

    def is_paused(self) -> bool:
        """Return True when an ayah session is currently paused."""
        with self._lock:
            return (not self._done_event.is_set()) and self._paused

    def is_ayah_active(self) -> bool:
        """Return True while an ayah session exists (either playing or paused)."""
        with self._lock:
            return not self._done_event.is_set()

    def is_word_playing(self) -> bool:
        """Return True while an isolated wbw word Sound is within its playback duration."""
        with self._lock:
            return time.monotonic() < self.word_playing_until

    def _stop_word_sound_locked(self) -> None:
        if self.current_word_sound is not None:
            self.current_word_sound.stop()
            self.current_word_sound = None
        if self._word_channel is not None:
            self._word_channel.stop()
            self._word_channel = None
        self.word_playing_until = 0.0
        self._active_word_rescue = None

    def active_verse_key(self) -> str | None:
        """Return the verse_key of the active (playing or paused) ayah session, if any."""
        with self._lock:
            return None if self._done_event.is_set() else self._active_verse_key

    def get_playback_state(self) -> str:
        """Return current playback mode: 'WORD_RESCUE', 'PAUSED', 'AYAH_FLOW', or 'IDLE'."""
        with self._lock:
            if time.monotonic() < self.word_playing_until:
                return "WORD_RESCUE"
            if not self._done_event.is_set():
                return "PAUSED" if self._paused else "AYAH_FLOW"
            return "IDLE"

    def get_playback_word(self) -> tuple[str | None, int | None]:
        """Return (verse_key, word_index) synchronized with active recitation or word rescue."""
        with self._lock:
            if time.monotonic() < self.word_playing_until and self._active_word_rescue is not None:
                return self._active_word_rescue
            if self._done_event.is_set() or self._active_verse_key is None:
                return None, None

            verse_key = self._active_verse_key
            now_ref = (
                self._pause_started_at
                if (self._paused and self._pause_started_at is not None)
                else time.monotonic()
            )
            remaining_ms = max(0.0, (self._deadline - now_ref) * 1000.0)
            total_ms = max(0.0, self._play_end_ms - self._play_start_ms)
            current_ms = self._play_start_ms + max(0.0, total_ms - remaining_ms)

            entry = self._timestamps.get(verse_key)
            if not entry:
                return verse_key, None

            matched_word: int | None = None
            last_started_word: int | None = None
            for segment in entry.get("segments") or ():
                if not isinstance(segment, (list, tuple)) or len(segment) < 3:
                    continue
                if segment[0] is None or segment[1] is None or segment[2] is None:
                    continue
                word_idx = int(segment[0])
                seg_start = float(segment[1])
                seg_end = float(segment[2])
                if seg_start <= current_ms <= seg_end:
                    matched_word = word_idx
                    break
                if seg_start <= current_ms:
                    last_started_word = word_idx

            return verse_key, (matched_word if matched_word is not None else last_started_word)

    def wait(self, timeout: float | None = None) -> bool:
        """Block until the current ayah playback session finishes or stops."""
        with self._lock:
            done_event = self._done_event
        return done_event.wait(timeout=timeout)

    def wait_word(self, timeout: float | None = None) -> bool:
        """Block until the isolated word Sound finishes playing."""
        deadline = None if timeout is None else (time.monotonic() + timeout)
        while self.is_word_playing():
            if deadline is not None and time.monotonic() >= deadline:
                return False
            time.sleep(0.02)
        return True

    def _load_word_sound(self, verse_key: str, word_index: int) -> pygame.mixer.Sound:
        cache_key = (verse_key, word_index)
        with self._lock:
            self._ensure_mixer()
            cached = self._word_sounds.get(cache_key)
            if cached is not None:
                return cached

        wbw_path = self._download_wbw_word_audio(verse_key, word_index)
        try:
            sound = pygame.mixer.Sound(str(wbw_path))
        except pygame.error as exc:
            raise AudioPlayerError(
                f"Failed to load wbw word sound '{wbw_path}': {exc}"
            ) from exc

        with self._lock:
            self._word_sounds[cache_key] = sound
        return sound

    def _download_wbw_word_audio(self, verse_key: str, word_index: int) -> Path:
        try:
            surah_str, ayah_str = verse_key.split(":", 1)
            surah, ayah = int(surah_str), int(ayah_str)
        except ValueError as exc:
            raise AudioPlayerError(f"Invalid verse_key '{verse_key}'.") from exc

        rel_path = f"wbw/{surah:03d}_{ayah:03d}_{word_index:03d}.mp3"
        dest_path = self._cache_dir / rel_path
        if dest_path.is_file() and dest_path.stat().st_size > 0:
            return dest_path

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.with_suffix(".mp3.part")
        last_err: str = ""
        for base in WBW_AUDIO_BASES:
            url = f"{base}/{rel_path}"
            try:
                with self._http.get(url, stream=True, timeout=self._timeout) as resp:
                    if not resp.ok:
                        last_err = f"{resp.status_code} from {url}"
                        continue
                    with tmp_path.open("wb") as fh:
                        for chunk in resp.iter_content(chunk_size=32768):
                            if chunk:
                                fh.write(chunk)
                    tmp_path.replace(dest_path)
                    return dest_path
            except requests.RequestException as exc:
                last_err = str(exc)

        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise AudioPlayerError(
            f"Failed to download isolated word audio for {verse_key} word {word_index}: {last_err}"
        )

    def _get_verse_entry_locked(self, verse_key: str) -> dict[str, Any]:
        if self._mp3_path is None:
            raise AudioPlayerError("No chapter loaded. Call load_chapter() first.")
        entry = self._timestamps.get(verse_key)
        if entry is None:
            raise AudioPlayerError(f"Verse '{verse_key}' not found in loaded timestamps.")
        return entry

    def _stop_locked(self) -> None:
        self._session_id += 1
        self._active_verse_key = None
        self._play_start_ms = 0.0
        self._play_end_ms = 0.0
        self._paused = False
        self._pause_started_at = None
        self._deadline = 0.0
        if self._cancel_event is not None:
            self._cancel_event.set()
            self._cancel_event = None
        if pygame.mixer.get_init():
            pygame.mixer.music.stop()
        self._done_event.set()

    def _play_range_locked(self, verse_key: str, start_ms: float, end_ms: float) -> None:
        self._stop_locked()
        self._ensure_mixer()

        duration_ms = end_ms - start_ms
        if duration_ms <= 0:
            return

        start_sec = max(0.0, start_ms / 1000.0)
        try:
            pygame.mixer.music.play(loops=0, start=start_sec)
        except pygame.error as exc:
            raise AudioPlayerError(
                f"Failed to start playback at {start_sec:.3f}s: {exc}"
            ) from exc

        session_id = self._session_id
        cancel_event = threading.Event()
        done_event = threading.Event()
        self._active_verse_key = verse_key
        self._play_start_ms = float(start_ms)
        self._play_end_ms = float(end_ms)
        self._paused = False
        self._pause_started_at = None
        self._deadline = time.monotonic() + (duration_ms / 1000.0)
        self._cancel_event = cancel_event
        self._done_event = done_event

        monitor = threading.Thread(
            target=self._monitor_playback,
            args=(session_id, cancel_event, done_event),
            daemon=True,
            name=f"audio-monitor-{session_id}",
        )
        self._monitor_thread = monitor
        monitor.start()

    def _monitor_playback(
        self,
        session_id: int,
        cancel_event: threading.Event,
        done_event: threading.Event,
    ) -> None:
        try:
            while True:
                with self._lock:
                    if session_id != self._session_id:
                        return
                    paused = self._paused
                    remaining = self._deadline - time.monotonic()

                if paused:
                    if cancel_event.wait(timeout=0.05):
                        return
                    continue

                if remaining <= 0:
                    break
                if cancel_event.wait(timeout=min(remaining, 0.05)):
                    return

                with self._lock:
                    if session_id != self._session_id:
                        return
                    if not self._paused and pygame.mixer.get_init() and not pygame.mixer.music.get_busy():
                        return

            with self._lock:
                if session_id == self._session_id and not cancel_event.is_set():
                    if pygame.mixer.get_init():
                        pygame.mixer.music.stop()
                    self._active_verse_key = None
                    self._paused = False
                    self._pause_started_at = None
        finally:
            done_event.set()


_default_player: AudioPlayer | None = None


def _get_default_player() -> AudioPlayer:
    global _default_player
    if _default_player is None:
        _default_player = AudioPlayer()
    return _default_player


def load_chapter(mp3_path: str | Path, timestamps: list[dict[str, Any]]) -> None:
    """Load a chapter MP3 and index its timestamps by verse_key."""
    _get_default_player().load_chapter(mp3_path, timestamps)


def play_ayah(verse_key: str) -> None:
    """Play a single ayah using loaded timestamp boundaries."""
    _get_default_player().play_ayah(verse_key)


def play_ayah_from_word(verse_key: str, word_index: int | None = 1) -> None:
    """Play an ayah starting at the given word_index through timestamp_to."""
    _get_default_player().play_ayah_from_word(verse_key, word_index=word_index)


def pause_ayah() -> bool:
    """Pause the active ayah recitation."""
    return _get_default_player().pause_ayah()


def resume_ayah() -> bool:
    """Resume the paused ayah recitation."""
    return _get_default_player().resume_ayah()


def play_word(verse_key: str, word_index: int) -> None:
    """Pause any active ayah and play the isolated wbw word Sound once."""
    _get_default_player().play_word(verse_key, word_index)


def stop() -> None:
    """Immediately stop active playback and cancel the monitor session."""
    _get_default_player().stop()


if __name__ == "__main__":
    from qf_client import download_chapter_audio, get_chapter_audio

    RECITER_ID = 7
    CHAPTER_NUMBER = 1

    audio_data = get_chapter_audio(RECITER_ID, CHAPTER_NUMBER)
    mp3_file = download_chapter_audio(
        reciter_id=RECITER_ID,
        chapter_number=CHAPTER_NUMBER,
        audio_url=audio_data["audio_url"],
    )

    player = AudioPlayer()
    player.load_chapter(mp3_file, audio_data["timestamps"])

    print("Playing verse 1:1...")
    player.play_ayah("1:1")
    time.sleep(1.5)

    print("Double-tap word rescue: word 2 of 1:1 (pauses ayah)...")
    player.play_word("1:1", 2)
    player.wait_word()

    print("Resuming verse 1:1...")
    player.resume_ayah()
    player.wait()
    print("Playback test complete.")
