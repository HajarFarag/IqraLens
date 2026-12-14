"""SQLite-backed user accounts, sessions, and per-user state persistence for IqraLens."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
import uuid
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

PBKDF2_ITERATIONS = 200_000
SESSION_TTL_DAYS = 30
DEFAULT_Y_OFFSET = 0.062

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_iso(dt: datetime | None = None) -> str:
    target = dt or _utc_now()
    return target.replace(microsecond=0).isoformat()


def _hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, iter_str, salt_hex, digest_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except (ValueError, TypeError):
        return False

    candidate = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        iterations,
    )
    return hmac.compare_digest(candidate, expected)


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def normalize_theme(value: Any, default: str = "light") -> str:
    raw = str(value or "").strip().lower()
    if raw in ("light", "parchment"):
        return "light"
    if raw in ("dark", "emerald", "ink"):
        return "dark"
    return default


def normalize_spread_mode(value: Any, default: str = "two_page_spread") -> str:
    if isinstance(value, bool):
        return "two_page_spread" if value else "single"
    raw = str(value or "").strip().lower()
    if raw in ("single", "single_page", "false", "0"):
        return "single"
    if raw in ("two_page_spread", "spread", "two_page", "true", "1"):
        return "two_page_spread"
    return default


def spread_mode_to_bool(value: Any) -> bool:
    return normalize_spread_mode(value) == "two_page_spread"


def default_progress() -> dict[str, Any]:
    return {
        "last_page": 1,
        "last_surah": 1,
        "last_ayah": 1,
        "last_word_index": None,
        "updated_at": _utc_iso(),
        "completed_ayahs": [],
        "bookmarks": [],
        "pages_visited": [1],
    }


def default_calibration() -> dict[str, Any]:
    return {
        "corners": [],
        "y_offset": DEFAULT_Y_OFFSET,
        "spread_mode": "two_page_spread",
        "updated_at": None,
    }


def default_settings(theme: str = "light") -> dict[str, Any]:
    return {
        "theme": normalize_theme(theme, default="light"),
        "reciter_id": 7,
        "translation_id": 20,
        "playback_mode": "ayah_flow",
        "audio_speed": 1.0,
    }


class UserStoreError(ValueError):
    """Raised on validation or duplicate-account errors in UserStore."""


class UserStore:
    """Thread-safe SQLite store for IqraLens user accounts, sessions, and synced state."""

    def __init__(self, db_path: str | Path = "./iqralens.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        user_id TEXT PRIMARY KEY,
                        first_name TEXT NOT NULL,
                        last_name TEXT NOT NULL,
                        email TEXT NOT NULL UNIQUE,
                        password_hash TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        progress_json TEXT NOT NULL,
                        calibration_json TEXT NOT NULL,
                        settings_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS sessions (
                        token_hash TEXT PRIMARY KEY,
                        user_id TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        expires_at TEXT NOT NULL,
                        FOREIGN KEY (user_id) REFERENCES users (user_id) ON DELETE CASCADE
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions (user_id)"
                )
                conn.commit()

    @staticmethod
    def _row_to_profile(row: sqlite3.Row) -> dict[str, Any]:
        progress = {**default_progress(), **json.loads(row["progress_json"])}
        calibration = {**default_calibration(), **json.loads(row["calibration_json"])}
        settings = {**default_settings(), **json.loads(row["settings_json"])}
        calibration["spread_mode"] = normalize_spread_mode(calibration.get("spread_mode"))
        settings["theme"] = normalize_theme(settings.get("theme"))
        return {
            "user_id": row["user_id"],
            "first_name": row["first_name"],
            "last_name": row["last_name"],
            "email": row["email"],
            "created_at": row["created_at"],
            "progress": progress,
            "calibration": calibration,
            "settings": settings,
        }

    def create_user(
        self,
        first_name: str,
        last_name: str,
        email: str,
        password: str,
        accept_terms: bool = False,
        initial_theme: str = "light",
    ) -> dict[str, Any]:
        """Register a new user account with default progress, calibration, and settings."""
        fn = (first_name or "").strip()
        ln = (last_name or "").strip()
        em = (email or "").strip().lower()
        pw = password or ""

        if not fn or not ln:
            raise UserStoreError("First name and last name are required.")
        if not _EMAIL_RE.match(em):
            raise UserStoreError("Please enter a valid email address.")
        if len(pw) < 6:
            raise UserStoreError("Password must be at least 6 characters long.")
        if not accept_terms:
            raise UserStoreError("Please accept the Terms & Conditions to create an account.")

        user_id = str(uuid.uuid4())
        created_at = _utc_iso()
        pw_hash = _hash_password(pw)
        progress = default_progress()
        calibration = default_calibration()
        settings = default_settings(theme=initial_theme)

        with self._lock:
            with self._connect() as conn:
                existing = conn.execute(
                    "SELECT user_id FROM users WHERE email = ?", (em,)
                ).fetchone()
                if existing is not None:
                    raise UserStoreError("An account with this email already exists.")

                conn.execute(
                    """
                    INSERT INTO users (
                        user_id, first_name, last_name, email, password_hash,
                        created_at, progress_json, calibration_json, settings_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        user_id,
                        fn,
                        ln,
                        em,
                        pw_hash,
                        created_at,
                        json.dumps(progress, ensure_ascii=False),
                        json.dumps(calibration, ensure_ascii=False),
                        json.dumps(settings, ensure_ascii=False),
                    ),
                )
                conn.commit()
                row = conn.execute(
                    "SELECT * FROM users WHERE user_id = ?", (user_id,)
                ).fetchone()
                assert row is not None
                return self._row_to_profile(row)

    def authenticate_user(self, email: str, password: str) -> dict[str, Any] | None:
        """Verify email and password, returning the user profile or None."""
        em = (email or "").strip().lower()
        pw = password or ""
        if not em or not pw:
            return None

        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM users WHERE email = ?", (em,)
                ).fetchone()
        if row is None:
            return None
        if not _verify_password(pw, row["password_hash"]):
            return None
        return self._row_to_profile(row)

    def create_session(self, user_id: str) -> str:
        """Create and persist a new opaque session token for user_id."""
        token = secrets.token_urlsafe(32)
        token_hash = _hash_token(token)
        now = _utc_now()
        expires = now + timedelta(days=SESSION_TTL_DAYS)

        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "DELETE FROM sessions WHERE expires_at <= ?",
                    (_utc_iso(now),),
                )
                conn.execute(
                    """
                    INSERT INTO sessions (token_hash, user_id, created_at, expires_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (token_hash, user_id, _utc_iso(now), _utc_iso(expires)),
                )
                conn.commit()
        return token

    def get_user_by_session(self, token: str | None) -> dict[str, Any] | None:
        """Resolve an active, unexpired session token to a user profile."""
        if not token:
            return None
        token_hash = _hash_token(token.strip())
        now_iso = _utc_iso()

        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    """
                    SELECT u.*
                    FROM sessions s
                    JOIN users u ON u.user_id = s.user_id
                    WHERE s.token_hash = ? AND s.expires_at > ?
                    """,
                    (token_hash, now_iso),
                ).fetchone()
        return self._row_to_profile(row) if row is not None else None

    def get_user_by_id(self, user_id: str) -> dict[str, Any] | None:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM users WHERE user_id = ?", (user_id,)
                ).fetchone()
        return self._row_to_profile(row) if row is not None else None

    def delete_session(self, token: str | None) -> None:
        """Invalidate a session token."""
        if not token:
            return
        token_hash = _hash_token(token.strip())
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "DELETE FROM sessions WHERE token_hash = ?", (token_hash,)
                )
                conn.commit()

    def update_user_state(
        self,
        user_id: str,
        progress: dict[str, Any] | None = None,
        calibration: dict[str, Any] | None = None,
        settings: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically merge and persist progress, calibration, and/or settings for user_id."""
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM users WHERE user_id = ?", (user_id,)
                ).fetchone()
                if row is None:
                    raise UserStoreError("User account not found.")

                profile = self._row_to_profile(row)
                cur_progress = profile["progress"]
                cur_calibration = profile["calibration"]
                cur_settings = profile["settings"]

                if progress:
                    self._merge_progress(cur_progress, progress)
                if calibration:
                    self._merge_calibration(cur_calibration, calibration)
                if settings:
                    self._merge_settings(cur_settings, settings)

                conn.execute(
                    """
                    UPDATE users
                    SET progress_json = ?, calibration_json = ?, settings_json = ?
                    WHERE user_id = ?
                    """,
                    (
                        json.dumps(cur_progress, ensure_ascii=False),
                        json.dumps(cur_calibration, ensure_ascii=False),
                        json.dumps(cur_settings, ensure_ascii=False),
                        user_id,
                    ),
                )
                conn.commit()
                updated = conn.execute(
                    "SELECT * FROM users WHERE user_id = ?", (user_id,)
                ).fetchone()
                assert updated is not None
                return self._row_to_profile(updated)

    @staticmethod
    def _merge_progress(target: dict[str, Any], patch: dict[str, Any]) -> None:
        if "last_page" in patch and patch["last_page"] is not None:
            page_num = max(1, min(604, int(patch["last_page"])))
            target["last_page"] = page_num
            visited = [int(p) for p in target.get("pages_visited") or [] if 1 <= int(p) <= 604]
            if page_num not in visited:
                visited.append(page_num)
            target["pages_visited"] = visited[-100:]

        if "last_surah" in patch and patch["last_surah"] is not None:
            target["last_surah"] = max(1, min(114, int(patch["last_surah"])))

        if "last_ayah" in patch and patch["last_ayah"] is not None:
            target["last_ayah"] = max(1, int(patch["last_ayah"]))

        if "last_word_index" in patch:
            wi = patch["last_word_index"]
            target["last_word_index"] = None if wi is None else max(1, int(wi))

        if isinstance(patch.get("pages_visited"), list):
            seen_pages: list[int] = []
            for p in patch["pages_visited"]:
                try:
                    pi = int(p)
                except (TypeError, ValueError):
                    continue
                if 1 <= pi <= 604 and pi not in seen_pages:
                    seen_pages.append(pi)
            if seen_pages:
                target["pages_visited"] = seen_pages[-100:]

        if isinstance(patch.get("completed_ayahs"), list):
            target["completed_ayahs"] = list(
                dict.fromkeys(str(v) for v in patch["completed_ayahs"] if v)
            )[-500:]
        if patch.get("completed_ayah_add"):
            vk = str(patch["completed_ayah_add"]).strip()
            completed = list(target.get("completed_ayahs") or [])
            if vk and vk not in completed:
                completed.append(vk)
                target["completed_ayahs"] = completed[-500:]

        if isinstance(patch.get("bookmarks"), list):
            target["bookmarks"] = list(
                dict.fromkeys(str(v) for v in patch["bookmarks"] if v)
            )[-200:]
        if patch.get("bookmark_toggle"):
            vk = str(patch["bookmark_toggle"]).strip()
            bookmarks = list(target.get("bookmarks") or [])
            if vk in bookmarks:
                bookmarks.remove(vk)
            elif vk:
                bookmarks.append(vk)
            target["bookmarks"] = bookmarks[-200:]

        target["updated_at"] = _utc_iso()

    @staticmethod
    def _merge_calibration(target: dict[str, Any], patch: dict[str, Any]) -> None:
        raw_corners = (
            patch.get("corners")
            if "corners" in patch
            else patch.get("src_points", patch.get("src_corners_norm"))
        )
        if raw_corners is not None:
            if len(raw_corners) == 0:
                target["corners"] = []
            elif len(raw_corners) == 4:
                cleaned: list[list[float]] = []
                for pt in raw_corners:
                    x = max(0.0, min(1.0, float(pt[0])))
                    y = max(0.0, min(1.0, float(pt[1])))
                    cleaned.append([round(x, 6), round(y, 6)])
                target["corners"] = cleaned
            else:
                raise UserStoreError("Calibration corners must contain 4 points or be empty.")

        if "y_offset" in patch and patch["y_offset"] is not None:
            target["y_offset"] = round(max(0.0, min(0.25, float(patch["y_offset"]))), 4)

        if "spread_mode" in patch and patch["spread_mode"] is not None:
            target["spread_mode"] = normalize_spread_mode(patch["spread_mode"])

        target["updated_at"] = _utc_iso()

    @staticmethod
    def _merge_settings(target: dict[str, Any], patch: dict[str, Any]) -> None:
        if "theme" in patch and patch["theme"] is not None:
            target["theme"] = normalize_theme(patch["theme"], default=target.get("theme", "light"))

        if "reciter_id" in patch and patch["reciter_id"] is not None:
            target["reciter_id"] = max(1, int(patch["reciter_id"]))

        if "translation_id" in patch and patch["translation_id"] is not None:
            tid = int(patch["translation_id"])
            if tid not in (20, 85):
                raise UserStoreError(f"Unsupported translation_id '{tid}'.")
            target["translation_id"] = tid

        if "playback_mode" in patch and patch["playback_mode"] is not None:
            mode = str(patch["playback_mode"]).strip().lower()
            if mode not in ("ayah_flow", "word_rescue"):
                raise UserStoreError(f"Unsupported playback_mode '{mode}'.")
            target["playback_mode"] = mode

        if "audio_speed" in patch and patch["audio_speed"] is not None:
            target["audio_speed"] = round(max(0.5, min(2.0, float(patch["audio_speed"]))), 2)
