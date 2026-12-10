"""Quran Foundation Content API v4 client with OAuth2 token and MP3 caching."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()

DEFAULT_SCOPES = "content.quran.read content.audio.read content.translations.read"
TOKEN_CACHE_TTL_SECONDS = 3500

ENV_URLS = {
    "prelive": {
        "oauth_url": "https://prelive-oauth2.quran.foundation/oauth2/token",
        "api_base": "https://apis-prelive.quran.foundation/content/api/v4",
    },
    "production": {
        "oauth_url": "https://oauth2.quran.foundation/oauth2/token",
        "api_base": "https://apis.quran.foundation/content/api/v4",
    },
}


class QuranFoundationError(RuntimeError):
    """Raised when authentication or an API request fails."""


class QuranFoundationClient:
    """Client for the Quran Foundation Content API v4."""

    def __init__(
        self,
        client_id: str | None = None,
        client_secret: str | None = None,
        env: str | None = None,
        scopes: str | None = None,
        cache_dir: str | Path = "./cache",
        timeout: float = 30.0,
    ) -> None:
        self.client_id = (client_id or os.getenv("QF_CLIENT_ID") or "").strip()
        self.client_secret = (client_secret or os.getenv("QF_CLIENT_SECRET") or "").strip()
        self.env = (env or os.getenv("QF_ENV") or "prelive").strip().lower()
        self.scopes = (scopes or os.getenv("QF_SCOPES") or DEFAULT_SCOPES).strip()
        self.cache_dir = Path(cache_dir)
        self.timeout = timeout

        if not self.client_id or not self.client_secret:
            raise QuranFoundationError(
                "QF_CLIENT_ID and QF_CLIENT_SECRET must be set in .env or passed explicitly."
            )
        if self.env not in ENV_URLS:
            raise QuranFoundationError(
                f"Unsupported QF_ENV '{self.env}'. Expected 'prelive' or 'production'."
            )

        urls = ENV_URLS[self.env]
        self.oauth_url = urls["oauth_url"]
        self.api_base = urls["api_base"]

        self._session = requests.Session()
        self._token_lock = threading.Lock()
        self._access_token: str | None = None
        self._token_expires_at: float = 0.0

    def get_access_token(self, force_refresh: bool = False) -> str:
        """Fetch an OAuth2 client-credentials token and cache it in memory for 3500 seconds."""
        with self._token_lock:
            now = time.monotonic()
            if not force_refresh and self._access_token and now < self._token_expires_at:
                return self._access_token

            response = self._session.post(
                self.oauth_url,
                auth=(self.client_id, self.client_secret),
                data={
                    "grant_type": "client_credentials",
                    "scope": self.scopes,
                },
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=self.timeout,
            )
            if not response.ok:
                raise QuranFoundationError(
                    f"OAuth token request failed ({response.status_code}): {response.text}"
                )

            payload = response.json()
            token = payload.get("access_token")
            if not token:
                raise QuranFoundationError(f"OAuth response missing access_token: {payload}")

            self._access_token = token
            self._token_expires_at = now + TOKEN_CACHE_TTL_SECONDS
            return token

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Send an authenticated GET request to the Content API v4."""
        url = f"{self.api_base}/{path.lstrip('/')}"
        for attempt in range(2):
            token = self.get_access_token(force_refresh=(attempt == 1))
            headers = {
                "x-auth-token": token,
                "x-client-id": self.client_id,
                "Accept": "application/json",
            }
            response = self._session.get(
                url,
                params=params,
                headers=headers,
                timeout=self.timeout,
            )
            if response.status_code == 401 and attempt == 0:
                continue
            if not response.ok:
                raise QuranFoundationError(
                    f"GET {url} failed ({response.status_code}): {response.text}"
                )
            return response.json()
        raise QuranFoundationError(f"GET {url} failed after token refresh.")

    def list_chapter_reciters(self, language: str = "en") -> list[dict[str, Any]]:
        """List available chapter reciters from GET /resources/chapter_reciters."""
        data = self._get("/resources/chapter_reciters", params={"language": language})
        return data.get("reciters", [])

    def get_chapter_audio(self, reciter_id: int, chapter_number: int) -> dict[str, Any]:
        """Fetch chapter audio_url and word-level timing segments."""
        data = self._get(
            f"/chapter_recitations/{reciter_id}/{chapter_number}",
            params={"segments": "true"},
        )
        audio_file = data.get("audio_file") or {}
        if not audio_file.get("audio_url"):
            raise QuranFoundationError(
                f"No audio_url returned for reciter {reciter_id}, chapter {chapter_number}."
            )

        timestamps = [
            {
                "verse_key": ts.get("verse_key"),
                "timestamp_from": ts.get("timestamp_from"),
                "timestamp_to": ts.get("timestamp_to"),
                "segments": ts.get("segments", []),
            }
            for ts in audio_file.get("timestamps", [])
        ]
        return {
            "audio_url": audio_file["audio_url"],
            "duration": audio_file.get("duration"),
            "format": audio_file.get("format"),
            "timestamps": timestamps,
        }

    def _get_paginated_verses(
        self,
        path: str,
        params: dict[str, Any],
        per_page: int = 50,
    ) -> list[dict[str, Any]]:
        """Fetch all pages of verses from a paginated /verses endpoint."""
        verses: list[dict[str, Any]] = []
        page = 1

        while True:
            page_params = {**params, "page": page, "per_page": per_page}
            data = self._get(path, params=page_params)
            verses.extend(data.get("verses", []))

            pagination = data.get("pagination") or {}
            next_page = pagination.get("next_page")
            if not next_page:
                break
            page = next_page

        return verses

    def get_chapter_verses(
        self,
        chapter_number: int,
        translations: str | int = 131,
        words: bool = True,
        per_page: int = 50,
    ) -> list[dict[str, Any]]:
        """Fetch all Arabic verses (with words) and translations for a chapter."""
        return self._get_paginated_verses(
            f"/verses/by_chapter/{chapter_number}",
            params={
                "words": str(words).lower(),
                "translations": str(translations),
                "fields": "text_uthmani",
            },
            per_page=per_page,
        )

    def get_page_verses(
        self,
        page_number: int,
        translations: str | int = "20,85",
        words: bool = True,
        per_page: int = 50,
    ) -> list[dict[str, Any]]:
        """Fetch all Arabic verses (with words) and translations for a Mushaf page (1..604)."""
        page_num = int(page_number)
        if not (1 <= page_num <= 604):
            raise ValueError(f"page_number must be between 1 and 604, got {page_num}.")
        return self._get_paginated_verses(
            f"/verses/by_page/{page_num}",
            params={
                "words": str(words).lower(),
                "translations": str(translations),
                "fields": "text_uthmani",
                "word_fields": "line_number,text_uthmani,audio_url",
            },
            per_page=per_page,
        )

    def generate_standard_page_layout(
        self,
        page_number: int,
        output_dir: str | Path = "./page_layouts",
    ) -> dict[str, Any]:
        """Generate RTL word/verse bounding boxes for a standard 15-line Mushaf page."""
        page_num = int(page_number)
        if not (1 <= page_num <= 604):
            raise ValueError(f"page_number must be between 1 and 604, got {page_num}.")

        api_verses = self._get_paginated_verses(
            f"/verses/by_page/{page_num}",
            params={
                "words": "true",
                "word_fields": "line_number,text_uthmani,audio_url",
            },
        )
        if not api_verses:
            raise QuranFoundationError(f"No verses returned for page {page_num}.")

        # Group clickable words by API line_number (1..15) while preserving verse order
        lines: dict[int, list[tuple[str, dict[str, Any]]]] = {ln: [] for ln in range(1, 16)}
        verse_order: list[str] = []
        verse_words_out: dict[str, list[dict[str, Any]]] = {}

        for verse in api_verses:
            vk = str(verse["verse_key"])
            verse_order.append(vk)
            verse_words_out[vk] = []
            for word in verse.get("words", []):
                if word.get("char_type_name") != "word":
                    continue
                line_num = int(word.get("line_number") or 1)
                line_num = max(1, min(15, line_num))
                lines[line_num].append((vk, word))

        # Divide page height into 15 equal rows and each row's width RTL by char length
        row_height = 1.0 / 15.0
        for line_num in range(1, 16):
            line_items = lines[line_num]
            if not line_items:
                continue

            y_min = (line_num - 1) * row_height
            y_max = line_num * row_height
            weights = [
                max(1, len((w.get("text_uthmani") or w.get("text") or "").strip()))
                for _, w in line_items
            ]
            total_weight = sum(weights)

            x_cursor = 1.0
            for idx, ((vk, word), weight) in enumerate(zip(line_items, weights)):
                x_max = x_cursor
                if idx == len(line_items) - 1:
                    x_min = 0.0
                else:
                    x_min = max(0.0, x_cursor - (weight / total_weight))
                x_cursor = x_min

                entry: dict[str, Any] = {
                    "word_index": int(word["position"]),
                    "text": word.get("text_uthmani") or word.get("text") or "",
                    "line_number": line_num,
                    "bbox": [round(x_min, 4), round(y_min, 4), round(x_max, 4), round(y_max, 4)],
                }
                if word.get("audio_url"):
                    entry["audio_url"] = word["audio_url"]
                verse_words_out[vk].append(entry)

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
            verses_payload.append(
                {
                    "verse_key": vk,
                    "bbox": v_bbox,
                    "words": words_list,
                }
            )

        first_surah = int(verse_order[0].split(":")[0]) if verse_order else 1
        layout_payload: dict[str, Any] = {
            "page": page_num,
            "surah": first_surah,
            "name": f"Page {page_num}",
            "reading_direction": "rtl",
            "generated": True,
            "verses": verses_payload,
        }

        out_path = Path(output_dir) / f"page_{page_num}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(layout_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return layout_payload

    def download_chapter_audio(
        self,
        reciter_id: int,
        chapter_number: int,
        audio_url: str | None = None,
        cache_dir: str | Path | None = None,
    ) -> Path:
        """Download and cache a chapter MP3 locally in ./cache for zero-lag playback."""
        target_dir = Path(cache_dir) if cache_dir is not None else self.cache_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        dest_path = target_dir / f"reciter_{reciter_id}_chapter_{chapter_number}.mp3"

        if dest_path.exists() and dest_path.stat().st_size > 0:
            return dest_path

        if not audio_url:
            audio_data = self.get_chapter_audio(reciter_id, chapter_number)
            audio_url = audio_data["audio_url"]

        tmp_path = dest_path.with_suffix(".mp3.part")
        with self._session.get(audio_url, stream=True, timeout=self.timeout) as response:
            if not response.ok:
                raise QuranFoundationError(
                    f"Audio download failed ({response.status_code}): {audio_url}"
                )
            with tmp_path.open("wb") as fh:
                for chunk in response.iter_content(chunk_size=65536):
                    if chunk:
                        fh.write(chunk)
        tmp_path.replace(dest_path)
        return dest_path


_default_client: QuranFoundationClient | None = None


def _get_default_client() -> QuranFoundationClient:
    global _default_client
    if _default_client is None:
        _default_client = QuranFoundationClient()
    return _default_client


def list_chapter_reciters(language: str = "en") -> list[dict[str, Any]]:
    """List available chapter reciters."""
    return _get_default_client().list_chapter_reciters(language=language)


def get_chapter_audio(reciter_id: int, chapter_number: int) -> dict[str, Any]:
    """Fetch a chapter's audio URL and word-level timing segments."""
    return _get_default_client().get_chapter_audio(reciter_id, chapter_number)


def get_chapter_verses(
    chapter_number: int,
    translations: str | int = 131,
    words: bool = True,
    per_page: int = 50,
) -> list[dict[str, Any]]:
    """Fetch Arabic verse text and English translation for a chapter."""
    return _get_default_client().get_chapter_verses(
        chapter_number=chapter_number,
        translations=translations,
        words=words,
        per_page=per_page,
    )


def get_page_verses(
    page_number: int,
    translations: str | int = "20,85",
    words: bool = True,
    per_page: int = 50,
) -> list[dict[str, Any]]:
    """Fetch Arabic verse text, words, and translations for a Mushaf page (1..604)."""
    return _get_default_client().get_page_verses(
        page_number=page_number,
        translations=translations,
        words=words,
        per_page=per_page,
    )


def download_chapter_audio(
    reciter_id: int,
    chapter_number: int,
    audio_url: str | None = None,
    cache_dir: str | Path = "./cache",
) -> Path:
    """Download and cache the chapter MP3 locally in ./cache."""
    return _get_default_client().download_chapter_audio(
        reciter_id=reciter_id,
        chapter_number=chapter_number,
        audio_url=audio_url,
        cache_dir=cache_dir,
    )


def generate_standard_page_layout(
    page_number: int,
    output_dir: str | Path = "./page_layouts",
) -> dict[str, Any]:
    """Fetch page words and cache a 15-row RTL layout JSON in page_layouts/."""
    return _get_default_client().generate_standard_page_layout(
        page_number=page_number,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    RECITER_ID = 7
    CHAPTER_NUMBER = 1

    audio_info = get_chapter_audio(RECITER_ID, CHAPTER_NUMBER)
    print(f"Audio URL: {audio_info['audio_url']}")
    print(f"Verse timestamps ({len(audio_info['timestamps'])} verses):")
    for ts in audio_info["timestamps"]:
        print(
            f"  {ts['verse_key']}: {ts['timestamp_from']}ms -> {ts['timestamp_to']}ms "
            f"({len(ts['segments'])} word segments)"
        )
        if ts["segments"]:
            print(f"    segments: {ts['segments']}")

