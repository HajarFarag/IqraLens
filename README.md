# IqraLens

**A screen-free Quran companion that turns an unmodified physical Mushaf and an overhead camera rig into an interactive, reciter-synced reading station.**

Point at any ayah on a physical paper Mushaf to hear live telawah with synced translation, or double-tap any unfamiliar Arabic word to hear its pronunciation immediately—with **zero stickers, QR tags, or sensors** on the pages.

> **Demo Video:** [Watch IqraLens on YouTube](https://youtu.be/eN8cju76WQI) *(jump to [2:36](https://www.youtube.com/watch?v=eN8cju76WQI&t=156s) for the live physical Mushaf pointing & double-tap demo)*

---

## Why IqraLens? (Physical Product Track)

During Ramadan, learners and non-native Arabic readers using a physical Mushaf often run into two friction points:

1. **Word hesitation:** Getting stuck on an unfamiliar Arabic word forces them to stop reading, pick up a phone, and search for it.
2. **Audio drift:** Trying to follow along with external audio or video recitation makes it easy to lose their place and have to rewind to realign.

IqraLens solves both while preserving the tactile, screen-free focus of reading from a real paper Mushaf. An elevated overhead camera (prototyping smart-glasses POV) tracks your fingertip directly over your existing Mushaf and plays reciter-synced audio locally.

---

## Features & Physical Interaction

- **Markerless Physical Rig:** Works with any unmodified physical Mushaf under an elevated overhead webcam—no embedded sensors, NFC tags, or page stickers required.
- **4-Corner Homography Calibration:** Interactive 4-point corner calibration maps the physical two-page spread cleanly to normalized ayah and word coordinates.
- **MediaPipe Hands Tracking:** Tracks fingertip position with One-Euro smoothing (`OneEuroFilter2D`) to distinguish intentional pointing from natural hand motion.
- **Two Reading Modes:**
  - **Ayah Flow:** Hover/point at any ayah on paper to start reciter-synced recitation with live word-by-word tracking and synced English translation.
  - **Word Rescue:** Double-tap an unfamiliar word on the physical page to hear that single word's pronunciation immediately without playing the full ayah.
- **Physical Page-Turn Detection:** Flipping pages on the physical Mushaf is detected by the vision pipeline to automatically switch the active spread.
- **Companion Reader & Accessibility:**
  - 5 Murattal reciters (Mishari Rashid al-`Afasy, Abdul Basit Abdul Samad, Mahmoud Khaleel Al-Husary, Muhammad Siddiq al-Minshawi, Abdur-Rahman as-Sudais)
  - English translations (Saheeh International & Abdel Haleem)
  - Two-page book spread or single-page view, plus Light (Parchment) and Dark (Slate Night) themes
  - Keyboard shortcuts (`Space` play/stop, `←`/`→` pages, `T` translation toggle, `[`/`]` sidebars, `Esc`)
  - Session persistence for resuming where you left off

---

## Architecture & Project Structure

- `server.py` — FastAPI backend (`app`) orchestrating the vision loop, MJPEG camera stream, SSE live state updates, calibration, and audio actions.
- `vision_tracker.py` — OpenCV camera capture, 4-corner perspective homography, MediaPipe Hands (`hand_landmarker.task`), hover/double-tap triggers, and page-turn detection.
- `qf_client.py` — Quran Foundation Content API v4 OAuth2 client with local caching for verses, translations, QCF page fonts, and reciter audio/word timing segments.
- `audio_player.py` — Pygame-based local audio playback and word-level timing synchronization.
- `user_store.py` — SQLite persistence (`iqralens.db`) for accounts, sessions, and per-user reader state.
- `page_layouts/` — Precomputed Mushaf word/line bounding layouts (`page_1.json`–`page_604.json`, built via `scripts/build_qcf_layouts.py`).
- `static/` — Companion web UI (`index.html`), Uthmanic Hafs font, and branding/calligraphy assets.

---

## Hardware & Setup

### Physical Rig
- Unmodified physical Mushaf laid flat on a desk
- Elevated overhead USB webcam overlooking the open two-page spread
- Steady lighting and local speaker/headphone audio output

### Software Installation

1. **Clone the repository and create a virtual environment:**
   ```bash
   git clone https://github.com/HajarFarag/IqraLens.git
   cd IqraLens
   python -m venv .venv
   ```
   Activate it:
   - Windows (PowerShell): `.venv\Scripts\Activate.ps1`
   - macOS / Linux: `source .venv/bin/activate`

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   Create a `.env` file in the project root with your [Quran Foundation Content API v4](https://api-docs.quran.foundation/) credentials:
   ```env
   QF_CLIENT_ID=your_client_id
   QF_CLIENT_SECRET=your_client_secret
   QF_ENV=prelive
   ```
   *(Optional: `QF_ENV` supports `prelive` or `production`; `QF_SCOPES` defaults to `content.quran.read content.audio.read content.translations.read`.)*

   > On first run, `vision_tracker.py` automatically downloads MediaPipe's `hand_landmarker.task` into `./cache/` if it is not already present.

4. **Run the server:**
   ```bash
   uvicorn server:app --host 127.0.0.1 --port 8000
   ```

5. **Calibrate & Read:**
   Open `http://127.0.0.1:8000` in your browser, open the **Live Vision Feed**, click **Recalibrate** (or fullscreen the camera feed), and click the 4 corners of your open physical Mushaf in order (Top-Left → Top-Right → Bottom-Right → Bottom-Left).

---

## Current Limits & Roadmap

- **Current limits:** Requires manual 4-corner calibration on a steady overhead camera and plays audio through local output.
- **Next:** ML-based page and corner detection for calibration-free tracking and automatic page recognition, plus mobile/browser-native camera support.

---

## Credits

- **Data & Audio:** [Quran Foundation Content API v4](https://api-docs.quran.foundation/) (verses, QCF page layouts/fonts, reciter audio & word segments, translations)
- **Vision & Stack:** FastAPI, OpenCV, MediaPipe Hands (`hand_landmarker.task`), Pygame, SQLite
- **Calligraphy:** **WallartExtravagance** for the calligraphy featured in the IqraLens logo

Built by **Hajar Farag**.

