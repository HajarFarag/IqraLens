"""Batch QCF Mushaf glyph layout generator for IqraLens (Pages 1–604)."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qf_client import QuranFoundationClient
from vision_tracker import PageLayout

PROTECTED_PAGES = {1, 3}


def _is_protected_existing(layout_path: Path, page_num: int) -> bool:
    """Return True if an existing layout should be preserved unless --force is passed."""
    if not layout_path.is_file():
        return False
    if page_num in PROTECTED_PAGES:
        return True
    try:
        data = json.loads(layout_path.read_text(encoding="utf-8"))
        return not bool(data.get("generated", False))
    except (OSError, ValueError):
        return True


def validate_layout_file(layout_path: Path) -> list[str]:
    """Validate normalized [0..1] bounds and RTL per-line ordering for a page JSON."""
    errors: list[str] = []
    layout = PageLayout(layout_path)
    if not layout.verses:
        return [f"{layout_path.name}: no verses found"]

    by_line: dict[int, list[tuple[str, int, list[float]]]] = {}
    for verse in layout.verses:
        vk = str(verse.get("verse_key", ""))
        v_bbox = verse.get("bbox")
        if not v_bbox or len(v_bbox) != 4:
            errors.append(f"{layout_path.name} ({vk}): invalid verse bbox {v_bbox}")
            continue
        x1, y1, x2, y2 = v_bbox
        if not (0.0 <= x1 <= x2 <= 1.0 and 0.0 <= y1 <= y2 <= 1.0):
            errors.append(f"{layout_path.name} ({vk}): verse bbox out of bounds {v_bbox}")

        for w in verse.get("words", []):
            wb = w.get("bbox")
            if not wb or len(wb) != 4:
                errors.append(f"{layout_path.name} ({vk} w{w.get('word_index')}): invalid word bbox {wb}")
                continue
            wx1, wy1, wx2, wy2 = wb
            if not (0.0 <= wx1 <= wx2 <= 1.0 and 0.0 <= wy1 <= wy2 <= 1.0):
                errors.append(f"{layout_path.name} ({vk} w{w.get('word_index')}): word bbox out of bounds {wb}")
            if "line_number" in w:
                by_line.setdefault(int(w["line_number"]), []).append(
                    (vk, int(w["word_index"]), wb)
                )

    for ln, items in by_line.items():
        for idx in range(len(items) - 1):
            vk_a, wi_a, box_a = items[idx]
            vk_b, wi_b, box_b = items[idx + 1]
            # RTL: earlier word sits to the right of later word
            if box_a[0] + 1e-4 < box_b[2] or box_a[2] <= box_b[2]:
                errors.append(
                    f"{layout_path.name} L{ln}: non-RTL order ({vk_a}:{wi_a} {box_a} before {vk_b}:{wi_b} {box_b})"
                )
    return errors


def build_pages(
    pages: list[int],
    output_dir: Path,
    cache_dir: Path,
    version: str = "v2",
    force: bool = False,
    workers: int = 8,
    validate: bool = True,
) -> tuple[int, int, int, list[str]]:
    """Build QCF layouts for the given page numbers; returns (built, skipped, failed, errors)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_client = QuranFoundationClient(cache_dir=cache_dir)
    seed_token = seed_client.get_access_token()
    thread_local = threading.local()

    def _get_thread_client() -> QuranFoundationClient:
        client = getattr(thread_local, "client", None)
        if client is None:
            client = QuranFoundationClient(
                client_id=seed_client.client_id,
                client_secret=seed_client.client_secret,
                env=seed_client.env,
                scopes=seed_client.scopes,
                cache_dir=cache_dir,
            )
            client._access_token = seed_token
            client._token_expires_at = seed_client._token_expires_at
            thread_local.client = client
        return client

    def _process_one(page_num: int) -> tuple[str, int, str | None]:
        out_path = output_dir / f"page_{page_num}.json"
        if not force and _is_protected_existing(out_path, page_num):
            return "skipped", page_num, None

        if out_path.is_file():
            try:
                existing = json.loads(out_path.read_text(encoding="utf-8"))
                if existing.get("layout_source") == f"qcf_{version}" and not force:
                    return "skipped", page_num, None
            except (OSError, ValueError):
                pass

        if force and out_path.is_file():
            bak_path = out_path.with_suffix(".json.bak")
            if not bak_path.exists():
                shutil.copy2(out_path, bak_path)

        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                client = _get_thread_client()
                client.generate_qcf_page_layout(
                    page_number=page_num,
                    output_dir=output_dir,
                    cache_dir=cache_dir,
                    version=version,
                )
                if validate:
                    PageLayout.for_page(page_num, layouts_dir=output_dir)
                    errs = validate_layout_file(out_path)
                    if errs:
                        return "failed", page_num, "; ".join(errs[:3])
                return "built", page_num, None
            except Exception as exc:
                last_exc = exc
                time.sleep(0.5 * (attempt + 1))

        return "failed", page_num, str(last_exc)

    built = 0
    skipped = 0
    failed = 0
    errors: list[str] = []
    total = len(pages)

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        futures = {pool.submit(_process_one, p): p for p in pages}
        done_count = 0
        for fut in as_completed(futures):
            status, pg, err = fut.result()
            done_count += 1
            if status == "built":
                built += 1
            elif status == "skipped":
                skipped += 1
            else:
                failed += 1
                errors.append(f"Page {pg}: {err}")
            if done_count % 50 == 0 or done_count == total:
                print(
                    f"[{done_count}/{total}] built={built} skipped={skipped} failed={failed}",
                    flush=True,
                )

    return built, skipped, failed, errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build normalized QCF Mushaf page layouts (Pages 1–604)."
    )
    parser.add_argument("--all", action="store_true", help="Build all 604 Mushaf pages.")
    parser.add_argument("--pages", type=int, nargs="+", help="Explicit page numbers to build.")
    parser.add_argument("--start", type=int, default=1, help="Range start page (default: 1).")
    parser.add_argument("--end", type=int, default=604, help="Range end page (default: 604).")
    parser.add_argument("--version", choices=["v1", "v2"], default="v2", help="QCF font version.")
    parser.add_argument("--force", action="store_true", help="Overwrite protected pages (creates .bak).")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker threads (default: 8).")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "page_layouts")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "cache")
    parser.add_argument("--no-validate", action="store_true", help="Skip post-build schema validation.")
    args = parser.parse_args()

    if args.pages:
        pages = sorted({p for p in args.pages if 1 <= p <= 604})
    elif args.all:
        pages = list(range(1, 605))
    else:
        lo = max(1, args.start)
        hi = min(604, args.end)
        pages = list(range(lo, hi + 1))

    t0 = time.monotonic()
    built, skipped, failed, errors = build_pages(
        pages=pages,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        version=args.version,
        force=args.force,
        workers=args.workers,
        validate=not args.no_validate,
    )
    elapsed = time.monotonic() - t0
    print(
        f"Done in {elapsed:.1f}s: built={built}, skipped={skipped}, failed={failed}"
    )
    if errors:
        for line in errors[:20]:
            print(f"ERROR: {line}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

