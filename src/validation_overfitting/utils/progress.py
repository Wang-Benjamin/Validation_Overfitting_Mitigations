"""One-line progress messages for long runs, written to stderr as they happen."""

from __future__ import annotations

import sys
import time


def progress(message: str) -> None:
    """Print ``[YYYY-mm-dd HH:MM:SS] message`` and flush, so ``tail -f`` shows it at once."""

    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", file=sys.stderr, flush=True)
