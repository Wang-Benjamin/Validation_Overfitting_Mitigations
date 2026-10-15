"""Checkpoint candidate generation separately from validation scoring."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading
from typing import Any

from ..utils.io import _atomic_write, _json_bytes


class ProposalState:
    def __init__(self, path: Path | None, inputs: dict[str, Any], count: int):
        self.path = path
        self.lock = threading.Lock()
        key = hashlib.sha256(_json_bytes(inputs)).hexdigest()
        if path is not None and path.exists():
            self.data = json.loads(path.read_text(encoding="utf-8"))
            if (
                self.data.get("version") != 1 or self.data.get("input_key") != key
                or len(self.data.get("slots", [])) != count
            ):
                raise ValueError(f"Candidate generation checkpoint does not match its inputs: {path}")
        else:
            self.data = {
                "version": 1, "input_key": key, "requested_count": count, "complete": False,
                "slots": [
                    {"slot": index, "status": "pending", "attempt": 1,
                     "focus_offset": 0, "retry_note": "", "candidate": "", "rejections": []}
                    for index in range(count)
                ],
            }

    @property
    def slots(self) -> list[dict[str, Any]]:
        return self.data["slots"]

    def save(self) -> None:
        """Call under lock while workers run; main-thread transitions need no lock."""
        if self.path is not None:
            _atomic_write(self.path, _json_bytes(self.data))

    def generated(self, index: int, text: str, diagnostic: dict | None) -> None:
        with self.lock:
            self.slots[index].update(status="generated", candidate=text, diagnostic=diagnostic)
            self.save()

    def finish(self) -> list[str]:
        if any(slot["status"] not in {"ready", "skipped"} for slot in self.slots):
            raise ValueError("Candidate generation checkpoint contains an unresolved or invalid slot")
        ready_slots = [slot for slot in self.slots if slot["status"] == "ready"]
        for index, slot in enumerate(ready_slots):
            slot["candidate_index"] = index
        ready = [slot["candidate"] for slot in ready_slots]
        self.data.update(complete=True, valid_count=len(ready), skipped_count=len(self.slots) - len(ready))
        self.save()
        return ready
