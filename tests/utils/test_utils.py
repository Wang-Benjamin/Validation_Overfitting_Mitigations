"""Atomic and immutable artifact writes, JSONL reading, stable hashes and slugs."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from validation_overfitting.utils.hashing import _file_slug, _safe_token, _slug, _stable_hash
from validation_overfitting.utils.io import _atomic_write, _load_jsonl, _save_immutable_bytes, _save_immutable_json


class IoTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_immutable_write_accepts_identical_bytes_and_refuses_changes(self):
        path = self.root / "nested" / "config.json"
        _save_immutable_json(path, {"b": 1, "a": 2})
        self.assertEqual(path.read_bytes(), b'{"a": 2, "b": 1}\n')
        _save_immutable_json(path, {"a": 2, "b": 1})
        with self.assertRaisesRegex(ValueError, "Existing artifact differs"):
            _save_immutable_bytes(path, b"other")

    def test_atomic_write_replaces_and_leaves_no_temporary_files(self):
        path = self.root / "history.jsonl"
        _atomic_write(path, b'{"record_type": "baseline"}\n')
        _atomic_write(path, b'{"record_type": "baseline"}\n\n{"record_type": "epoch"}\n')
        self.assertEqual([p.name for p in self.root.iterdir()], ["history.jsonl"])
        self.assertEqual([r["record_type"] for r in _load_jsonl(path)], ["baseline", "epoch"])
        self.assertEqual(_load_jsonl(self.root / "missing.jsonl"), [])

    def test_jsonl_rejects_invalid_lines(self):
        path = self.root / "bad.jsonl"
        path.write_text('{"ok": 1}\n[1, 2]\n')
        with self.assertRaisesRegex(ValueError, "Expected an object"):
            _load_jsonl(path)
        path.write_text("{not json}\n")
        with self.assertRaisesRegex(ValueError, "Invalid JSON"):
            _load_jsonl(path)


class HashingTests(unittest.TestCase):
    def test_stable_hash_ignores_key_order(self):
        self.assertEqual(_stable_hash({"a": 1, "b": [1, 2]}), _stable_hash({"b": [1, 2], "a": 1}))
        self.assertNotEqual(_stable_hash({"a": 1}), _stable_hash({"a": 2}))

    def test_tokens_and_slugs(self):
        self.assertEqual(_safe_token("epoch_001"), "epoch_001")
        with self.assertRaisesRegex(ValueError, "Unsafe artifact identifier"):
            _safe_token("../x")
        self.assertRegex(_slug("openai/Qwen/Qwen3-4B"), r"^openai_Qwen_Qwen3-4B_[0-9a-f]{8}$")
        self.assertRegex(_file_slug("a b"), r"^a_b_[0-9a-f]{8}$")
        self.assertNotEqual(_slug("a/b"), _slug("a_b"))


if __name__ == "__main__":
    unittest.main()
