"""registry 단위 테스트 — JSONL 왕복·스키마 검증."""

import sys
import tempfile
import unittest
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from endovision import registry  # noqa: E402


class TestJsonl(unittest.TestCase):
    def test_write_read_append_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a" / "rows.jsonl"
            rows = [{"frame_id": "v:000001", "video_id": "v", "idx": 1, "path": "x"}]
            self.assertEqual(registry.write_jsonl(p, rows), 1)
            self.assertEqual(registry.read_jsonl(p), rows)
            registry.append_jsonl(p, {"frame_id": "v:000002", "video_id": "v", "idx": 2, "path": "y"})
            self.assertEqual(len(registry.read_jsonl(p)), 2)
            self.assertEqual(registry.read_jsonl(Path(td) / "none.jsonl"), [])


class TestValidate(unittest.TestCase):
    def test_missing_keys_reported(self):
        rows = [{"frame_id": "a", "video_id": "v"}]  # idx, path 누락
        errs = registry.validate("frames", rows)
        self.assertEqual(len(errs), 1)
        self.assertIn("idx", errs[0])

    def test_valid_rows_pass(self):
        rows = [{"frame_id": "a", "video_id": "v", "idx": 0, "path": "p"}]
        self.assertEqual(registry.validate("frames", rows), [])

    def test_unknown_kind(self):
        self.assertTrue(registry.validate("nope", []))


if __name__ == "__main__":
    unittest.main()
