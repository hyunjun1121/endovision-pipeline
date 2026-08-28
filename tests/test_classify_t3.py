"""classify_t3 계약 테스트(#36) — PLY 파서·분류 규칙·run 종단.

scripts/ 모듈은 importlib 로 적재(test_pipeline_mock 패턴 계승).
"""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(
        name, CODE_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ct3 = _load_script("classify_t3")


def _write_ply_ascii(path: Path, pts: np.ndarray) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\nend_header\n")
        for p in pts:
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\n")


class TestParsePly(unittest.TestCase):
    def test_ascii(self):
        pts = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "local.ply"
            _write_ply_ascii(p, pts)
            r = ct3.parse_ply(p)
        self.assertEqual(r["n_points"], 3)
        self.assertEqual(r["extent"], [2.0, 2.0, 3.0])
        self.assertEqual(r["max_extent"], 3.0)

    def test_binary_little_endian(self):
        pts = np.array([[0, 0, 0], [2, 0, 0]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "local.ply"
            header = ("ply\nformat binary_little_endian 1.0\n"
                      "element vertex 2\n"
                      "property float x\nproperty float y\nproperty float z\n"
                      "end_header\n").encode("ascii")
            p.write_bytes(header + pts.tobytes())
            r = ct3.parse_ply(p)
        self.assertEqual(r["n_points"], 2)
        self.assertEqual(r["extent"][0], 2.0)

    def test_missing_header(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.ply"
            p.write_bytes(b"not a ply")
            self.assertIsNone(ct3.parse_ply(p))


class TestClassifyTrack(unittest.TestCase):
    RULES = ct3.RULES

    def _quality(self, p10=0.9, spec_p90=0.01):
        return {"sharpness_p10": p10, "specular_p90": spec_p90}

    def _masks(self, zero=0.0, jump=0.1):
        return {"n_frames": 10, "zero_frac": zero, "max_jump_ratio": jump}

    def _ply(self, n=100000):
        return {"n_points": n, "max_extent": 5.0}

    def test_ok(self):
        self.assertEqual(
            ct3.classify_track(self._quality(), self._masks(), self._ply(), self.RULES), [])

    def test_each_flag(self):
        self.assertIn("blur_risk",
                      ct3.classify_track(self._quality(p10=0.05), self._masks(), self._ply(), self.RULES))
        self.assertIn("specular_risk",
                      ct3.classify_track(self._quality(spec_p90=0.5), self._masks(), self._ply(), self.RULES))
        self.assertIn("mask_unstable",
                      ct3.classify_track(self._quality(), self._masks(zero=0.8), self._ply(), self.RULES))
        self.assertIn("mask_unstable",
                      ct3.classify_track(self._quality(), self._masks(jump=3.0), self._ply(), self.RULES))
        self.assertIn("sparse_geometry",
                      ct3.classify_track(self._quality(), self._masks(), self._ply(n=10), self.RULES))
        self.assertIn("sparse_geometry",
                      ct3.classify_track(self._quality(), self._masks(), None, self.RULES))


class TestAnalyzeRunEndToEnd(unittest.TestCase):
    def test_run_dir_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "run-t3"
            # 트랙 레지스트리
            (run / "02_lesion").mkdir(parents=True)
            (run / "02_lesion" / "track_registry.jsonl").write_text(json.dumps({
                "track_id": "v:track_0001", "video_id": "v",
                "frame_start": 0, "frame_end": 3, "gt_lesion": "X",
            }, ensure_ascii=False) + "\n", encoding="utf-8")
            # 프레임 레지스트리(선명도·반사 — 경로는 미사용)
            (run / "00_frames").mkdir()
            rows = [{"frame_id": f"v:{i:06d}", "video_id": "v", "idx": i,
                     "path": f"f{i}.png", "sharpness": 0.8, "specular": 0.02}
                    for i in range(4)]
            (run / "00_frames" / "frame_registry.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8")
            # 안정적 마스크(일정 크기 디스크)
            md = run / "02_lesion" / "masks" / "v" / "track_0001"
            md.mkdir(parents=True)
            for i in range(4):
                img = np.zeros((64, 64), np.uint8)
                cv2.circle(img, (32, 32), 10, 255, -1)
                cv2.imwrite(str(md / f"{i:06d}.png"), img)
            # PLY + efficiency
            g = run / "03_geometry" / "v" / "track_0001"
            g.mkdir(parents=True)
            pts = np.tile([0.5, 0.5, 1.0], (2500, 1)) + np.linspace(0, 1, 2500)[:, None]
            _write_ply_ascii(g / "local.ply", pts)
            (run / "03_geometry").mkdir(exist_ok=True)
            (run / "03_geometry" / "efficiency.jsonl").write_text(json.dumps({
                "track_id": "v:track_0001", "n_selected": 3, "processed_ratio": 0.75,
            }, ensure_ascii=False) + "\n", encoding="utf-8")

            rc = ct3.main(["--run", str(run)])
            self.assertEqual(rc, 0)
            result = json.loads(
                (run / "03_geometry" / "t3_classification.json").read_text(encoding="utf-8"))
            self.assertEqual(result["summary"]["n_tracks"], 1)
            self.assertEqual(result["tracks"][0]["category"], "ok")
            self.assertEqual(result["tracks"][0]["n_keyframes"], 3)
            self.assertEqual(result["tracks"][0]["ply"]["n_points"], 2500)
            md_txt = (run / "03_geometry" / "t3_report.md").read_text(encoding="utf-8")
            self.assertIn("T3 정성 분류", md_txt)


if __name__ == "__main__":
    unittest.main()
