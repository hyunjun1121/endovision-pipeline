"""PolypGen 재배치 계약(79 E3②) — frames/·masks/ 하위 배치 manifest·프롬프트.

79_p3r_e3_polypgen 이 data/polypgen_run/<시퀀스>/frames/*.jpg +
masks/<스템>.png 로 재배치한다(원본 마스크 <스템>_mask.jpg → 프레임 크기
정규화 PNG). build_video_entry 는 frames/ 를 스캔해 frames_dir 로 기록하고
path 는 시퀀스 루트로 유지한다(GT 원천·E3② 분석기 기준). 직접 배치
데이터셋(realcolon 등)은 frames_dir 미기록 — 4차 실행 교훈(s00 프레임 0개).
scan_mask_boxes: non-zero 외곽 박스 정규화·빈 마스크 스킵·갭 세그 분리.
"""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from endovision.datasets.manifest import build_video_entry, scan_mask_boxes

W, H = 40, 30
CFG = {"lesion": {"prompt_interval": 5, "gt_gap_tolerance": 3},
       "paths": {"data_root": "/tmp"}}


def _mask(rect: tuple[int, int, int, int] | None) -> np.ndarray:
    m = np.zeros((H, W), dtype=np.uint8)
    if rect:
        x1, y1, x2, y2 = rect
        m[y1:y2 + 1, x1:x2 + 1] = 255
    return m


def _layout(td) -> Path:
    """frames 0..5 · 마스크 0,1(박스)·2(빈)·5(박스)·orphan(정합 없음)."""
    seq = Path(td) / "polypgen_run" / "seq1"
    (seq / "frames").mkdir(parents=True)
    (seq / "masks").mkdir()
    for i in range(6):
        (seq / "frames" / f"pg_{i}.jpg").write_bytes(b"jpeg-bytes")
    boxes = {0: (4, 6, 20, 15), 1: (4, 6, 20, 15), 2: None, 5: (8, 9, 21, 16)}
    for i, rect in boxes.items():
        cv2.imwrite(str(seq / "masks" / f"pg_{i}.png"), _mask(rect))
    (seq / "masks" / "orphan.png").write_bytes(b"")  # 정합 없는 스템 — 무시
    return seq


class TestScanMaskBoxes(unittest.TestCase):
    def test_boxes_segments_and_skips(self):
        """non-zero 박스 정규화·빈 마스크/정합 없음 스킵·갭>3 세그 분리."""
        with TemporaryDirectory() as td:
            seq = _layout(td)
            frames = [f"pg_{i}.jpg" for i in range(6)]
            prompts = scan_mask_boxes(seq, CFG, frames)
            self.assertEqual([p["frame_idx"] for p in prompts], [0, 5])
            self.assertEqual(
                prompts[0]["box"],
                [round(v, 6) for v in (4 / W, 6 / H, 20 / W, 15 / H)])
            self.assertEqual(
                prompts[1]["box"],
                [round(v, 6) for v in (8 / W, 9 / H, 21 / W, 16 / H)])
            for p in prompts:
                self.assertEqual(p["source"], "mask_boxes")
                self.assertEqual(p["gt_lesion"], "pg-seq1")
            self.assertEqual({p["object"] for p in prompts},
                             {"pg-seq1#0", "pg-seq1#1"})

    def test_no_valid_mask_raises(self):
        with TemporaryDirectory() as td:
            seq = Path(td) / "seq9"
            (seq / "frames").mkdir(parents=True)
            (seq / "frames" / "a.jpg").write_bytes(b"j")
            with self.assertRaises(ValueError):
                scan_mask_boxes(seq, CFG, ["a.jpg"])


class TestBuildVideoEntryPolypgen(unittest.TestCase):
    def test_frames_dir_contract(self):
        """frames/ 스캔 + frames_dir 기록 + path 시퀀스 루트 유지."""
        with TemporaryDirectory() as td:
            seq = _layout(td)
            cfg = dict(CFG)
            cfg["paths"]["data_root"] = str(Path(td) / "polypgen_run")
            video = {"video_id": "pg-test", "dataset": "polypgen",
                     "role": "t2", "path": str(seq),
                     "prompt_source": "mask_boxes"}
            entry = build_video_entry(cfg, video)
            self.assertEqual(entry["n_frames"], 6)
            self.assertEqual(Path(entry["frames_dir"]),
                             seq / "frames")
            self.assertEqual(Path(entry["path"]), seq)
            self.assertEqual([p["frame_idx"] for p in entry["prompts"]],
                             [0, 5])
            self.assertIn("CC BY 4.0", entry["license"])

    def test_direct_layout_omits_frames_dir(self):
        """프레임 직접 배치(기존 데이터셋)는 frames_dir 미기록 — 회귀 가드."""
        with TemporaryDirectory() as td:
            vid = Path(td) / "synthetic" / "s1"
            vid.mkdir(parents=True)
            (vid / "a.png").write_bytes(b"p")
            (vid / "b.png").write_bytes(b"p")
            cfg = dict(CFG)
            cfg["paths"]["data_root"] = str(Path(td) / "synthetic")
            video = {"video_id": "sy-1", "dataset": "synthetic",
                     "path": str(vid), "prompt_source": "none"}
            entry = build_video_entry(cfg, video)
            self.assertEqual(entry["n_frames"], 2)
            self.assertNotIn("frames_dir", entry)


if __name__ == "__main__":
    unittest.main()
