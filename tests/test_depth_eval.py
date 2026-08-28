"""s06_depth_eval 단위 테스트 — 스모크 5차(#14) 정량 로직 이식 검증.

계약 대상: _frame_num 매칭, _eval_pair 스케일 정렬 지표, GT 로더(tif),
_evaluate_sequence 엔드투엔드(가짜 어댑터 출력 → per_frame).
실제 엔진·GPU 불필요 — 어댑터 출력물만 합성.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

import numpy as np  # noqa: E402
import tifffile  # noqa: E402

from endovision.stages import s06_depth_eval as de  # noqa: E402


class TestFrameNum(unittest.TestCase):
    def test_leading_digits(self):
        self.assertEqual(de._frame_num("0000_color.png"), 0)
        self.assertEqual(de._frame_num("0296_color.npy"), 296)

    def test_non_numeric_head_is_unmatched(self):
        # v1 파일명(예: cecum_t1_a...)은 선두 숫자 없음 → None — 스모크 규칙과 동일
        self.assertIsNone(de._frame_num("cecum_t1_a0012_color.png"))


class TestEvalPair(unittest.TestCase):
    def test_perfect_up_to_scale(self):
        gt = np.full((8, 8), 100.0)
        pred = gt / 2.5
        m = de._eval_pair(pred, gt, min_valid_px=10)
        self.assertAlmostEqual(m["scale"], 2.5)
        self.assertAlmostEqual(m["absrel"], 0.0, places=6)
        self.assertAlmostEqual(m["rmse"], 0.0, places=6)
        self.assertAlmostEqual(m["d1"], 1.0, places=6)

    def test_single_outlier_hand_computed(self):
        # 균일 GT=100, pred=2 (한 화소만 4). scale=중앙값 정렬 → 50.
        # 그 화소 e=200: AbsRel=1/16, RMSE=√(100²/16)=25, δ1=15/16.
        gt = np.full((4, 4), 100.0)
        pred = np.full((4, 4), 2.0)
        pred[0, 0] = 4.0
        m = de._eval_pair(pred, gt, min_valid_px=10)
        self.assertAlmostEqual(m["scale"], 50.0)
        self.assertAlmostEqual(m["absrel"], 1 / 16)
        self.assertAlmostEqual(m["rmse"], 25.0)
        self.assertAlmostEqual(m["d1"], 15 / 16)

    def test_resize_and_zero_mask(self):
        # GT(8×8, 절반 0) → pred(4×4) 로 리사이즈 후 0 마스크 제외.
        gt = np.full((8, 8), 80.0)
        gt[:4] = 0.0
        pred = np.full((4, 4), 1.0)
        m = de._eval_pair(pred, gt, min_valid_px=4)
        self.assertIsNotNone(m)
        self.assertLessEqual(m["n_valid_px"], 4 * 4)
        self.assertAlmostEqual(m["absrel"], 0.0, places=6)

    def test_too_few_valid_pixels_returns_none(self):
        gt = np.zeros((4, 4))
        self.assertIsNone(de._eval_pair(np.ones((4, 4)), gt, min_valid_px=100))


class TestEvaluateSequence(unittest.TestCase):
    def test_end_to_end_with_fake_adapter_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seq = root / "seq"
            (seq / "depth").mkdir(parents=True)
            # 프레임 2장(0000, 0005) + GT tif(mm 단위 모사) — GT는 한 장만.
            import cv2

            for name in ("0000_color.png", "0005_color.png"):
                cv2.imwrite(str(seq / name), np.full((6, 6, 3), 128, np.uint8))
            gt = np.full((6, 6), 55.0)
            tifffile.imwrite(str(seq / "depth" / "0000_depth.tif"), gt.astype(np.float32))

            vdir = root / "vid"
            depth_dir = vdir / "_endo3r_out" / "_input" / "depth"
            depth_dir.mkdir(parents=True)
            np.save(depth_dir / "0000_color.npy", gt / 123.0)  # up-to-scale 예측
            np.save(depth_dir / "0005_color.npy", gt / 123.0)  # GT 없음 → 불일치

            rows = de._evaluate_sequence(vdir, seq, [seq / "0000_color.png",
                                                     seq / "0005_color.png"], 10)
            self.assertEqual(len(rows), 1)
            self.assertAlmostEqual(rows[0]["scale"], 123.0, places=3)
            self.assertAlmostEqual(rows[0]["absrel"], 0.0, places=6)
            self.assertTrue((vdir / "match_misses.json").exists())
            self.assertEqual(json.loads(
                (vdir / "match_misses.json").read_text(encoding="utf-8"))["unmatched"],
                ["0005_color.png"])

    def test_stats_depth_dir_override(self):
        # 어댑터가 stats["depth_dir"] 을 보고하면 해당 경로 우선(VGGT #17 —
        # <out>/_vggt_out/depth). 레거시 endo3r 경로가 없어도 평가된다.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seq = root / "seq"
            (seq / "depth").mkdir(parents=True)
            import cv2

            cv2.imwrite(str(seq / "0000_color.png"), np.full((6, 6, 3), 128, np.uint8))
            gt = np.full((6, 6), 55.0)
            tifffile.imwrite(str(seq / "depth" / "0000_depth.tif"), gt.astype(np.float32))
            custom = root / "custom_depth"
            custom.mkdir()
            np.save(custom / "0000_color.npy", gt / 123.0)

            rows = de._evaluate_sequence(root / "vid", seq, [seq / "0000_color.png"],
                                         10, stats={"depth_dir": str(custom)})
            self.assertEqual(len(rows), 1)
            self.assertAlmostEqual(rows[0]["scale"], 123.0, places=3)
            self.assertFalse((root / "vid" / "match_misses.json").exists())

    def test_gt_loader_tif_and_npy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            g = np.full((4, 4), 42.0, np.float32)
            tifffile.imwrite(str(root / "a.tif"), g)
            np.save(root / "b.npy", g)
            self.assertAlmostEqual(float(de._load_gt_depth(root / "a.tif")[0, 0]), 42.0)
            self.assertAlmostEqual(float(de._load_gt_depth(root / "b.npy")[0, 0]), 42.0)


if __name__ == "__main__":
    unittest.main()
