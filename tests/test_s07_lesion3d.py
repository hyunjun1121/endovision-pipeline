"""s07 병변 구간 3D 평가 단위 테스트 — 지표 함수의 기하학적 정확성 보장.

합성 depth·K·pose 로 알려진 답을 검증한다(엔진·GT 파일 불필요).
"""

import sys
import unittest
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from endovision.stages.s07_lesion3d_eval import (  # noqa: E402
    chamfer,
    eval_frame_lesion_rmse,
    load_poses,
    pixel_points,
    relative_rot_error,
)


K = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]])


class TestPixelPoints(unittest.TestCase):
    def test_center_pixel_on_unit_depth(self):
        d = np.full((80, 100), 2.0)          # 균일 깊이 2
        mask = np.zeros_like(d, dtype=bool)
        mask[40, 50] = True                   # 주점(cx=50, cy=40)
        pts = pixel_points(d, K, mask)
        self.assertEqual(pts.shape, (1, 3))
        np.testing.assert_allclose(pts[0], [0.0, 0.0, 2.0])

    def test_known_offset_pixel(self):
        d = np.full((80, 100), 1.0)
        mask = np.zeros_like(d, dtype=bool)
        mask[30, 60] = True                   # u−cx=10, v−cy=−10, fx=fy=100
        pts = pixel_points(d, K, mask)
        np.testing.assert_allclose(pts[0], [0.1, -0.1, 1.0])


class TestFrameLesionRmse(unittest.TestCase):
    def _grid(self):
        h, w = 60, 80
        # 마스크 안 깊이 변화(경사) — 상수 깊이면 상수 편향이 스케일에 완전
        # 흡수되어 RMSE=0 이 되므로(up-to-scale 평가의 공지 한계), 변화를 둔다.
        gt = np.tile(np.linspace(40.0, 60.0, w), (h, 1))
        gt[:, :10] = 0.0                      # 일부 무효(0)
        mask = np.zeros((h, w), dtype=bool)
        mask[20:40, 30:50] = True
        return gt, mask

    def test_identical_depths_zero_rmse_and_scale_one(self):
        gt, mask = self._grid()
        r = eval_frame_lesion_rmse(gt.copy(), gt.copy(), mask, K, min_px=50)
        self.assertAlmostEqual(r["scale"], 1.0, places=6)
        self.assertAlmostEqual(r["rmse"], 0.0, places=6)

    def test_constant_scale_recovered_exactly(self):
        gt, mask = self._grid()
        pred = gt * 4.0                        # up-to-scale 1/4
        r = eval_frame_lesion_rmse(pred, gt, mask, K, min_px=50)
        # scale 은 pred 에 곱하는 값(s06 과 동일 규약) — 1/4 배 깊이 → 4
        self.assertAlmostEqual(r["scale"], 0.25, places=6)
        self.assertAlmostEqual(r["rmse"], 0.0, places=6)

    def test_known_noise_rmse(self):
        gt, mask = self._grid()
        pred = gt.copy()
        pred[mask] += 1.0                      # 마스크 안 +1mm 편향
        r = eval_frame_lesion_rmse(pred, gt, mask, K, min_px=50)
        # 경사 깊이에서는 편향이 스케일로 완전 흡수되지 않는다
        self.assertGreater(r["rmse"], 0.0)
        self.assertLess(r["rmse"], 1.0)

    def test_too_few_lesion_px_returns_none(self):
        gt, mask = self._grid()
        mask[:] = False
        mask[0, 0] = True
        self.assertIsNone(eval_frame_lesion_rmse(gt.copy(), gt.copy(), mask, K, min_px=50))


class TestChamfer(unittest.TestCase):
    def test_shifted_lattice_clouds(self):
        # 격자 점군(간격 5)을 반 칸(2.5) 이동 — 모든 점의 최근접이 정확히
        # 2.5 떨어진 대응점. 한 칸 이동이면 점들이 겹쳐 경계 열만 남는다.
        ax = np.arange(0, 10, dtype=float) * 5.0
        grid = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), axis=-1).reshape(-1, 3)
        c = chamfer(grid, grid + np.array([2.5, 0.0, 0.0]), sample=1000)
        self.assertAlmostEqual(c["chamfer_symmetric"], 2.5, places=6)

    def test_identical_clouds_zero(self):
        pts = np.random.default_rng(2).normal(size=(200, 3))
        c = chamfer(pts, pts.copy(), sample=200)
        self.assertAlmostEqual(c["chamfer_symmetric"], 0.0, places=6)


class TestPoses(unittest.TestCase):
    def test_flat_16_per_line(self):
        import tempfile

        t = np.eye(4)
        t[:3, 3] = [1, 2, 3]
        lines = "\n".join(" ".join(f"{v}" for v in t.reshape(-1)) for _ in range(3))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "pose.txt"
            p.write_text(lines, encoding="utf-8")
            poses = load_poses(p)
        self.assertEqual(len(poses), 3)
        np.testing.assert_allclose(poses[0][:3, 3], [1, 2, 3])

    def test_4x4_block_format(self):
        import tempfile

        mats = [np.eye(4) * (i + 1) for i in range(2)]
        lines = "\n".join(" ".join(f"{v}" for v in m[r]) for m in mats for r in range(4))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "pose.txt"
            p.write_text("# comment\n" + lines, encoding="utf-8")
            poses = load_poses(p)
        self.assertEqual(len(poses), 2)
        np.testing.assert_allclose(poses[1], np.eye(4) * 2)

    def test_garbage_returns_none(self):
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "pose.txt"
            p.write_text("1 2 3\n4 5 6\n", encoding="utf-8")
            self.assertIsNone(load_poses(p))


class TestRelativeRotError(unittest.TestCase):
    def test_known_90deg(self):
        a = np.eye(4)
        b = np.eye(4)
        theta = np.pi / 2
        b[:3, :3] = [[np.cos(theta), -np.sin(theta), 0],
                     [np.sin(theta), np.cos(theta), 0], [0, 0, 1]]
        self.assertAlmostEqual(relative_rot_error(a, b, a, a), 90.0, places=4)
        self.assertAlmostEqual(relative_rot_error(a, b, a, b), 0.0, places=4)


if __name__ == "__main__":
    unittest.main()
