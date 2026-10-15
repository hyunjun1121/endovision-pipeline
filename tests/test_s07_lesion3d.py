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
    umeyama,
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


class TestLegacyStemResolution(unittest.TestCase):
    """구형 keyframes(selected 에 path 미기록 — #46 이전 실행)의 선택 프레임은
    s00 manifest idx→경로로 스텝을 복원해 평가한다(#45 영평가 원인 수정)."""

    def _eval_legacy(self, sel_rows, idx2path):
        import tempfile

        import cv2

        from endovision.stages.s07_lesion3d_eval import _eval_track

        gt = np.tile(np.linspace(40.0, 60.0, 80), (60, 1))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            masks = root / "02_lesion" / "masks" / "vid" / "track"
            masks.mkdir(parents=True)
            mask = np.zeros(gt.shape, np.uint8)
            mask[20:40, 30:50] = 255
            cv2.imwrite(str(masks / "000000.png"), mask)
            depth_dir = root / "eng" / "depth"
            depth_dir.mkdir(parents=True)
            np.save(depth_dir / "000012.npy", gt * 2.0)  # 엔진 스텝 = 원본 파일명 유지
            kf = {"track_id": "vid:track", "selected": sel_rows}
            estats = {"engine": "endo3r"}
            eng = {"000012": (K, np.eye(4))}
            gt_map = {12: depth_dir / "000012.npy"}      # GT 대용(같은 격자·npy)
            run = type("R", (), {"run_dir": root})
            return _eval_track(run, kf, estats, depth_dir, eng, gt_map,
                               None, None, 50, 1000, 500, idx2path)

    def test_legacy_keyframes_resolved_via_manifest(self):
        row = self._eval_legacy([{"frame_id": "f", "idx": 0}],
                                {0: "frames/000012.png"})
        self.assertEqual(row["n_frames_evaluated"], 1)
        self.assertAlmostEqual(row["rmse_lesion_median"], 0.0, places=6)

    def test_unresolvable_stem_reported_as_miss(self):
        row = self._eval_legacy([{"frame_id": "f", "idx": 0}], {})
        self.assertEqual(row["n_frames_evaluated"], 0)
        self.assertTrue(any("미매칭" in m for m in row["misses"]))


class TestDumpPoseIntrinsic(unittest.TestCase):
    """endo3r 어댑터 npz 반출 계약 — #48 실측: 기존 가드(ndim==2 ∧
    shape[1:]==(4,4))는 모순되어 npz 가 한 번도 기록되지 않았다."""

    def _dump_and_load(self, poses, intr, frame_paths):
        import tempfile

        from endovision.adapters.endo3r import _dump_pose_intrinsic
        from endovision.stages.s07_lesion3d_eval import load_engine_pose_intrinsic

        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            _dump_pose_intrinsic({"poses_all": poses, "intrinsic": intr},
                                 out, frame_paths)
            npzs = list(out.glob("engine_pose_intrinsic*.npz"))
            eng = load_engine_pose_intrinsic(out) if npzs else {}
        return npzs, eng

    def test_n44_written_and_roundtrip_sorted_stems(self):
        poses = np.stack([np.eye(4) * (i + 1) for i in range(3)])
        # 입력은 뒤섞인 unpadded 이름 — npz stems 는 파일명 사전순
        npzs, eng = self._dump_and_load(poses, K.copy(),
                                        ["000010.png", "000002.png", "000001.png"])
        self.assertEqual(len(npzs), 1)
        self.assertEqual(set(eng), {"000001", "000002", "000010"})
        np.testing.assert_allclose(eng["000001"][1], np.eye(4))
        np.testing.assert_allclose(eng["000010"][1], np.eye(4) * 3)
        np.testing.assert_allclose(eng["000002"][0], K)

    def test_flat16_and_batch_axis_normalized(self):
        poses = np.stack([np.eye(4), np.eye(4) * 2])
        for variant in (poses.reshape(2, 16), poses[None]):  # (N,16), (1,N,4,4)
            npzs, eng = self._dump_and_load(variant, K.copy(),
                                            ["a.png", "b.png"])
            self.assertEqual(len(npzs), 1, msg=f"shape {variant.shape}")
            self.assertEqual(len(eng), 2)

    def test_extrinsic_34_homogenized(self):
        ext = np.stack([np.eye(4)[:3], np.eye(4)[:3] * 2])   # (N,3,4)
        npzs, eng = self._dump_and_load(ext, K.copy(), ["a.png", "b.png"])
        self.assertEqual(len(npzs), 1)
        np.testing.assert_allclose(eng["b"][1][3], [0, 0, 0, 1])

    def test_length_mismatch_not_written(self):
        poses = np.stack([np.eye(4) for _ in range(3)])
        npzs, eng = self._dump_and_load(poses, K.copy(), ["a.png", "b.png"])
        self.assertEqual(npzs, [])
        self.assertEqual(eng, {})

    def test_loader_intrinsic_shapes(self):
        import tempfile

        from endovision.stages.s07_lesion3d_eval import load_engine_pose_intrinsic

        poses = np.stack([np.eye(4), np.eye(4)])
        stems = np.array(["a", "b"])
        for intr, want in ((K[None], {"a": K, "b": K}),          # (1,3,3) → 공유
                           (np.stack([K, K * 2]),                # (N,3,3) → 프레임별
                            {"a": K, "b": K * 2}),
                           (np.stack([K, K * 2, K * 3]),         # N 불일치 → None
                            {"a": None, "b": None}),
                           (np.eye(4), {"a": None, "b": None})):  # 계약 외 → None
            with tempfile.TemporaryDirectory() as d:
                np.savez(Path(d) / "engine_pose_intrinsic.npz",
                         poses=poses, intrinsic=intr, stems=stems)
                eng = load_engine_pose_intrinsic(Path(d))
            for stem, want_k in want.items():
                got = eng[stem][0]
                if want_k is None:
                    self.assertIsNone(got, msg=f"{stem} intr shape {intr.shape}")
                else:
                    np.testing.assert_allclose(
                        got, want_k, err_msg=f"{stem} intr shape {intr.shape}")


class TestUmeyama(unittest.TestCase):
    """구간 Chamfer 전역 유사정렬 — 알려진 유사변환의 역복원 검증(#49)."""

    def test_exact_similarity_recovered(self):
        rng = np.random.default_rng(7)
        ang = 0.7
        R = np.array([[np.cos(ang), -np.sin(ang), 0.0],
                      [np.sin(ang), np.cos(ang), 0.0],
                      [0.0, 0.0, 1.0]])
        s, t = 3.25, np.array([11.0, -4.0, 2.5])
        src = rng.normal(size=(500, 3)) * 10.0
        dst = s * (src @ R.T) + t
        T = umeyama(src, dst)
        np.testing.assert_allclose(T[:3, :3], s * R, atol=1e-9)
        np.testing.assert_allclose(T[:3, 3], t, atol=1e-8)
        aligned = src @ T[:3, :3].T + T[:3, 3]
        np.testing.assert_allclose(aligned, dst, atol=1e-8)

    def test_translation_only_and_offset_invariance(self):
        rng = np.random.default_rng(11)
        src = rng.normal(size=(200, 3))
        dst = src + np.array([5.0, 0.0, -3.0])
        T = umeyama(src, dst)
        np.testing.assert_allclose(T[:3, :3], np.eye(3), atol=1e-9)
        np.testing.assert_allclose(T[:3, 3], [5.0, 0.0, -3.0], atol=1e-8)
        # 세계원점 이동은 정렬 결과 점군을 바꾸지 않는다(게이지 불변):
        # t2 = t + off − sR·off 이고 정렬된 점군은 공통 오프셋만큼만 이동.
        off = np.array([100.0, -50.0, 20.0])
        T2 = umeyama(src + off, dst + off)
        np.testing.assert_allclose(T2[:3, :3], T[:3, :3], atol=1e-8)
        np.testing.assert_allclose(T2[:3, 3],
                                   T[:3, 3] + off - T[:3, :3] @ off, atol=1e-8)
        aligned1 = src @ T[:3, :3].T + T[:3, 3]
        aligned2 = (src + off) @ T2[:3, :3].T + T2[:3, 3] - off
        np.testing.assert_allclose(aligned2, aligned1, atol=1e-6)

    def test_scale_sign_positive_on_mirrored_dst(self):
        # 반사 변환은 회전+양의 스케일로 최적 근사 — 스케일은 양수 유지.
        rng = np.random.default_rng(3)
        src = rng.normal(size=(300, 3))
        dst = src.copy()
        dst[:, 0] *= -1.0                       # 거울 반사
        T = umeyama(src, dst)
        s = float(np.linalg.norm(T[:3, 0]))
        self.assertGreater(s, 0.0)
        self.assertTrue(np.isfinite(T).all())


class TestIcpAlign(unittest.TestCase):
    """대응점 없는 두 점군의 전역 유사정렬(#50 — 단발 Umeyama 대응점 위반
    크래시 4fbd57a 수정). 같은 곡면의 서로 다른 표본으로 검증한다."""

    def _surface(self, n, rng):
        u = rng.uniform(-1.0, 1.0, n)
        v = rng.uniform(-1.0, 1.0, n)
        return np.stack([u, v, 0.3 * u * u + 0.2 * v], axis=1)

    def test_unpaired_clouds_recovery(self):
        from endovision.stages.s07_lesion3d_eval import icp_align, _apply_pose

        rng = np.random.default_rng(5)
        dst = self._surface(6000, rng)
        src = self._surface(4200, rng)             # 다른 표본 — 크기도 다름
        ang = np.radians(40.0)
        R = np.array([[np.cos(ang), -np.sin(ang), 0.0],
                      [np.sin(ang), np.cos(ang), 0.0],
                      [0.0, 0.0, 1.0]])
        s, t = 3.0, np.array([10.0, -5.0, 2.0])
        src_t = s * (src @ R.T) + t
        T = icp_align(src_t, dst, s0=1.0 / s)
        aligned = _apply_pose(src_t, T)
        c = chamfer(dst, aligned, sample=3000)
        self.assertLess(c["chamfer_symmetric"], 0.1)
        self.assertAlmostEqual(float(np.linalg.norm(T[:3, 0])), 1.0 / s,
                               delta=0.05)

    def test_deterministic_and_seed_scale(self):
        from endovision.stages.s07_lesion3d_eval import icp_align

        rng = np.random.default_rng(9)
        dst = self._surface(3000, rng)
        src = self._surface(2500, rng) * 2.0 + np.array([1.0, 2.0, 3.0])
        T1 = icp_align(src, dst, s0=0.5)
        T2 = icp_align(src, dst, s0=0.5)
        np.testing.assert_array_equal(T1, T2)


class TestVggtDumpPoseIntrinsic(unittest.TestCase):
    """vggt 어댑터 npz 반출 — (S,4,4) extrinsic 수용(#49 b2 무기록 원인)."""

    def test_ext_44_batch_axis_accepted(self):
        import tempfile

        from endovision.adapters.vggt import _dump_pose_intrinsic
        from endovision.stages.s07_lesion3d_eval import load_engine_pose_intrinsic

        ext = np.stack([np.eye(4) * (i + 1) for i in range(3)])
        ext[:, 3, 3] = 1.0                      # 동차 하단 행 유지
        ext = ext[None]                          # (1,S,4,4)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            ok = _dump_pose_intrinsic(
                {"extrinsic": ext, "intrinsics": K[None]},
                out, ["f1.png", "f2.png", "f3.png"],
                name="engine_pose_intrinsic.npz")
            self.assertTrue(ok)
            eng = load_engine_pose_intrinsic(out)
        self.assertEqual(set(eng), {"f1", "f2", "f3"})
        np.testing.assert_allclose(eng["f2"][1], ext[0, 1])
        np.testing.assert_allclose(eng["f1"][0], K)

    def test_missing_keys_not_written(self):
        import tempfile

        from endovision.adapters.vggt import _dump_pose_intrinsic

        with tempfile.TemporaryDirectory() as d:
            ok = _dump_pose_intrinsic({"depth": np.zeros((1, 2, 4, 4, 1))},
                                      Path(d), ["f1.png", "f2.png"],
                                      name="engine_pose_intrinsic.npz")
            self.assertFalse(ok)
            self.assertEqual(list(Path(d).glob("*.npz")), [])

    def test_failure_writes_npzerr_diagnostic(self):
        """#50 교훈 — 조용한 False 는 서버 원인 추적이 불가능. npzerr 필수."""
        import tempfile

        from endovision.adapters.vggt import _dump_pose_intrinsic

        with tempfile.TemporaryDirectory() as d:
            ok = _dump_pose_intrinsic({"depth": np.zeros((1, 2, 4, 4, 1))},
                                      Path(d), ["f1.png", "f2.png"],
                                      name="engine_pose_intrinsic.npz")
            self.assertFalse(ok)
            err_f = Path(d) / "engine_pose_intrinsic.npzerr"
            self.assertTrue(err_f.exists())
            self.assertIn("Error", err_f.read_text(encoding="utf-8"))

    def test_shape_mismatch_writes_npzerr(self):
        import tempfile

        from endovision.adapters.vggt import _dump_pose_intrinsic

        ext = np.tile(np.eye(4), (1, 1, 1))          # 프레임 1개 — 요청은 2개
        with tempfile.TemporaryDirectory() as d:
            ok = _dump_pose_intrinsic({"extrinsic": ext,
                                       "intrinsics": np.tile(np.eye(3), (1, 1, 1))},
                                      Path(d), ["f1.png", "f2.png"],
                                      name="engine_pose_intrinsic.npz")
            self.assertFalse(ok)
            self.assertIn("모양 계약 위반",
                          (Path(d) / "engine_pose_intrinsic.npzerr")
                          .read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
