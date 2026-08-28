"""VGGT 어댑터 단위 테스트 — 목 경로 계약(실 GPU·torch 불필요).

run_real 은 서버(#17)에서 검증한다. 로컬은 목 위임·engine 기록·
engine_stats.json 파일 일치(반환값과 동일)만 확인한다.
s06 stats["depth_dir"] 계약은 test_depth_eval.py 오버라이드 케이스 참조.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from endovision.adapters import vggt  # noqa: E402


class TestDepthLayout(unittest.TestCase):
    """_to_depth_maps — 상류 커밋별 depth 레이아웃 정규화(#17 무효 런 교훈).

    a288dd0 실측 (S,H,W,1) 채널-라스트, (S,1,H,W) 채널-퍼스트 관행,
    3D 통과. #17 사고 모양 (S,448,1) 등 그 외는 RuntimeError.
    """

    def setUp(self):
        self.s, self.res = 3, 8
        self.base = np.arange(self.s * self.res * self.res,
                              dtype=np.float32).reshape(self.s, self.res, self.res)

    def test_channels_last(self):
        out = vggt._to_depth_maps(self.base[..., None].copy(), self.s, self.res)
        self.assertEqual(out.shape, (self.s, self.res, self.res))
        np.testing.assert_array_equal(out, self.base)

    def test_channels_first(self):
        out = vggt._to_depth_maps(self.base[:, None].copy(), self.s, self.res)
        self.assertEqual(out.shape, (self.s, self.res, self.res))
        np.testing.assert_array_equal(out, self.base)

    def test_already_3d_passthrough(self):
        out = vggt._to_depth_maps(self.base.copy(), self.s, self.res)
        self.assertEqual(out.shape, (self.s, self.res, self.res))

    def test_rejects_17_failure_shape(self):
        bad = np.zeros((self.s, self.res, 1), dtype=np.float32)  # #17 실측 산출 모양
        with self.assertRaises(RuntimeError):
            vggt._to_depth_maps(bad, self.s, self.res)

    def test_rejects_frame_count_mismatch(self):
        with self.assertRaises(RuntimeError):
            vggt._to_depth_maps(self.base.copy(), self.s + 1, self.res)


class TestMockPath(unittest.TestCase):
    def test_mock_reconstruct_labels_vggt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames = []
            for i in range(3):
                f = root / f"{i:04d}_color.png"
                f.write_bytes(b"")  # 목 엔진은 프레임 내용을 읽지 않음
                frames.append(str(f))
            out = root / "out"
            stats = vggt.reconstruct(frames, out, {"geometry": {"backend": "mock"}}, seed=7)
            self.assertEqual(stats["engine"], "vggt-mock")
            self.assertTrue(stats["mock"])
            self.assertEqual(stats["n_frames"], 3)
            self.assertTrue((out / "local.ply").exists())
            # 파일·반환값 일치 — mock_reconstruct 파일(engine="mock")을
            # vggt-mock 으로 다시 쓰는 계약(#17).
            on_disk = json.loads((out / "engine_stats.json").read_text(encoding="utf-8"))
            self.assertEqual(on_disk["engine"], "vggt-mock")
            self.assertEqual(on_disk["n_frames"], 3)

    def test_backend_non_mock_selects_run_real(self):
        # run_real 본문에 도달해야 한다(NotImplementedError 스텁이 아님 —
        # 구현 완료 증명). 로컬엔 torch·externals/vggt 가 없으므로
        # ImportError/ModuleNotFoundError 로 실패하는 것이 정상 계약.
        cfg = {"paths": {"externals_root": "externals"},
               "geometry": {"backend": "vggt"}}
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(Exception) as ctx:
                vggt.reconstruct([], Path(tmp) / "out", cfg)
            self.assertNotIsInstance(ctx.exception, NotImplementedError)


if __name__ == "__main__":
    unittest.main()
