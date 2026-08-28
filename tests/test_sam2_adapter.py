"""sam2 어댑터 — JPEG 캐시 재구성 계약(라이브 propagate 입력 정규화)·mock 다중 객체."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from endovision.adapters.sam2 import SAM2_JPEG_EXT, _build_jpeg_cache, mock_propagate


def _img(seed: int = 0) -> np.ndarray:
    """부드러운 그라디언트+도형 — JPEG q95 근사 무손실(노이즈는 유손실 검사에 부적합)."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 255, 48, dtype=np.float32)
    img = np.tile(x, (32, 1))
    img = np.stack([img, img * 0.6, img * 0.3], axis=-1)
    cv2.circle(img, (24 + seed * 4, 16), 6, (200, 60, 60), -1)
    return np.clip(img + rng.normal(0, 1.5, img.shape), 0, 255).astype(np.uint8)


class TestBuildJpegCache(unittest.TestCase):
    def test_png_dataset_names_reencoded_to_pure_numeric_jpg(self):
        """0000_color.png 식 데이터셋명 → 프레임 리스트 순서의 frame_%06d.jpg 캐시."""
        with TemporaryDirectory() as td:
            src = Path(td) / "src"
            cache = Path(td) / "masks" / "vid" / "_jpeg_in" / "w000000"
            src.mkdir(parents=True)
            for i in range(5):
                cv2.imwrite(str(src / f"{i:04d}_color.png"), _img(i))
            out = _build_jpeg_cache(sorted(src.glob("*.png")), cache, {})
            self.assertEqual(out, cache)
            names = sorted(p.name for p in cache.glob("*.jpg"))
            self.assertEqual(names, [f"{i:06d}.jpg" for i in range(5)])
            # 정렬 후 첫 프레임 대응 확인(JPEG 유손실 — 평균 오차 허용)
            first = cv2.imread(str(src / "0000_color.png")).astype(int)
            cached = cv2.imread(str(cache / "000000.jpg")).astype(int)
            self.assertLess(np.abs(first - cached).mean(), 10.0)

    def test_jpeg_input_hardlinked_bit_identical(self):
        """JPEG 입력은 재인코딩 없이 하드링크 — 비트 동일(추적 결과 재현성)."""
        with TemporaryDirectory() as td:
            src = Path(td) / "src"
            cache = Path(td) / "out" / "_jpeg_in" / "w000000"
            src.mkdir(parents=True)
            paths = []
            for i in range(3):
                p = src / f"001-004_{100 + i}.jpg"  # REAL-Colon 원본명 — 비숫자 스템
                cv2.imwrite(str(p), _img(i))
                paths.append(p)
            _build_jpeg_cache(paths, cache, {})
            for i, p in enumerate(paths):
                self.assertEqual((cache / f"{i:06d}.jpg").read_bytes(), p.read_bytes())

    def test_idempotent_cache_reuse(self):
        """캐시 재호출은 파일 수가 같으면 재작성하지 않는다(mtime 불변)."""
        with TemporaryDirectory() as td:
            src = Path(td) / "src"
            cache = Path(td) / "out" / "_jpeg_in" / "w000000"
            src.mkdir(parents=True)
            paths = [src / "a.png", src / "b.png"]
            for i, p in enumerate(paths):
                cv2.imwrite(str(p), _img(i))
            _build_jpeg_cache(paths, cache, {})
            mtime = (cache / "000000.jpg").stat().st_mtime_ns
            _build_jpeg_cache(paths, cache, {})
            self.assertEqual((cache / "000000.jpg").stat().st_mtime_ns, mtime)

    def test_empty_window_raises(self):
        with TemporaryDirectory() as td:
            cache = Path(td) / "out"
            with self.assertRaises(RuntimeError):
                _build_jpeg_cache([], cache, {})

    def test_jpeg_ext_set_is_upstream_contract(self):
        """상류 load_video_frames 허용 확장과 정확히 일치(대소문자 4종)."""
        self.assertEqual(SAM2_JPEG_EXT, {".jpg", ".jpeg", ".JPG", ".JPEG"})


class TestMockPropagateObjects(unittest.TestCase):
    """관찰-세그먼트 객체 분리 — 실경로 propagate 의 그룹 규칙과 동일하게."""

    def _frames(self, td: str, n: int = 40) -> list[Path]:
        src = Path(td) / "src"
        src.mkdir(parents=True)
        paths = []
        for i in range(n):
            p = src / f"{i:06d}.png"
            cv2.imwrite(str(p), _img(i % 5))
            paths.append(p)
        return paths

    def test_object_keys_split_tracks_independent_of_gap(self):
        """서로 다른 object 는 인접 프레임이어도 별도 track."""
        with TemporaryDirectory() as td:
            paths = self._frames(td)
            prompts = [
                {"frame_idx": 5, "box": [0.1, 0.1, 0.3, 0.3], "object": "vid_1#0", "gt_lesion": "vid_1"},
                {"frame_idx": 6, "box": [0.6, 0.6, 0.8, 0.8], "object": "vid_2#0", "gt_lesion": "vid_2"},
            ]
            tracks = mock_propagate(paths, prompts, Path(td) / "masks", track_gap=15)
            self.assertEqual(len(tracks), 2)
            self.assertEqual({t["object"] for t in tracks}, {"vid_1#0", "vid_2#0"})
            by_obj = {t["object"]: t for t in tracks}
            self.assertEqual(by_obj["vid_1#0"]["gt_lesion"], "vid_1")
            # 각 track의 마스크 프레임은 자기 세그먼트+linger 에만 존재
            idxs1 = {f["idx"] for f in by_obj["vid_1#0"]["frames"]}
            self.assertIn(5, idxs1)
            self.assertNotIn(6 + 7, idxs1)  # 다른 객체 linger 범위와 무관

    def test_same_object_gap_splits_and_no_object_legacy(self):
        """같은 object 내 간격 분할 + object 없는 레거시 프롬프트는 단일 묶음(기존 t1/mock 규약)."""
        with TemporaryDirectory() as td:
            paths = self._frames(td)
            prompts = [
                {"frame_idx": 5, "box": [0.1, 0.1, 0.3, 0.3]},
                {"frame_idx": 30, "box": [0.1, 0.1, 0.3, 0.3]},
            ]
            tracks = mock_propagate(paths, prompts, Path(td) / "masks", track_gap=15)
            self.assertEqual(len(tracks), 2)  # 갭 25 > 15 → 분리(기존 동작 보존)
            self.assertNotIn("object", tracks[0])

            prompts2 = [
                {"frame_idx": 5, "box": [0.1, 0.1, 0.3, 0.3], "object": "L#0", "gt_lesion": "L"},
                {"frame_idx": 30, "box": [0.1, 0.1, 0.3, 0.3], "object": "L#1", "gt_lesion": "L"},
            ]
            tracks2 = mock_propagate(paths, prompts2, Path(td) / "masks2", track_gap=15)
            self.assertEqual(len(tracks2), 2)
            self.assertEqual([t["object"] for t in tracks2], ["L#0", "L#1"])
            self.assertTrue(all(t["gt_lesion"] == "L" for t in tracks2))


if __name__ == "__main__":
    unittest.main()
