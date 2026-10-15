"""fairness·sunseg 단위 테스트 — #64 SAM 2 입력 공정성 실험의 지표·스캔 계약."""

import sys
import unittest
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from endovision.fairness import (dice, gt_bbox,          # noqa: E402
                                 keyframe_indices, series_metrics)
from endovision.datasets.sunseg import iter_clips              # noqa: E402


class TestDice(unittest.TestCase):
    def test_perfect_and_partial(self):
        gt = np.zeros((8, 8), np.uint8)
        gt[2:5, 2:5] = 1
        self.assertAlmostEqual(dice(gt, gt), 1.0, places=12)
        half = np.zeros_like(gt)
        half[2:5, 2:4] = 1                       # 6px 겹침(gt 9px)
        self.assertAlmostEqual(dice(half, gt), 2 * 6 / (9 + 6), places=6)

    def test_disjoint_and_value_scale(self):
        gt = np.zeros((8, 8), np.uint8); gt[0:2, 0:2] = 1
        other = np.zeros((8, 8), np.uint8); other[6:8, 6:8] = 1
        self.assertEqual(dice(other, gt), 0.0)
        self.assertEqual(dice(other * 255, gt), 0.0)   # 0/255 스케일 동일

    def test_both_empty_is_one_but_excluded_upstream(self):
        self.assertEqual(dice(np.zeros((4, 4)), np.zeros((4, 4))), 1.0)

    def test_gt_bbox(self):
        m = np.zeros((10, 12), np.uint8)
        m[3:7, 5:9] = 255
        self.assertEqual(gt_bbox(m), (5, 3, 8, 6))
        with self.assertRaises(ValueError):
            gt_bbox(np.zeros((4, 4)))


class TestSeriesMetrics(unittest.TestCase):
    def _gt(self, size=8):
        g = np.zeros((size, size), np.uint8)
        g[2:6, 2:6] = 1
        return g

    def test_dropout_counts_missing_and_empty(self):
        gt = self._gt()
        pred = {"a": gt, "b": None, "c": np.zeros((8, 8), np.uint8)}
        gtm = {"a": gt, "b": gt, "c": gt}
        r = series_metrics(pred, gtm, ["a", "b", "c"])
        self.assertEqual(r["n_gt_pos"], 3)
        self.assertAlmostEqual(r["dropout_rate"], 2 / 3, places=12)
        self.assertAlmostEqual(r["mean_dice"], 1 / 3, places=12)

    def test_gt_empty_frames_excluded(self):
        gt = self._gt()
        empty = np.zeros((8, 8), np.uint8)
        r = series_metrics({"a": gt, "e": None}, {"a": gt, "e": empty},
                           ["a", "e"])
        self.assertEqual(r["n_gt_pos"], 1)
        self.assertEqual(r["mean_dice"], 1.0)
        self.assertEqual(r["dropout_rate"], 0.0)

    def test_no_gt_positive(self):
        empty = np.zeros((8, 8), np.uint8)
        r = series_metrics({}, {"a": empty}, ["a"])
        self.assertIsNone(r["mean_dice"])
        self.assertIsNone(r["dropout_rate"])


class TestKeyframeIndices(unittest.TestCase):
    """3차 정정 — keyframe 은 GT 양성 프레임 내 등간격(빈-마스크 프롬프트 방지)."""

    def test_empty_and_single(self):
        self.assertEqual(keyframe_indices([], 40), [])
        self.assertEqual(keyframe_indices([7], 40, 0.0642, 3), [7])

    def test_selection_stays_positive_and_spans(self):
        pos = list(range(1, 80, 2))                 # 홀수 인덱스만 양성(40개)
        sel = keyframe_indices(pos, 80)
        self.assertTrue(set(sel) <= set(pos))       # 전부 양성
        self.assertEqual(sel[0], pos[0])            # 첫 양성
        self.assertEqual(sel[-1], pos[-1])          # 끝 양성
        self.assertGreaterEqual(len(sel), 3)
        self.assertLessEqual(len(sel), max(3, round(0.0642 * 80)) + 1)

    def test_fewer_positives_than_k_returns_all(self):
        pos = [3, 20, 44]
        self.assertEqual(keyframe_indices(pos, 200, 0.0642, 3), pos)

    def test_dense_contiguous_positives(self):
        pos = list(range(10, 50))                   # 연속 양성 40개
        sel = keyframe_indices(pos, 50)
        self.assertTrue(set(sel) <= set(pos))
        self.assertIn(10, sel)
        self.assertIn(49, sel)


class TestSunsegScanner(unittest.TestCase):
    def _make_tree(self, root: Path):
        # 클립1: frames/ + masks/ (스템 일치)
        c1 = root / "TestUnseen" / "clipA"
        (c1 / "frames").mkdir(parents=True)
        (c1 / "masks").mkdir(parents=True)
        for i in (1, 2, 3):
            (c1 / "frames" / f"{i}.png").write_bytes(b"x")
            (c1 / "masks" / f"{i}.png").write_bytes(b"x")
        # 클립2: images/ + GT/ (다른 관용명)
        c2 = root / "clipB"
        (c2 / "images").mkdir(parents=True)
        (c2 / "GT").mkdir(parents=True)
        for i in (10, 11):
            (c2 / "images" / f"frame{i}.jpg").write_bytes(b"x")
            (c2 / "GT" / f"frame{i}.png").write_bytes(b"x")
        # 클립3: SUN-SEG 공식 명칭 Frame/ + GT/ (대문자 — #64 다운로드 레이아웃)
        c3 = root / "TestHard" / "case1_1"
        (c3 / "Frame").mkdir(parents=True)
        (c3 / "GT").mkdir(parents=True)
        for i in (20, 21):
            (c3 / "Frame" / f"case1_1_{i:05d}.jpg").write_bytes(b"x")
            (c3 / "GT" / f"case1_1_{i:05d}.png").write_bytes(b"x")
        # 클립4·5: 컨테이너 레이아웃 Frame/<시퀀스>/* + GT/<시퀀스>/*
        # (MICCAI-VPS VPS-TestSet — 2026-09-07 다중 데이터셋 확장)
        c4 = root / "VPS-TestSet" / "CVC-612-Test"
        for seq in ("seq1", "seq2"):
            (c4 / "Frame" / seq).mkdir(parents=True)
            (c4 / "GT" / seq).mkdir(parents=True)
            for i in (30, 31):
                (c4 / "Frame" / seq / f"{i}.jpg").write_bytes(b"x")
                (c4 / "GT" / seq / f"{i}.png").write_bytes(b"x")
        # 함정: 프레임에만 시퀀스(마스크 짝 없음) — 컨테이너 채택 안 됨
        (c4 / "Frame" / "orphan").mkdir(parents=True)
        (c4 / "Frame" / "orphan" / "99.jpg").write_bytes(b"x")
        # 함정: 마스크 없는 프레임 디렉터리 — 클립 아님
        (root / "plain" / "images").mkdir(parents=True)
        (root / "plain" / "images" / "1.png").write_bytes(b"x")
        # 클립6(네이티브): IVPS-TrainSet/<ds>/Train/<시퀀스>/{Frame,GT}
        # (MICCAI-VPS 실측 트리 — 2026-09-07 2차 판돈)
        c6 = root / "IVPS-TrainSet" / "AUS" / "Train" / "AUS_ShortVD_np_10_0"
        (c6 / "Frame").mkdir(parents=True)
        (c6 / "GT").mkdir(parents=True)
        for i in (40, 41, 42):
            (c6 / "Frame" / f"{i}.jpg").write_bytes(b"x")
            (c6 / "GT" / f"{i}.png").write_bytes(b"x")
        # 함정(서버 실측 크래시): IVPS-TrainSet 자체에도 Frame/+GT/ 가 있고
        # macOS AppleDouble 쓰레기 ._짝이 스템 일치를 통과 — mega-클립 억제 +
        # 도트파일 배제로 막는다. 쓰레기 외 실제 파일 짝도 두어 억제 경로 점검.
        mega = root / "IVPS-TrainSet"
        (mega / "Frame").mkdir(exist_ok=True)
        (mega / "GT").mkdir(exist_ok=True)
        (mega / "Frame" / "._AUS_ShortVD_np_10_0.png").write_bytes(b"x")
        (mega / "GT" / "._AUS_ShortVD_np_10_0.png").write_bytes(b"x")
        (mega / "Frame" / "shallow.png").write_bytes(b"x")
        (mega / "GT" / "shallow.png").write_bytes(b"x")
        # 함정: 네이티브 클립 내부 쓰레기(.DS_Store·._파일) — 스템에서 배제
        (c1 / "frames" / "._1.png").write_bytes(b"x")
        (c1 / "masks" / "._1.png").write_bytes(b"x")
        (c2 / "images" / ".DS_Store").write_bytes(b"x")
        # 함정: __MACOSX 사각 클립 — 디렉터리 자체를 순회에서 배제
        mac = root / "__MACOSX" / "trap" / "Frame"
        mac.mkdir(parents=True)
        (root / "__MACOSX" / "trap" / "GT").mkdir(parents=True)
        (mac / "50.png").write_bytes(b"x")
        (root / "__MACOSX" / "trap" / "GT" / "50.png").write_bytes(b"x")

    def test_scan_finds_clips_with_stem_match(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_tree(root)
            clips = iter_clips(root)
            ids = [c["clip_id"] for c in clips]
            self.assertEqual(ids, [                      # 정렬 + 컨테이너·네이티브 확장
                "IVPS-TrainSet/AUS/Train/AUS_ShortVD_np_10_0",
                "TestHard/case1_1", "TestUnseen/clipA",
                "VPS-TestSet/CVC-612-Test/seq1",
                "VPS-TestSet/CVC-612-Test/seq2", "clipB"])
            by_id = {c["clip_id"]: c for c in clips}
            a = by_id["TestUnseen/clipA"]
            self.assertEqual(len(a["frames"]), 3)        # ._1.png 쓰레기 배제
            self.assertEqual(set(a["mask_by_stem"]), {"1", "2", "3"})
            b = by_id["clipB"]
            self.assertEqual(set(b["mask_by_stem"]), {"frame10", "frame11"})
            c3 = by_id["TestHard/case1_1"]                # SUN-SEG 공식 명칭
            self.assertEqual(len(c3["frames"]), 2)
            self.assertEqual(set(c3["mask_by_stem"]),
                             {"case1_1_00020", "case1_1_00021"})
            s1 = by_id["VPS-TestSet/CVC-612-Test/seq1"]   # 컨테이너 레이아웃
            self.assertEqual(len(s1["frames"]), 2)
            self.assertEqual(set(s1["mask_by_stem"]), {"30", "31"})
            # IVPS-TrainSet mega-클립 억제(deepest-wins)·쓰레기 스템 전면 배제
            self.assertNotIn("IVPS-TrainSet", ids)
            n6 = by_id["IVPS-TrainSet/AUS/Train/AUS_ShortVD_np_10_0"]
            self.assertEqual(set(n6["mask_by_stem"]), {"40", "41", "42"})
            for c in clips:
                for stem in c["mask_by_stem"]:
                    self.assertFalse(stem.startswith("."), c["clip_id"])
                    self.assertNotIn(stem, {"shallow"}, c["clip_id"])

    def test_affix_layout_sequence_data(self):
        """대규모 확장(70 프로브 501af35 실측) — sequenceData/positive/
        seqN/{images_seqN, masks_seqN} + `<stem>_mask` 레이아웃.
        affix_layout=True 에서만 채택(기본 잠금 — data_C* 평면 풀 보호)."""
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "PolypGen" / "PolypGen2021_MultiCenterData_v3" \
                / "PolypGen2021_MultiCenterData_v3"
            pos = root / "sequenceData" / "positive"
            for seq, n in (("seq1", 3), ("seq2", 4)):
                (pos / seq / f"images_{seq}").mkdir(parents=True)
                (pos / seq / f"masks_{seq}").mkdir(parents=True)
                for i in range(n):
                    stem = f"0_endocv2021_positive_{100 + i}"
                    (pos / seq / f"images_{seq}" / f"{stem}.jpg") \
                        .write_bytes(b"x")
                    (pos / seq / f"masks_{seq}" / f"{stem}_mask.jpg") \
                        .write_bytes(b"x")
            # data_C1 평면 풀(센터별 혼합 스틸 — 유사-클립): 루트 분리로
            # 미편입이 계약. affix 모드에서도 이 하위트리를 루트로 쓰지 않는다.
            pool = root / "data_C1"
            (pool / "images_C1").mkdir(parents=True)
            (pool / "masks_C1").mkdir(parents=True)
            for i in range(3):
                (pool / "images_C1" / f"100H00{i}.jpg").write_bytes(b"x")
                (pool / "masks_C1" / f"100H00{i}_mask.jpg").write_bytes(b"x")
            # 정확 스템 우선 계약: exact.png ↔ exact_mask.png 공존 시 전자
            (pos / "seq1" / "images_seq1" / "exact.jpg").write_bytes(b"x")
            (pos / "seq1" / "masks_seq1" / "exact.png").write_bytes(b"x")
            (pos / "seq1" / "masks_seq1" / "exact_mask.png").write_bytes(b"x")

            clips = iter_clips(pos, affix_layout=True)
            self.assertEqual([c["clip_id"] for c in clips], ["seq1", "seq2"])
            by = {c["clip_id"]: c for c in clips}
            self.assertTrue(
                {f"0_endocv2021_positive_{100 + i}" for i in range(4)}
                <= set(by["seq2"]["mask_by_stem"]))   # 접미사 제거 별칭 포함
            mbs = by["seq1"]["mask_by_stem"]
            self.assertEqual(mbs["exact"].name, "exact.png")
            self.assertEqual(mbs["exact_mask"].name, "exact_mask.png")

            # 기본 모드 잠금 — 기존 데이터셋 스캔 불변(평면 풀·seqN 미채택)
            self.assertEqual(iter_clips(pos), [])
            self.assertEqual(iter_clips(root.parent.parent), [])

    def test_missing_root_and_no_clips(self):
        self.assertEqual(iter_clips("C:/__no_such_root__"), [])
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "empty").mkdir()
            self.assertEqual(iter_clips(td), [])


if __name__ == "__main__":
    unittest.main()
