"""Endo3R 어댑터 청크 구성 단위 테스트 — 종료 청크 1프레임 병합(#57 확증).

57 프로브 실측(server/out/57_b0_crash_probe): chunk=24 에서 종료 청크
1프레임(n mod 24 == 1) → 포크 forward preds=None 크래시 4/4
(realcolon-t-004-014:track_0022 n=49 · t-003-013:track_0075 n=73 ·
t-001-007:track_0010 n=121 · t-001-006:track_0024 n=289), 종료청크
2·3프레임 완료 17유닛 — 2프레임 이상이면 안전. 병합 로직은 externals
무수정 원칙상 어댑터(_build_chunks)가 담당한다.
"""

import sys
import unittest
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from endovision.adapters import endo3r  # noqa: E402


def frames(n):
    return [f"{i:04d}.png" for i in range(n)]


class TestBuildChunks(unittest.TestCase):
    """_build_chunks — #57 크래시 4트랙 n 을 회귀 케이스로 고정."""

    def test_49_crash_track_merges_to_25(self):
        chunks = endo3r._build_chunks(frames(49), 24)
        self.assertEqual([len(c) for c in chunks], [24, 25])

    def test_73_crash_track_merges_to_25(self):
        chunks = endo3r._build_chunks(frames(73), 24)
        self.assertEqual([len(c) for c in chunks], [24, 24, 25])

    def test_121_crash_track_merges_to_25(self):
        chunks = endo3r._build_chunks(frames(121), 24)
        self.assertEqual([len(c) for c in chunks], [24] * 4 + [25])

    def test_289_crash_track_merges_to_25(self):
        chunks = endo3r._build_chunks(frames(289), 24)
        self.assertEqual([len(c) for c in chunks], [24] * 11 + [25])

    def test_order_preserved_after_merge(self):
        chunks = endo3r._build_chunks(frames(49), 24)
        flat = [p for c in chunks for p in c]
        self.assertEqual(flat, frames(49))

    def test_final_2_or_more_unchanged(self):
        # 종료청크 2·3 완료 17유닛 — 병합 개입 없음
        self.assertEqual([len(c) for c in endo3r._build_chunks(frames(50), 24)],
                         [24, 24, 2])
        self.assertEqual([len(c) for c in endo3r._build_chunks(frames(75), 24)],
                         [24, 24, 24, 3])

    def test_exact_multiple_unchanged(self):
        self.assertEqual([len(c) for c in endo3r._build_chunks(frames(48), 24)],
                         [24, 24])

    def test_single_chunk_unchanged(self):
        # s03 가드(len(selected)<2)와 run_real 진입 조건(len>chunk)상
        # 1프레임 단일 청크는 여기에 도달하지 않는다 — 24 는 안전(루프 23회).
        self.assertEqual([len(c) for c in endo3r._build_chunks(frames(24), 24)],
                         [24])

    def test_rejects_chunk_below_2(self):
        with self.assertRaises(ValueError):
            endo3r._build_chunks(frames(5), 1)

    def test_other_chunk_sizes(self):
        # default.yaml chunk=60 — 121 → [60, 60, 1] → [60, 61]
        self.assertEqual([len(c) for c in endo3r._build_chunks(frames(121), 60)],
                         [60, 61])


if __name__ == "__main__":
    unittest.main()
