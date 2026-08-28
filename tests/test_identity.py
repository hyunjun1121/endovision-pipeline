"""정체성 모듈 단위 테스트 — 기여 1 알고리즘의 동작 보장."""

import sys
import unittest
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from endovision.identity import (  # noqa: E402
    appearance_score, build_lesion_db, decide, merge_score,
    node_compatibility, temporal_plausibility,
)

CFG_ID = {
    "weights": {"appearance": 0.5, "node": 0.3, "temporal": 0.2},
    "thresholds": {"auto_merge": 0.75, "reject": 0.35},
    "revisit_phase_separation": 0.25,
}


class TestComponents(unittest.TestCase):
    def test_appearance_identical_and_orthogonal(self):
        v = np.array([1.0, 0.0, 0.0])
        self.assertAlmostEqual(appearance_score(v, v), 1.0)
        o = np.array([0.0, 1.0, 0.0])
        self.assertAlmostEqual(appearance_score(v, o), 0.5)  # cos=0 → (0+1)/2
        self.assertAlmostEqual(appearance_score(v, -v), 0.0)

    def test_node_jaccard(self):
        self.assertAlmostEqual(node_compatibility(["n1", "n2"], ["n1", "n2"]), 1.0)
        self.assertAlmostEqual(node_compatibility(["n1"], ["n2"]), 0.0)
        self.assertAlmostEqual(node_compatibility(["n1", "n2"], ["n2", "n3"]), 1 / 3)

    def test_temporal_revisit_mirror_scores_high(self):
        # 120프레임 검사: f=0.1 관찰 vs f=0.9 재관찰 → 대칭·거리 모두 충족
        s = temporal_plausibility(12, 108, 120, min_phase_sep=0.25)
        self.assertGreater(s, 0.9)

    def test_temporal_adjacent_observations_score_low(self):
        # 인접 연속 관찰(검사 초반 같은 구간) → 재식별 후보 아님
        s = temporal_plausibility(5, 10, 120, min_phase_sep=0.25)
        self.assertLess(s, 0.1)


class TestDecide(unittest.TestCase):
    def test_threshold_tiers(self):
        th = {"auto_merge": 0.75, "reject": 0.35}
        self.assertEqual(decide(0.9, th), "auto")
        self.assertEqual(decide(0.5, th), "queue")
        self.assertEqual(decide(0.2, th), "reject")


class TestBuildLesionDb(unittest.TestCase):
    def _tracks(self):
        e_same = np.array([1.0, 0.0, 0.0])
        e_other = np.array([0.0, 1.0, 0.0])
        return [
            {"track_id": "v:t1", "video_id": "v", "emb": e_same, "nodes": ["nA"],
             "representative_t": 12, "frame_start": 10, "frame_end": 20, "n_frames": 120},
            {"track_id": "v:t2", "video_id": "v", "emb": e_same, "nodes": ["nA"],
             "representative_t": 108, "frame_start": 105, "frame_end": 115, "n_frames": 120},
            {"track_id": "v:t3", "video_id": "v", "emb": e_other, "nodes": ["nB"],
             "representative_t": 60, "frame_start": 55, "frame_end": 65, "n_frames": 120},
            {"track_id": "w:t1", "video_id": "w", "emb": e_same, "nodes": ["nA"],
             "representative_t": 10, "frame_start": 5, "frame_end": 15, "n_frames": 100},
        ]

    def test_revisit_pair_auto_merged(self):
        result = build_lesion_db(self._tracks(), CFG_ID)
        pair = next(c for c in result["candidates"]
                    if set([c["track_a"], c["track_b"]]) == {"v:t1", "v:t2"})
        self.assertEqual(pair["decision"], "auto")
        # 자동 통합 클러스터: v:t1+v:t2 한 병변
        merged = [l for l in result["lesions"] if l["n_tracks"] == 2]
        self.assertEqual(len(merged), 1)
        self.assertEqual(set(merged[0]["member_tracks"]), {"v:t1", "v:t2"})
        self.assertGreater(merged[0]["confidence"], 0.75)

    def test_cross_video_never_paired(self):
        result = build_lesion_db(self._tracks(), CFG_ID)
        vids = [(c["track_a"].split(":")[0], c["track_b"].split(":")[0])
                for c in result["candidates"]]
        self.assertTrue(vids, "검사 내 쌍은 존재해야 함")
        self.assertTrue(all(a == b for a, b in vids), "검사 간 쌍 혼입 금지")

    def test_different_lesion_low_score(self):
        result = build_lesion_db(self._tracks(), CFG_ID)
        pair = next(c for c in result["candidates"]
                    if set([c["track_a"], c["track_b"]]) == {"v:t1", "v:t3"})
        self.assertLess(pair["score"], 0.5)


if __name__ == "__main__":
    unittest.main()
