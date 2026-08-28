"""analyze_stats 단위 테스트 — Wilcoxon 정확검정·Holm·짝짓기의 수학 보장(#41)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_ROOT / "scripts"))

from analyze_stats import analyze, holm, wilcoxon_signed_rank  # noqa: E402


class TestWilcoxon(unittest.TestCase):
    def test_all_one_sided_min_p(self):
        # 모든 대응차 동일 부호(n=6) — |W| 최대, 양측 p = 2/2^6
        r = wilcoxon_signed_rank([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        self.assertEqual(r["test"], "wilcoxon_exact_two_sided")
        self.assertAlmostEqual(r["p_value"], 2 / 64, places=12)

    def test_symmetric_deltas_p_one(self):
        r = wilcoxon_signed_rank([1.0, -1.0, 2.0, -2.0, 3.0, -3.0])
        self.assertAlmostEqual(r["p_value"], 1.0, places=12)

    def test_zero_deltas_excluded(self):
        r = wilcoxon_signed_rank([0.0, 0.0, 1.0, -1.0])
        self.assertEqual(r["n_zero_excluded"], 2)
        self.assertEqual(r["n"], 2)

    def test_small_n_skips_test(self):
        r = wilcoxon_signed_rank([1.0, 2.0, 3.0])
        self.assertIsNone(r["test"])
        self.assertIn("n<5", r["note"])


class TestHolm(unittest.TestCase):
    def test_standard_step_down(self):
        self.assertEqual(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_monotone_in_p_and_capped(self):
        ps = [0.5, 0.2, 0.9, 0.05]
        adj = holm(ps)
        pairs = sorted(zip(ps, adj))
        self.assertEqual([p for p, _ in pairs], sorted(ps))
        self.assertTrue(all(a2 >= a1 - 1e-12 for (_, a1), (_, a2) in zip(pairs, pairs[1:])),
                        pairs)
        self.assertTrue(all(p <= 1.0 for p in adj))


class TestAnalyzePairing(unittest.TestCase):
    def _run(self, d, label, values):
        rd = Path(d) / label
        (rd / "07_lesion3d_eval").mkdir(parents=True)
        (rd / "07_lesion3d_eval" / "lesion3d_summary.json").write_text(
            json.dumps({"per_video": [{"video_id": v, "rmse_lesion_median": x}
                                      for v, x in values.items()]}), encoding="utf-8")
        return str(rd)

    def test_pairing_and_direction(self):
        videos = {f"v{i}": 5.0 + i * 0.1 for i in range(5)}
        with tempfile.TemporaryDirectory() as d:
            prop = self._run(d, "prop", videos)
            b0 = self._run(d, "b0", {v: x + 0.3 for v, x in videos.items()})
            res = analyze([("prop", prop), ("b0", b0)], "rmse_lesion_median")
        t = res["tests"][0]
        self.assertEqual(t["comparison"], "prop vs b0")
        self.assertEqual(t["proposal_better_videos"], 5)
        self.assertLess(t["delta_mean"], 0)

    def test_missing_videos_intersected(self):
        with tempfile.TemporaryDirectory() as d:
            prop = self._run(d, "prop", {"a": 1.0, "b": 2.0, "c": 3.0})
            b1 = self._run(d, "b1", {"a": 1.5, "c": 3.5})   # b 결측
            res = analyze([("prop", prop), ("b1", b1)], "rmse_lesion_median")
        self.assertEqual(res["n_videos"], 2)


if __name__ == "__main__":
    unittest.main()
