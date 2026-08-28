"""선별·예산 단위 테스트 — 기여 2 알고리즘의 동작 보장."""

import sys
import unittest
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from endovision.selection import (  # noqa: E402
    allocate_budget,
    greedy_select,
    select_keyframes,
    select_for_track,
    uniform_select,
)


def cands(utilities_by_idx: dict) -> list[dict]:
    return [{"frame_id": f"f{i:04d}", "idx": i, "utility": u}
            for i, u in utilities_by_idx.items()]


class TestGreedySelect(unittest.TestCase):
    def test_respects_budget_and_picks_highest_utility_first(self):
        cs = cands({0: 0.9, 1: 0.8, 2: 0.7, 3: 0.6})
        sel = greedy_select(cs, budget=2, min_sep=1)
        self.assertEqual([s["idx"] for s in sel], [0, 1])
        self.assertEqual(sel[0]["utility"], 0.9)

    def test_min_sep_excludes_nearby_frames(self):
        cs = cands({10: 0.9, 12: 0.95, 40: 0.5})
        sel = greedy_select(cs, budget=3, min_sep=15)
        ids = [s["idx"] for s in sel]
        self.assertIn(12, ids)          # 최고 유틸리티
        self.assertIn(40, ids)          # 12와 28 차이 → 선택
        self.assertNotIn(10, ids)       # 12와 2 차이 → 제외
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                self.assertGreaterEqual(abs(ids[i] - ids[j]), 15)

    def test_zero_budget(self):
        self.assertEqual(greedy_select(cands({0: 1.0}), 0, 5), [])

    def test_returns_idx_ascending(self):
        cs = cands({30: 0.2, 5: 0.9, 60: 0.5})
        sel = greedy_select(cs, 3, 10)
        self.assertEqual([s["idx"] for s in sel], [5, 30, 60])


class TestSelectKeyframes(unittest.TestCase):
    """min_keyframes 보장 — #27 라이브에서 greedy 데드엔드(2 < 3) 발견 후 보강."""

    def test_greedy_deadend_falls_back_to_min_k(self):
        # #27 cecum 재현: 스팬 [384,422]·피크 385/413 — greedy 는 2선택 후
        # 잔여 후보 없음(min_sep 15 로 385·413 양쪽 모두 만족 불가).
        u = {i: 0.1 for i in range(384, 423)}
        u[385], u[413] = 1.4771, 0.895
        self.assertEqual([s["idx"] for s in greedy_select(cands(u), 12, 15)], [385, 413])
        sel, mode = select_keyframes(cands(u), budget=12, min_sep=15, min_k=3)
        ids = [s["idx"] for s in sel]
        self.assertEqual(mode, "min_k_fallback")
        self.assertEqual(len(sel), 3)
        self.assertTrue(all(384 <= i <= 422 for i in ids))
        for a, b in zip(ids, ids[1:]):
            self.assertGreaterEqual(b - a, 15)

    def test_fallback_improves_slots_by_utility(self):
        # 골격 마지막 슬롯 창([414,422]) 안의 최대 utility 프레임으로 교체된다.
        u = {i: 0.1 for i in range(384, 423)}
        u[385], u[413], u[420] = 1.4771, 0.895, 0.7
        sel, mode = select_keyframes(cands(u), budget=12, min_sep=15, min_k=3)
        self.assertEqual(mode, "min_k_fallback")
        self.assertIn(420, [s["idx"] for s in sel])

    def test_greedy_sufficient_keeps_result(self):
        cs = cands({30: 0.9, 60: 0.5, 0: 0.2, 15: 0.1})
        sel, mode = select_keyframes(cs, budget=4, min_sep=15, min_k=3)
        self.assertEqual(mode, "utility_greedy")
        self.assertEqual([s["idx"] for s in sel], [s["idx"] for s in greedy_select(cs, 4, 15)])

    def test_short_span_reports_infeasible(self):
        # 스팬 자체가 min_k 를 수용 불가 — greedy 결과를 그대로 돌려보낸다.
        sel, mode = select_keyframes(cands({0: 1.0, 1: 0.9, 2: 0.8}), 3, 15, 3)
        self.assertEqual(mode, "span_infeasible")
        self.assertEqual([s["idx"] for s in sel], [0])

    def test_min_k_above_budget_ignored(self):
        # budget 이 min_k 보다 작으면 budget 이 우선(예약 배분 계약과 일치).
        sel, mode = select_keyframes(cands({0: 0.9, 50: 0.5, 100: 0.3}), 2, 15, 5)
        self.assertEqual(mode, "utility_greedy")
        self.assertEqual(len(sel), 2)


class TestUniformAndModes(unittest.TestCase):
    """SCI 베이스라인 B1(uniform)·B0(all) — 유틸리티 불사용·규칙 고정."""

    def test_uniform_even_spacing_ignores_utility(self):
        cs = cands({i: 0.1 for i in range(100)})
        cs[7]["utility"] = 0.99  # 최고 유틸리티가 균등 격자 밖이어도 무시
        sel = uniform_select(cs, budget=5)
        # linspace(0,99,5)=0,24.75,49.5,74.25,99 — 정수 캐스팅 절단 규약
        self.assertEqual([s["idx"] for s in sel], [0, 24, 49, 74, 99])

    def test_uniform_budget_covers_all_when_small(self):
        cs = cands({3: 0.5, 8: 0.9, 10: 0.1})
        sel = uniform_select(cs, budget=10)
        self.assertEqual([s["idx"] for s in sel], [3, 8, 10])

    def test_uniform_zero_budget(self):
        self.assertEqual(uniform_select(cands({0: 1.0}), 0), [])

    def test_select_for_track_all_processes_everything(self):
        cs = cands({i: float(i % 7) for i in range(50)})
        out = select_for_track(cs, budget=3, min_sep=15, min_k=3, mode="all")
        self.assertEqual(out["selection_mode"], "all")
        self.assertEqual(out["n_selected"], 50)
        self.assertEqual(out["processed_ratio"], 1.0)

    def test_select_for_track_uniform_mode_reported(self):
        cs = cands({i: 0.5 for i in range(30)})
        out = select_for_track(cs, budget=4, min_sep=15, min_k=3, mode="uniform")
        self.assertEqual(out["selection_mode"], "uniform")
        self.assertEqual(out["n_selected"], 4)

    def test_select_for_track_greedy_default(self):
        cs = cands({0: 0.9, 60: 0.5, 100: 0.3})
        out = select_for_track(cs, budget=3, min_sep=15, min_k=3)
        self.assertEqual(out["selection_mode"], "utility_greedy")
        self.assertEqual(out["n_selected"], 3)


class TestAllocateBudget(unittest.TestCase):
    def test_sum_equals_total_and_min_respected(self):
        alloc = allocate_budget({"a": 3.0, "b": 1.0, "c": 1.0}, total=12, min_k=3, cap=6)
        self.assertEqual(sum(alloc.values()), 12)
        self.assertTrue(all(v >= 3 for v in alloc.values()))
        self.assertTrue(all(v <= 6 for v in alloc.values()))
        self.assertGreater(alloc["a"], alloc["b"])  # 가중치 비례

    def test_never_exceeds_total_even_with_rounding(self):
        for total in range(3, 20):
            alloc = allocate_budget({"a": 7, "b": 3, "c": 1, "d": 1}, total, 3, 12)
            self.assertLessEqual(sum(alloc.values()), total, f"total={total}")

    def test_cap_limits_allocation(self):
        alloc = allocate_budget({"a": 10.0, "b": 0.1}, total=20, min_k=3, cap=5)
        self.assertLessEqual(alloc["a"], 5)

    def test_insufficient_total_falls_back_even_split(self):
        alloc = allocate_budget({"a": 5, "b": 5}, total=4, min_k=3, cap=6)
        self.assertEqual(sum(alloc.values()), 4)


if __name__ == "__main__":
    unittest.main()
