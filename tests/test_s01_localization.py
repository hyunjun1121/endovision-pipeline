"""s01 로컬라이제이션 국면 통합(#38) — 순수 함수·설정 병합·보고서 반영 테스트.

torch·외부 레포 불필요: localization_stats/apply_localization 는 dict 만
다루고, _localization_phase 의 실측 경로(run_localization) 는 서버 전용.
매핑 pickle 재사용(seed)·모델 부트스트랩은 run_localization/build_model 을
가짜로 교체해 종단 검증한다.
"""

import copy
import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from endovision import config as cfgmod  # noqa: E402
from endovision import registry  # noqa: E402
from endovision.adapters import colonmapper  # noqa: E402
from endovision.config import load_config  # noqa: E402
from endovision.stages import s01_topology, s05_report  # noqa: E402


def _loc_row(t, loop_id, prob=0.9):
    return {"path": f"f{t:05d}.png", "t": t, "loop_id": loop_id, "prob": prob}


class TestLocalizationStats(unittest.TestCase):
    def test_counts_match_sweep_semantics(self):
        # #37 sweep 재방문 기준 동일: t - 노드 최대구성idx > gap
        rows = [
            _loc_row(100, 0),      # 갭 95 — 미해당
            _loc_row(400, 0),      # 갭 395 — 재방문
            _loc_row(402, 0),      # 갭 397 — 재방문
            _loc_row(12, None),    # 미배정
            _loc_row(410, 1),      # 갭 210 — 재방문
            _loc_row(415, 2),      # 구성idx 미상 → 갭 0 — 미해당(배정은 됨)
        ]
        node_max = {0: 5, 1: 200}
        s = s01_topology.localization_stats(rows, node_max, gap=150)
        self.assertEqual(s["localized_rate"], 0.8333)
        self.assertEqual(s["revisit_events"], 3)
        self.assertEqual(s["revisit_nodes"], 2)
        self.assertEqual(s["max_assignment_gap"], 397)

    def test_empty_rows(self):
        s = s01_topology.localization_stats([], {}, gap=150)
        self.assertEqual(s["localized_rate"], 0.0)
        self.assertEqual(s["revisit_events"], 0)


class TestApplyLocalization(unittest.TestCase):
    def _rows(self, ts):
        return [{"frame_id": f"f{t:05d}", "video_id": "v", "node_id": t // 10,
                 "t": t, "assigned": True} for t in ts]

    def test_attaches_and_marks_unassigned(self):
        rows = self._rows((0, 1, 2, 4, 7))
        loc_rows = [_loc_row(0, 0, 0.8), _loc_row(2, 1, 0.7),
                    _loc_row(4, None), _loc_row(7, 1, 0.6)]
        s01_topology.apply_localization(rows, loc_rows, {0: 0, 1: 2}, gap=3)
        by_t = {r["t"]: r for r in rows}
        self.assertEqual(by_t[0]["loc_node"], 0)
        self.assertEqual(by_t[0]["loc_prob"], 0.8)
        self.assertFalse(by_t[0]["revisit"])           # 갭 0
        self.assertFalse(by_t[2]["revisit"])           # 갭 0
        self.assertTrue(by_t[7]["revisit"])            # 갭 5 > 3
        self.assertEqual(by_t[4]["loc_node"], None)    # 로컬라이제이션 미배정 프레임
        self.assertFalse(by_t[4]["revisit"])
        self.assertEqual(by_t[1]["loc_node"], None)    # 서브샘픨(multiple) 외 프레임
        self.assertFalse(by_t[1]["revisit"])
        # 스키마 — 확장 키는 필수 키 검사에 영향 없음
        self.assertEqual(registry.validate("nodes", rows), [])

    def test_negative_gap_not_revisit(self):
        rows = self._rows((0, 1, 2))
        loc_rows = [_loc_row(2, 1, 0.7)]
        s01_topology.apply_localization(rows, loc_rows, {1: 300}, gap=150)
        self.assertFalse(rows[2]["revisit"])           # 회수상 노드가 미래 구성idx 갖는 경우 방어


class TestFinalConfigMerge(unittest.TestCase):
    def test_kci_4video_final_overrides(self):
        cfg = load_config("configs/kci_4video_final.yaml")
        # yaml 에 enabled 만 — 나머지는 어댑터 기본과 병합
        self.assertEqual(cfg["topology"]["colonmapper"]["localization"], {"enabled": True})
        params = colonmapper.localization_params(cfg)
        self.assertTrue(params["enabled"])
        self.assertEqual(params["threshold_probability"], 0.5)   # entry_tp050 확정
        self.assertEqual(params["multiple"], 2)
        self.assertEqual(params["revisit_gap"], 150)
        self.assertEqual(cfg["identity"]["thresholds"]["auto_merge"], 0.5)
        self.assertEqual(cfg["identity"]["thresholds"]["reject"], 0.35)  # 형제 키 보존
        self.assertEqual(cfg["topology"]["backend"], "colonmapper")
        self.assertEqual(len(cfg["videos"]), 4)

    def test_default_config_keeps_localization_disabled(self):
        cfg = load_config("configs/default.yaml")
        # default.yaml 은 주석만 — 어댑터 기본(enabled=False)이 s03 재현성 유지
        self.assertNotIn("localization", cfg["topology"]["colonmapper"])
        self.assertFalse(colonmapper.localization_params(cfg)["enabled"])
        self.assertEqual(cfg["identity"]["thresholds"]["auto_merge"], 0.75)


class TestReportLocalizationSection(unittest.TestCase):
    def _metrics(self, with_loc: bool):
        v1 = {"video_id": "v1", "n_frames": 10, "n_nodes": 3, "revisit_nodes": 0,
              "n_tracks": 1, "n_lesions": 1, "n_merged_lesions": 0,
              "mean_processed_ratio": 0.5, "n_keyframes": 3}
        if with_loc:
            v1.update({"loc_localized_rate": 0.8, "loc_revisit_events": 5,
                       "loc_revisit_nodes": 2, "loc_max_gap": 300})
        else:
            v1.update({"loc_localized_rate": None, "loc_revisit_events": None,
                       "loc_revisit_nodes": None, "loc_max_gap": None})
        return {
            "exp_id": "x", "config_name": "kci_4video_final", "mock": False,
            "backends": {}, "identity_thresholds": {"auto_merge": 0.5, "reject": 0.35},
            "per_video": [v1],
            "totals": {"n_videos": 1, "n_frames": 10, "n_tracks": 1, "n_lesions": 1,
                       "auto_merges": 1, "review_queue": 0, "rejects": 0,
                       "mean_processed_ratio": 0.5},
            "t1_quantitative": None, "t3_qualitative_notes": [],
        }

    def test_section_present_with_loc(self):
        md = s05_report._report_md(self._metrics(True), [], [], None)
        self.assertIn("재방문 검출 (entry-map 로컬라이제이션)", md)
        self.assertIn("| v1 | 0.8 | 5 | 2 | 300 |", md)
        self.assertIn("auto_merge=0.5", md)          # 임계 자기기술

    def test_section_absent_without_loc(self):
        md = s05_report._report_md(self._metrics(False), [], [], None)
        self.assertNotIn("재방문 검출", md)
        m = copy.deepcopy(self._metrics(False))
        m.pop("identity_thresholds")
        md2 = s05_report._report_md(m, [], [], None)
        self.assertIn("auto_merge=None", md2)        # 키 부재 시에도 렌더링 가능


class TestEntryBoundary(unittest.TestCase):
    def test_matches_sweep_int_median_on_dense_idxs(self):
        # #37 sweep(np.median → int)과 동일해야 37b entry_tp050 수치 재현.
        import numpy as np
        for n in (7, 382, 423, 16608, 22832):  # 실 run 프레임수(37b validation)
            with self.subTest(n=n):
                ts = list(range(n))
                self.assertEqual(s01_topology._entry_boundary(ts), int(np.median(ts)))

    def test_small_cases(self):
        self.assertEqual(s01_topology._entry_boundary([5]), 5)
        self.assertEqual(s01_topology._entry_boundary([0, 1]), 0)   # 짝수 하중앙값
        self.assertEqual(s01_topology._entry_boundary([3, 7, 9]), 7)


class TestSeedReuseAndBootstrap(unittest.TestCase):
    """그래프 pickle 존재 시 매핑 생략 + 로컬라이제이션 국면 종단(실측 가짜 교체)."""

    def _make_run(self, enabled: bool):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        cm = {} if not enabled else {"localization": {"enabled": True}}
        cfg = {"topology": {"backend": "colonmapper", "colonmapper": cm}}
        run = cfgmod.RunContext(run_dir=root / "r1", cfg=cfg,
                                state={"exp_id": "r1", "stages": {}})
        frames = run.run_dir / "00_frames"
        frames.mkdir(parents=True)
        registry.write_jsonl(
            frames / "frame_registry.jsonl",
            [{"frame_id": f"v:{i:06d}", "video_id": "v", "idx": i,
              "path": f"data/v/f{i}.png", "width": 8, "height": 8,
              "sharpness": 1.0, "specular": 0.0} for i in range(6)])
        topo = run.run_dir / "01_topology"
        topo.mkdir()
        with open(topo / "v_graph.pkl", "wb") as f:
            pickle.dump({"node_ids": [0, 1], "n_frames": ["a", "b"],
                         "images": [["f0.png", "f1.png"], ["f2.png", "f3.png"]]}, f)
        return run

    def test_mapping_skipped_and_localization_end_to_end(self):
        run = self._make_run(enabled=True)
        sentinel_model = object()
        captured = {}

        def fake_localization(cfg, graph_pkl, paths, idxs, model=None, boundary=None):
            captured["boundary"] = boundary
            captured["n_paths"] = len(paths)
            captured["model"] = model
            return {"rows": [{"path": "f0.png", "t": 0, "loop_id": 0, "prob": 0.9},
                             {"path": "f2.png", "t": 2, "loop_id": 1, "prob": 0.8},
                             {"path": "f4.png", "t": 4, "loop_id": None, "prob": None}],
                    "n_nodes": 2, "entry_only": True, "node_max_idx": {0: 1, 1: 3}}

        def forbid(*a, **kw):
            raise AssertionError("호출되면 안 됨")

        with mock.patch.object(s01_topology.colonmapper, "available",
                               return_value=SimpleNamespace(ok=True, reasons=[])), \
             mock.patch.object(s01_topology.colonmapper, "run_mapping", forbid), \
             mock.patch.object(s01_topology.colonmapper, "build_model",
                               return_value=sentinel_model), \
             mock.patch.object(s01_topology.colonmapper, "run_localization",
                               fake_localization):
            summary = s01_topology.run(run)

        self.assertEqual(captured["boundary"], 2)          # 6프레임 하중앙값
        self.assertEqual(captured["n_paths"], 6)
        self.assertIs(captured["model"], sentinel_model)   # 매핑 생략 → 여기서 부트스트랩

        rows = registry.nodes(run.run_dir)
        self.assertEqual(len(rows), 6)
        by_t = {r["t"]: r for r in rows}
        self.assertEqual(by_t[0]["node_id"], 0)            # pickle 조인 결과
        self.assertEqual(by_t[0]["loc_node"], 0)
        self.assertFalse(by_t[0]["revisit"])
        self.assertEqual(by_t[4]["loc_node"], None)        # 로컬라이제이션 미배정
        self.assertEqual(by_t[1]["loc_node"], None)        # 서브샘픨 외 프레임
        self.assertEqual(registry.validate("nodes", rows), [])

        loc_rows = [json.loads(l) for l in
                    (run.run_dir / "01_topology" / "v_localization.jsonl")
                    .read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(len(loc_rows), 3)
        loc = summary["videos"][0]["localization"]
        self.assertEqual(loc["localized_rate"], 0.6667)
        self.assertEqual(loc["revisit_events"], 0)
        self.assertEqual(loc["boundary"], 2)
        self.assertEqual(loc["n_nodes"], 2)
        self.assertEqual(loc["threshold_probability"], 0.5)  # entry_tp050
        self.assertEqual(loc["multiple"], 2)
        self.assertFalse(loc["degenerate"])

    def test_mapping_skipped_with_localization_disabled(self):
        run = self._make_run(enabled=False)

        def forbid(*a, **kw):
            raise AssertionError("호출되면 안 됨")

        with mock.patch.object(s01_topology.colonmapper, "available",
                               return_value=SimpleNamespace(ok=True, reasons=[])), \
             mock.patch.object(s01_topology.colonmapper, "run_mapping", forbid), \
             mock.patch.object(s01_topology.colonmapper, "build_model", forbid):
            summary = s01_topology.run(run)

        self.assertEqual(summary["backend"], "colonmapper")
        self.assertFalse(summary["mock"])
        self.assertNotIn("localization", summary["videos"][0])
        self.assertEqual(len(registry.nodes(run.run_dir)), 6)
        self.assertFalse((run.run_dir / "01_topology" / "v_localization.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
