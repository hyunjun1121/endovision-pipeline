"""colonmapper build_conf 계약 테스트(#36) — torch·외부 레포 불필요.

기본값 불변(kci-4v-s03-001 재현성)과 cfg 오버라이드 부분 병합을 검증한다.
"""

import unittest
from pathlib import Path
import sys

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from endovision.adapters import colonmapper  # noqa: E402


class TestBuildConf(unittest.TestCase):
    def test_default_matches_mapping_vg_c3vd_branch(self):
        conf = colonmapper.build_conf({}, "/tmp/g.pkl", 0.6, device="cuda")
        self.assertEqual(conf["radius_bayesian"], 2)
        self.assertEqual(conf["max_skipped"], 10)
        self.assertEqual(conf["matching_node"], "half")
        self.assertFalse(conf["multi_descriptor_node"])
        self.assertEqual(conf["save_path"], "/tmp/g.pkl")
        self.assertEqual(conf["short_sim"], 0.6)
        v = conf["verification"]
        self.assertEqual(v["resize"], [675, 506])
        self.assertEqual(v["superglue"]["match_threshold"], 0.2)
        self.assertEqual(v["superglue"]["weights"], "indoor")
        self.assertEqual(v["superpoint"]["max_keypoints"], 4096)
        self.assertEqual(v["device"], "cuda")

    def test_override_partial_merge(self):
        cfg = {"topology": {"colonmapper": {
            "conf": {"max_skipped": 5},
            "verification": {"superglue": {"match_threshold": 0.35},
                             "resize": [1248, 959]},
        }}}
        conf = colonmapper.build_conf(cfg, "/tmp/g2.pkl", 0.6, device="cpu")
        self.assertEqual(conf["max_skipped"], 5)
        self.assertEqual(conf["radius_bayesian"], 2)  # 병합 안 된 키는 기본값
        v = conf["verification"]
        self.assertEqual(v["superglue"]["match_threshold"], 0.35)
        self.assertEqual(v["superglue"]["sinkhorn_iterations"], 20)  # 형제 키 보존
        self.assertEqual(v["resize"], [1248, 959])  # 리스트는 통째 교체
        self.assertEqual(v["device"], "cpu")  # 디바이스는 인자 강제

    def test_device_not_overridable_via_cfg(self):
        cfg = {"topology": {"colonmapper": {
            "verification": {"device": "meta"}}}}
        conf = colonmapper.build_conf(cfg, "g", 0.6, device="cuda")
        self.assertEqual(conf["verification"]["device"], "cuda")

    def test_override_does_not_mutate_defaults(self):
        cfg = {"topology": {"colonmapper": {
            "verification": {"superglue": {"match_threshold": 0.9}}}}}
        colonmapper.build_conf(cfg, "g", 0.6)
        colonmapper.build_conf(cfg, "g", 0.6)
        self.assertEqual(colonmapper.DEFAULT_VERIFICATION["superglue"]["match_threshold"], 0.2)
        conf2 = colonmapper.build_conf({}, "g", 0.6)
        self.assertEqual(conf2["verification"]["superglue"]["match_threshold"], 0.2)


class TestLocalizationConf(unittest.TestCase):
    """#37 로컬라이제이션 국면 — conf 조립·entry 부분그래프 절단."""

    def test_localization_params_defaults_and_merge(self):
        p = colonmapper.localization_params({})
        self.assertEqual(p["threshold_probability"], 0.5)
        self.assertEqual(p["likelihood_threshold"], 0.5)
        self.assertEqual(p["multiple"], 2)
        self.assertFalse(p["enabled"])            # 기본 비활성 — s03 재현성(#38)
        self.assertEqual(p["revisit_gap"], 150)
        p2 = colonmapper.localization_params(
            {"topology": {"colonmapper": {"localization": {"multiple": 4}}}})
        self.assertEqual(p2["multiple"], 4)
        self.assertEqual(p2["threshold_probability"], 0.5)  # 형제 키 보존
        p3 = colonmapper.localization_params(
            {"topology": {"colonmapper": {"localization": {"enabled": True,
                                                           "revisit_gap": 200}}}})
        self.assertTrue(p3["enabled"])
        self.assertEqual(p3["revisit_gap"], 200)

    def test_build_localization_conf_class_keys(self):
        conf = colonmapper.build_localization_conf({}, "g.pkl", 0.6, 0.33, device="cuda")
        # TopologicalMapLocalization.__init__ 이 읽는 키 전부 존재
        for k in ("radius_bayesian", "save_path", "threshold_probability",
                  "reject_strategy", "reject_outliers", "verification"):
            self.assertIn(k, conf)
        self.assertEqual(conf["threshold_probability"], 0.33)  # 변형값 우선
        self.assertEqual(conf["reject_strategy"], "non-localized")
        self.assertFalse(conf["reject_outliers"])
        self.assertEqual(conf["verification"]["device"], "cuda")
        conf2 = colonmapper.build_localization_conf({}, "g.pkl", 0.6, None, device="cpu")
        self.assertEqual(conf2["threshold_probability"], 0.5)  # None → cfg 기본

    def test_entry_subgraph_prefix_cut(self):
        graph_dict = {
            "node_ids": [0, 1, 2, 3],
            "n_frames": ["a", "b", "c", "d"],
            "images": [["f0"], ["f1"], ["f2"], ["f3"]],
            "descriptors": [[0], [1], [2], [3]],
        }
        member = {0: [0], 1: [10], 2: [20], 3: [30]}
        sub = colonmapper.entry_subgraph(graph_dict, member, boundary=15)
        self.assertEqual(sub["node_ids"], [0, 1])
        self.assertEqual(sub["entry_boundary_node"], 1)
        self.assertEqual(sub["images"], [["f0"], ["f1"]])
        # 경계를 걸치는 노드(시작만 boundary 이전)도 유지 — 시작점 기준
        member2 = {0: [0], 1: [10], 2: [14, 22], 3: [30]}
        sub2 = colonmapper.entry_subgraph(graph_dict, member2, boundary=15)
        self.assertEqual(sub2["node_ids"], [0, 1, 2])
        # 아무 노드도 경계 이전 시작이 아니면 빈 접두사
        sub3 = colonmapper.entry_subgraph(graph_dict, {0: [20], 1: [30], 2: [40], 3: [50]}, 15)
        self.assertEqual(sub3["node_ids"], [])
        self.assertEqual(sub3["entry_boundary_node"], -1)

    def test_entry_subgraph_does_not_mutate_input(self):
        graph_dict = {"node_ids": [0, 1], "n_frames": ["a", "b"],
                      "images": [["f0"], ["f1"]], "descriptors": [[0], [1]]}
        colonmapper.entry_subgraph(graph_dict, {0: [0], 1: [50]}, 10)
        self.assertEqual(graph_dict["node_ids"], [0, 1])


class TestLockedTopologicalImport(unittest.TestCase):
    """87 sci-rc-scale-001 임포트 레이스 — 최초 임포트 직렬화 계약(외부 레포·fcntl 불필요)."""

    def test_cached_module_fast_path(self):
        # sys.modules 히트는 락 없이 즉시 반환 — 워커 내 영상 간 재사용 경로
        import types

        stub = types.ModuleType("topological.colonmapper")
        stub.topological_mapping = sentinel = object()
        sys.modules["topological.colonmapper"] = stub
        try:
            mod = colonmapper._import_topological("topological.colonmapper")
            self.assertIs(mod, stub)
            self.assertIs(mod.topological_mapping, sentinel)
        finally:
            del sys.modules["topological.colonmapper"]

    def test_adapters_route_through_lock_helper(self):
        # 모듈 최상위 rmtree 를 트리거하는 topological.* 직접 import 금지 —
        # 전부 _import_topological 경유(87 4워커 동시 임포트 3사망 재발 방지)
        src = Path(colonmapper.__file__).read_text(encoding="utf-8")
        self.assertNotIn("from topological.colonmapper import", src)
        self.assertNotIn("from topological.likelihood import", src)
        self.assertNotIn("from topological.topological_map_localization import", src)
        self.assertIn("_import_topological(\n", src)


if __name__ == "__main__":
    unittest.main()
