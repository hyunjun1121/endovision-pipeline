"""run_prediction 0분결 가드 테스트(#37 재실행) — torch·외부 레포 불필요.

kci-4v-s03-001 c3vd entry 부분그래프(3노드 체인 × radius_bayesian 2)에서
ego_graph 가 전 노드를 덮어 rest_of_graph=[] → 상류 ZeroDivisionError.
① 전 커버 그래프 무크래시·수식 검증 ② 일반 그래프에서 상류 수식과 동치
③ installer 메서드 바인딩·멱등 ④ reject 변형 가드를 확인한다.
"""

import sys
import unittest
from pathlib import Path

import networkx as nx
import numpy as np

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from endovision.adapters import colonmapper  # noqa: E402


class _Node:
    def __init__(self, nid, prob):
        self.id = nid
        self.probability = prob


def _chain(probs: list[float], radius: int = 2):
    g = nx.Graph()
    g.add_nodes_from(range(len(probs)))
    g.add_edges_from(zip(range(len(probs) - 1), range(1, len(probs))))
    nodes = {i: _Node(i, p) for i, p in enumerate(probs)}
    return nodes, g


class _DummyGraph:
    """TopologicalMapLocalization 의 가드 의존 속성만 갖춘 최소 객체."""

    def __init__(self, nodes, nx_graph, radius, reject_probability=0.0):
        self.nodes = nodes
        self.nx_graph = nx_graph
        self.radius_bayesian = radius
        self.reject_probability = reject_probability


class TestGuardedRunPrediction(unittest.TestCase):
    def test_full_coverage_chain_no_zero_division(self):
        # 3노드 체인 × radius 2 — ego 가 항상 전 노드(크래시 조건 그대로)
        nodes, g = _chain([0.9, 0.05, 0.05])
        out = colonmapper.guarded_run_prediction(nodes, g, radius_bayesian=2)
        self.assertEqual(len(out), 3)
        self.assertTrue(all(np.isfinite(out)))
        # 비이웃 없음 → alpha 질량만 균등분산: 0.95 * sum(prob) / 3
        np.testing.assert_allclose(out, [0.95 * 1.0 / 3] * 3, atol=1e-12)

    def test_partial_coverage_matches_upstream_formula(self):
        # 8노드 체인 radius 1 — 비이웃이 있는 일반 경우, 상류 수식과 동치
        probs = [float(i + 1) for i in range(8)]  # 정규화 불필요(임의 값 허용)
        nodes, g = _chain(probs)
        out = np.array(colonmapper.guarded_run_prediction(nodes, g, radius_bayesian=1))
        ref = np.zeros(8)
        for i in range(8):
            neighbors = list(nx.ego_graph(g, i, radius=1).nodes())
            ref[neighbors] += (0.95 / len(neighbors)) * probs[i]
            rest = [j for j in range(8) if j not in neighbors]
            ref[rest] += (0.05 / len(rest)) * probs[i]
        np.testing.assert_allclose(out, ref, atol=1e-12)

    def test_two_node_chain_reject_variant(self):
        # reject 변형: 전 커버 2노드 — 수동 전개값과 정확 일치
        nodes, g = _chain([0.5, 0.5])
        p, reject_prediction = colonmapper.guarded_run_prediction_reject(
            nodes, g, radius_bayesian=2, reject_probability=0.1)
        # 초기: 0.5/2 * 0.1 = 0.025 씩 → 노드당 0.89/2*0.5 = 0.2225 씩 2회
        np.testing.assert_allclose(p, [0.47, 0.47], atol=1e-12)
        # 0.5*0.1 + 0.1*(0.5+0.5)
        self.assertAlmostEqual(reject_prediction, 0.15, places=12)


class TestInstallLocalizationGuards(unittest.TestCase):
    def test_binds_methods_and_idempotent(self):
        cls = _DummyGraph
        # 다른 테스트와 격리된 서브클래스에 설치(원본 오염 방지)
        class Fresh(_DummyGraph):
            pass

        nodes, g = _chain([0.5, 0.5])
        d = Fresh(nodes, g, radius=2, reject_probability=0.1)
        self.assertFalse(hasattr(Fresh, "run_prediction"))
        colonmapper.install_localization_guards(Fresh)
        self.assertTrue(Fresh._prediction_guards_installed)
        first = d.run_prediction()
        reject_first = d.run_prediction_reject()
        # 재설치 멱등 — 마커로 조기 반환
        colonmapper.install_localization_guards(Fresh)
        self.assertEqual(d.run_prediction(), first)
        self.assertEqual(d.run_prediction_reject(), reject_first)
        # 메서드 바인딩이 self 속성을 그대로 사용하는지
        self.assertEqual(len(first), 2)
        self.assertAlmostEqual(d.reject_prediction, 0.15, places=12)
        # alpha 인자 전달(상류 diffusion_reject 호출 규약)
        out99 = d.run_prediction(alpha=0.99)
        np.testing.assert_allclose(out99, [0.99 * 1.0 / 2] * 2, atol=1e-12)
        self.assertFalse(hasattr(cls, "_prediction_guards_installed"))


if __name__ == "__main__":
    unittest.main()
