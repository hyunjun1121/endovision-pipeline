"""s01_sweep 계약 테스트(#37) — 통계 순수함수 + 멱등 스킵(mock 주입).

torch·외부 레포 없이: run_localization 만 가짜로 교체해 sweep_video 종단.
"""

import importlib.util
import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(
        name, CODE_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sw = _load_script("s01_sweep")


class TestMemberIndexMap(unittest.TestCase):
    def test_basename_join(self):
        idx_of = {"a.png": 0, "b.png": 10}
        m = sw.member_index_map([0, 1], [["/x/y/a.png"], ["/z/b.png", "unknown.png"]], idx_of)
        self.assertEqual(m, {0: [0], 1: [10]})  # 미등록 basename 은 조용히 제외


class TestRevisitStats(unittest.TestCase):
    def setUp(self):
        self.members = {0: [0, 5], 1: [10]}
        self.rows = [
            {"t": 100, "loop_id": 0, "prob": 0.4},
            {"t": 200, "loop_id": 0, "prob": 0.5},
            {"t": 205, "loop_id": 1, "prob": 0.6},
            {"t": 12, "loop_id": None, "prob": None},
            {"t": 210, "loop_id": 2, "prob": 0.3},  # 구성프레임 없는 노드 — 제외
        ]

    def test_counts_and_gaps(self):
        s = sw.revisit_stats(self.rows, self.members, boundary=100)
        self.assertEqual(s["n_frames"], 5)
        self.assertEqual(s["n_localized"], 4)  # loop_id 있는 행 전부(노드2 포함)
        self.assertEqual(s["localized_rate"], 0.8)
        self.assertEqual(s["revisit_events_gt30"], 3)   # gap 95·195·195
        self.assertEqual(s["revisit_nodes_gt30"], 2)
        self.assertEqual(s["revisit_events_gt150"], 2)  # 195·195
        self.assertEqual(s["revisit_nodes_gt150"], 2)
        self.assertEqual(s["max_assignment_gap"], 195)
        self.assertEqual(s["localized_rate_first_half"], 0.0)  # t<100: 1행 0배정
        self.assertEqual(s["localized_rate_second_half"], 1.0)
        self.assertTrue(s["revisit_examples_gt150"])  # gap 내림차순 예시

    def test_no_events_no_example_keys(self):
        s = sw.revisit_stats([{"t": 3, "loop_id": 0, "prob": 0.9}], self.members)
        self.assertEqual(s["revisit_events_gt150"], 0)
        self.assertNotIn("revisit_examples_gt150", s)


class _FakeRun:
    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.cfg = {}


class TestSweepVideoIdempotent(unittest.TestCase):
    """jsonl 존재 시 로컬라이제이션 스킵 — 재실행 안전(서버 tmux 재실행 대응)."""

    def test_second_run_skips(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run-s"
            top = run_dir / "01_topology"
            top.mkdir(parents=True)
            (run_dir / "00_frames").mkdir()
            frames = [{"frame_id": f"f{i}", "video_id": "v", "idx": i,
                       "path": str(run_dir / "00_frames" / f"{i}.png")}
                      for i in (0, 10, 20)]
            (run_dir / "00_frames" / "frame_registry.jsonl").write_text(
                "\n".join(json.dumps(f, ensure_ascii=False) for f in frames) + "\n",
                encoding="utf-8")
            for fr in frames:
                (run_dir / "00_frames" / Path(fr["path"]).name).write_bytes(b"x")
            graph_dict = {"node_ids": [0, 1], "n_frames": ["0", "10"],
                          "images": [[frames[0]["path"]], [frames[1]["path"],
                                                           frames[2]["path"]]],
                          "descriptors": [[0.0], [1.0]]}
            with open(top / "v_graph.pkl", "wb") as f:
                pickle.dump(graph_dict, f)

            calls = []

            def fake_run_localization(cfg, graph_pkl, paths, idxs, model=None,
                                      boundary=None, threshold_probability=None,
                                      short_sim=None):
                calls.append({"boundary": boundary, "tp": threshold_probability})
                return {"rows": [{"path": paths[0], "t": idxs[0],
                                  "loop_id": 0 if threshold_probability < 0.4 else None,
                                  "prob": 0.5}],
                        "n_nodes": 1, "entry_only": boundary is not None}

            with mock.patch.object(sw.colonmapper, "run_localization",
                                   side_effect=fake_run_localization):
                state = {"model": object()}  # 모델 로딩 경로 차단
                out_dir = run_dir / "sweep"
                r1 = sw.sweep_video(_FakeRun(run_dir), "v", out_dir, state)
                self.assertEqual(len(calls), 3)  # 변형 3개 실행
                self.assertEqual([c["tp"] for c in calls], [0.33, 0.5, 0.5])
                self.assertEqual([c["boundary"] for c in calls], [10, 10, None])
                r2 = sw.sweep_video(_FakeRun(run_dir), "v", out_dir, state)
                self.assertEqual(len(calls), 3)  # 재실행은 전부 스킵

            for name in ("entry_tp033", "entry_tp050", "full_tp050"):
                self.assertTrue(r1["variants"][name]["skipped"] is False)
                self.assertTrue(r2["variants"][name]["skipped"] is True)
                self.assertEqual(r1["variants"][name]["revisit_events_gt30"],
                                 r2["variants"][name]["revisit_events_gt30"])
            # 요약 필드 — 절단 그래프 노드 수·경계
            self.assertEqual(r1["boundary_idx"], 10)
            self.assertEqual(r1["n_nodes_full"], 2)
            self.assertEqual(r1["n_nodes_entry"], 1)  # boundary 10 미만 시작 노드 = 0번
            # jsonl 파일 3종 생성
            names = sorted(p.name for p in out_dir.glob("v__*.jsonl"))
            self.assertEqual(names, ["v__entry_tp033.jsonl", "v__entry_tp050.jsonl",
                                     "v__full_tp050.jsonl"])


if __name__ == "__main__":
    unittest.main()
