"""seed_run(#38) 계약 테스트 — 파일 연산·config 가드만(torch·외부 레포 불필요).

 ① 허용 경로 외 config 차이 → 거부  ② 산출물 복사·run 경로 재작성
 ③ state seeded_from 표식  ④ 멱등 거부  ⑤ 그래프 pickle 복사(01_topology).
"""

import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from endovision import config as cfgmod  # noqa: E402
from scripts import seed_run  # noqa: E402


def _write_yaml(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")


def _make_src_run(root: Path) -> cfgmod.RunContext:
    """가짜 소스 run — 스테이지 산출물 + 완료 표식 + 그래프 pickle."""
    cfg_yaml = root / "src.yaml"
    _write_yaml(cfg_yaml, "name: kci_4video\ndescription: 원본\n")
    src = cfgmod.init_run("src-run", cfgmod.load_config(cfg_yaml), runs_root=root)
    s2 = src.run_dir / "02_lesion"
    s2.mkdir(parents=True)
    (s2 / "track_registry.jsonl").write_text(
        json.dumps({"track_id": "v:0", "emb_path": "runs/src-run/02_lesion/embeddings/v/0.npy"})
        + "\n" + json.dumps({"track_id": "v:1",
                             "emb_path": str((src.run_dir / "02_lesion" / "e.npy").resolve())})
        + "\n", encoding="utf-8")
    emb = s2 / "embeddings" / "v"
    emb.mkdir(parents=True)
    (emb / "0.npy").write_bytes(b"\x00\x01")  # 바이너리 — 재작성 대상 아님
    src.mark_stage("s02_lesion", "done", seconds=12.5, summary={"n": 1})
    # 기본 시드 스테이지 나머지 — 최소 더미(존재 검사 통과용)
    for stage_dir in ("00_frames", "03_geometry", "06_depth_eval"):
        d = src.run_dir / stage_dir
        d.mkdir(parents=True)
        (d / "dummy.json").write_text('{"ok": true}', encoding="utf-8")
    topo = src.run_dir / "01_topology"
    topo.mkdir(parents=True)
    with open(topo / "v_graph.pkl", "wb") as f:
        pickle.dump({"node_ids": [0], "n_frames": ["a"], "images": [["f0.png"]]}, f)
    (topo / "sweep").mkdir()
    (topo / "sweep" / "v__entry_tp050.jsonl").write_text("{}\n", encoding="utf-8")
    return src


class TestSeedRun(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.src = _make_src_run(self.root)

    def tearDown(self):
        self._tmp.cleanup()

    def _dst_yaml(self, name: str, extra: str = "") -> Path:
        p = self.root / f"{name}.yaml"
        _write_yaml(p, f"name: {name}\ndescription: 최종\n{extra}")
        return p

    def test_seed_copies_rewrites_and_marks(self):
        cfg_path = self._dst_yaml(
            "dst", extra="identity:\n  thresholds:\n    auto_merge: 0.5\n")
        manifest = seed_run.seed(self.src.run_dir, cfg_path, "dst-run",
                                 stages=("s02_lesion",), runs_root=self.root)
        dst = cfgmod.open_run(self.root / "dst-run")

        rows = [json.loads(l) for l in
                (dst.run_dir / "02_lesion" / "track_registry.jsonl")
                .read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rows[0]["emb_path"],
                         "runs/dst-run/02_lesion/embeddings/v/0.npy")  # 상대형 치환
        self.assertIn("dst-run", rows[1]["emb_path"])             # 절대형 치환
        self.assertTrue(rows[1]["emb_path"].endswith("e.npy"))
        self.assertNotIn("src-run", rows[0]["emb_path"] + rows[1]["emb_path"])
        stage = dst.state["stages"]["s02_lesion"]
        self.assertEqual(stage["status"], "done")
        self.assertEqual(stage["summary"], {"n": 1})              # 소스 요약 계승
        self.assertEqual(stage["seeded_from"], str(self.src.run_dir))

        m = json.loads((dst.run_dir / "seed_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m["exp_id"], "dst-run")
        self.assertTrue(any(d["path"] == ["identity", "thresholds", "auto_merge"]
                            and d["dst"] == 0.5 for d in m["diff"]))
        self.assertTrue(any(d["path"] == ["name"] for d in m["diff"]))  # name 도 diff 기록
        self.assertEqual(m["graph_pkls"], ["v_graph.pkl"])
        self.assertTrue((dst.run_dir / "01_topology" / "v_graph.pkl").exists())
        # 01_topology 의 비-pickle(sweep 분석)은 복사하지 않는다 — 신규 실행 국면
        self.assertFalse((dst.run_dir / "01_topology" / "sweep").exists())

    def test_guard_rejects_disallowed_diff(self):
        cfg_path = self._dst_yaml(
            "bad", extra="lesion:\n  prompt_interval: 30\n")
        with self.assertRaisesRegex(RuntimeError, "허용 경로 밖"):
            seed_run.seed(self.src.run_dir, cfg_path, "bad-run", runs_root=self.root)
        self.assertFalse((self.root / "bad-run" / "config.yaml").exists())

    def test_refuses_existing_dst(self):
        cfg_path = self._dst_yaml("dst2")
        seed_run.seed(self.src.run_dir, cfg_path, "dst2-run", runs_root=self.root)
        with self.assertRaisesRegex(RuntimeError, "이미 존재"):
            seed_run.seed(self.src.run_dir, cfg_path, "dst2-run", runs_root=self.root)

    def test_missing_source_stage_aborts(self):
        cfg_path = self._dst_yaml("dst3")
        with self.assertRaisesRegex(RuntimeError, "스테이지 산출물 없음"):
            seed_run.seed(self.src.run_dir, cfg_path, "dst3-run",
                          stages=("s05_report",), runs_root=self.root)

    def test_sci_variant_diffs_are_allowed(self):
        # #41: selection.*·geometry.*·eval.* 차이는 s00/s01/s02 시드에 무영향 —
        # SCI 변형(B0/B1/B2·예산 그리드) 재실행의 핵심 경로.
        cfg_path = self._dst_yaml(
            "dst5",
            extra=("selection:\n  mode: all\n  budget_total: 24\n"
                   "geometry:\n  backend: vggt\n  endo3r:\n    chunk: 24\n"
                   "eval:\n  lesion_min_px: 30\n"))
        manifest = seed_run.seed(self.src.run_dir, cfg_path, "dst5-run",
                                 stages=("s02_lesion",), runs_root=self.root)
        tops = {d["path"][0] for d in manifest["diff"]}
        self.assertTrue(tops <= {"name", "description", "selection", "geometry", "eval"},
                        tops)

    def test_lesion_diff_still_rejected(self):
        # s02 시드에 영향을 주는 lesion.* 차이는 여전히 거부 — 가드 축소 아님.
        cfg_path = self._dst_yaml(
            "dst6",
            extra="lesion:\n  prompt_interval: 30\n")
        with self.assertRaisesRegex(RuntimeError, "허용 경로 밖"):
            seed_run.seed(self.src.run_dir, cfg_path, "dst6-run",
                          stages=("s02_lesion",), runs_root=self.root)

    def test_localization_diff_is_allowed(self):
        cfg_path = self._dst_yaml(
            "dst4",
            extra=("topology:\n  colonmapper:\n    localization:\n"
                   "      enabled: true\n      multiple: 4\n"))
        manifest = seed_run.seed(self.src.run_dir, cfg_path, "dst4-run",
                                 stages=("s02_lesion",), runs_root=self.root)
        paths = {tuple(d["path"]) for d in manifest["diff"]}
        # dict 통째 추가는 접두 경로 하나로 보고 — enabled/multiple 값 동반
        self.assertIn(("topology", "colonmapper", "localization"), paths)
        loc_diff = next(d for d in manifest["diff"]
                        if tuple(d["path"]) == ("topology", "colonmapper", "localization"))
        self.assertEqual(loc_diff["src"], "<absent>")
        self.assertEqual(loc_diff["dst"], {"enabled": True, "multiple": 4})


if __name__ == "__main__":
    unittest.main()
