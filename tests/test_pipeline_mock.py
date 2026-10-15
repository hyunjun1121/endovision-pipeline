"""목 모드 전체 파이프라인 통합 테스트 — 계약 전체 관통 검증.

합성 2비디오(각 120프레임)로 스테이지 00→05 실행:
- synthetic-a: 병변 재관찰(프레임 10/105) → track 2개가 같은 위상 노드에서
  자동 통합되어 지속 병변 객체 1개가 되어야 한다 (기여 1 경로).
- synthetic-b: 단일 관찰 → 통합 없음 (대조).
torch·GPU·외부 가중치 불필요.
"""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from endovision import config as cfgmod  # noqa: E402
from endovision import registry  # noqa: E402
from endovision.stages import (  # noqa: E402
    s00_frames, s01_topology, s02_lesion, s03_geometry, s04_lesion_db,
    s05_report, s06_depth_eval,
)
from endovision.stages.common import scoped_tracks  # noqa: E402


def _load_make_synthetic():
    spec = importlib.util.spec_from_file_location(
        "run_pipeline", CODE_ROOT / "scripts" / "run_pipeline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.make_synthetic


class TestPipelineMock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.data_root = root / "data"
        cls.runs_root = root / "runs"
        _load_make_synthetic()(cls.data_root, n_frames=120, size=(96, 128))

        cfg = cfgmod.load_config("configs/kci_4video_mock.yaml")
        cfg["paths"]["data_root"] = cls.data_root
        cfg["paths"]["runs_root"] = cls.runs_root
        cls.ctx = cfgmod.init_run("mock-it", cfg, runs_root=cls.runs_root)
        # 실행 순서는 run_pipeline DEFAULT_ORDER 와 동일하게 6(정량)→5(보고서)
        for fn in (s00_frames.run, s01_topology.run, s02_lesion.run,
                   s03_geometry.run, s04_lesion_db.run,
                   s06_depth_eval.run, s05_report.run):
            fn(cls.ctx, force=True)
            # mark_stage 는 run_pipeline 가 담당 — 통합 테스트는 함수 직접 호출

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_00_frame_registry(self):
        rows = registry.frames(self.ctx.run_dir)
        self.assertEqual(len(rows), 240)
        vids = {r["video_id"] for r in rows}
        self.assertEqual(vids, {"synthetic-a", "synthetic-b"})
        self.assertEqual(registry.validate("frames", rows), [])

    def test_01_topology_nodes_and_revisit(self):
        rows = registry.nodes(self.ctx.run_dir)
        self.assertEqual(len(rows), 240)
        self.assertTrue(all(r["assigned"] for r in rows))
        summary = json.loads((self.ctx.run_dir / "01_topology" / "map_summary.json")
                             .read_text(encoding="utf-8"))
        va = next(v for v in summary["videos"] if v["video_id"] == "synthetic-a")
        self.assertGreaterEqual(va["n_nodes"], 2)
        self.assertGreaterEqual(va["revisit_nodes"], 1)  # 미러 재방문 모사 확인

    def test_02_tracks_two_for_revisit_one_for_single(self):
        ta = registry.tracks(self.ctx.run_dir, "synthetic-a")
        tb = registry.tracks(self.ctx.run_dir, "synthetic-b")
        self.assertEqual(len(ta), 2)
        self.assertEqual(len(tb), 1)
        for t in ta + tb:
            self.assertTrue(t["nodes"], "track은 노드 집합을 가져야 함")
            self.assertTrue(Path(t["emb_path"]).exists())

    def test_02_tracks_share_node_on_revisit(self):
        ta = registry.tracks(self.ctx.run_dir, "synthetic-a")
        self.assertEqual(set(ta[0]["nodes"]) & set(ta[1]["nodes"]),
                         set(ta[0]["nodes"]) | set(ta[1]["nodes"]))

    def test_03_geometry_outputs_and_efficiency(self):
        eff = registry.read_jsonl(self.ctx.run_dir / "03_geometry" / "efficiency.jsonl")
        self.assertEqual(len(eff), 3)
        for e in eff:
            self.assertLessEqual(e["processed_ratio"], 1.0)
            self.assertGreaterEqual(e["n_selected"], 1)
            ply = self.ctx.run_dir / "03_geometry" / e["video_id"] \
                / e["track_id"].split(":")[1] / "local.ply"
            self.assertTrue(ply.exists(), f"missing {ply}")

    def test_03_geometry_scopes_tracks_to_config_videos(self):
        # #55: 부분집합 시드 변형 — track 레지스트리에는 스코프 밖 비디오
        # (b0 실측: realcolon)의 트랙이 남지만 config videos 가 실행 범위를
        # 정한다. synthetic-b 는 유닛에서 제외되어야 한다.
        import shutil
        import yaml
        copy_dir = self.ctx.run_dir.parent / "mock-it-scoped"
        shutil.copytree(self.ctx.run_dir, copy_dir)
        cfgp = copy_dir / "config.yaml"
        cfg = yaml.safe_load(cfgp.read_text(encoding="utf-8"))
        cfg["videos"] = [v for v in cfg.get("videos", [])
                         if v.get("video_id") == "synthetic-a"]
        cfgp.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                        encoding="utf-8")
        shutil.rmtree(copy_dir / "03_geometry")
        try:
            ctx2 = cfgmod.open_run(copy_dir)
            scoped = scoped_tracks(ctx2)
            self.assertEqual({t["video_id"] for t in scoped}, {"synthetic-a"})
            self.assertEqual(len(scoped), 2)  # synthetic-a track 2개만
            s03_geometry.run(ctx2, force=True)
            eff = registry.read_jsonl(copy_dir / "03_geometry" / "efficiency.jsonl")
            self.assertEqual({e["video_id"] for e in eff}, {"synthetic-a"})
            self.assertEqual(len(eff), 2)
            on_disk = {p.name for p in (copy_dir / "03_geometry").iterdir()
                       if p.is_dir()}
            self.assertEqual(on_disk, {"synthetic-a"})
        finally:
            shutil.rmtree(copy_dir, ignore_errors=True)

    def test_scoped_tracks_legacy_no_videos_returns_all(self):
        # videos 미기재(레거시) config 는 전체 트랙 — 스코프 규칙이 기존
        # run 의 동작을 바꾸지 않는다.
        import shutil
        import yaml
        copy_dir = self.ctx.run_dir.parent / "mock-it-noscope"
        shutil.copytree(self.ctx.run_dir, copy_dir)
        cfgp = copy_dir / "config.yaml"
        cfg = yaml.safe_load(cfgp.read_text(encoding="utf-8"))
        cfg.pop("videos", None)
        cfgp.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                        encoding="utf-8")
        try:
            ctx2 = cfgmod.open_run(copy_dir)
            self.assertEqual(len(scoped_tracks(ctx2)), 3)  # a 2 + b 1 전체
        finally:
            shutil.rmtree(copy_dir, ignore_errors=True)

    def test_04_identity_auto_merge_on_revisit(self):
        cands = registry.merge_candidates(self.ctx.run_dir)
        self.assertEqual(len(cands), 1)  # synthetic-a 의 두 track 쌍만
        self.assertEqual(cands[0]["decision"], "auto")
        lesions = registry.lesions(self.ctx.run_dir)
        merged = [l for l in lesions if l["n_tracks"] == 2]
        self.assertEqual(len(merged), 1)
        self.assertEqual(len(lesions), 2)  # a: 1(통합), b: 1(단일)
        queue = self.ctx.run_dir / "04_lesion_db" / "review_queue.csv"
        self.assertTrue(queue.exists())

    def test_05_report_and_metrics(self):
        metrics = json.loads((self.ctx.run_dir / "05_report" / "metrics.json")
                             .read_text(encoding="utf-8"))
        self.assertTrue(metrics["mock"])
        self.assertEqual(metrics["totals"]["n_videos"], 2)
        self.assertEqual(metrics["totals"]["auto_merges"], 1)
        report = (self.ctx.run_dir / "05_report" / "report.md").read_text(encoding="utf-8")
        self.assertIn("목 모드", report)
        self.assertIn("synthetic-a", report)

    def test_05_report_pending_topology(self):
        # s01 미실행(가중치 확보 전) 방어 — map_summary 없이도 집계 진행·명시(#30)
        import shutil
        copy_dir = self.ctx.run_dir.parent / "mock-it-notopo"
        shutil.copytree(self.ctx.run_dir, copy_dir)
        mp = copy_dir / "01_topology" / "map_summary.json"
        mp.rename(mp.with_name("map_summary.json.bak"))
        try:
            ctx2 = cfgmod.open_run(copy_dir)
            s05_report.run(ctx2, force=True)
            metrics = json.loads((copy_dir / "05_report" / "metrics.json")
                                 .read_text(encoding="utf-8"))
            self.assertTrue(metrics["topology_pending"])
            self.assertTrue(all(v["n_nodes"] is None and v["revisit_nodes"] is None
                                for v in metrics["per_video"]))
            report = (copy_dir / "05_report" / "report.md").read_text(encoding="utf-8")
            self.assertIn("위상 스테이지 보류", report)
            self.assertIn("synthetic-a", report)  # 나머지 표는 그대로
        finally:
            shutil.rmtree(copy_dir, ignore_errors=True)

    def test_05_report_t3_placeholder_without_classification(self):
        # t3_classification.json 부재 시 기존 플레이스홀더 유지(#36 계약)
        metrics = json.loads((self.ctx.run_dir / "05_report" / "metrics.json")
                             .read_text(encoding="utf-8"))
        self.assertEqual(metrics["t3_qualitative_notes"],
                         ["국소 3D 사례·실패 사례 분류는 실제 엔진 확정 후 수행"])

    def test_05_report_t3_section_with_classification(self):
        # classify_t3 산출물이 있으면 노트·보고서 T3 섹션에 반영(#36)
        import shutil
        copy_dir = self.ctx.run_dir.parent / "mock-it-t3"
        shutil.copytree(self.ctx.run_dir, copy_dir)
        (copy_dir / "03_geometry" / "t3_classification.json").write_text(json.dumps({
            "summary": {"n_tracks": 3, "n_ok": 2, "n_flagged": 1,
                        "flag_counts": {"blur_risk": 1}},
            "tracks": [{"track_id": "synthetic-a:track_0001", "video_id": "synthetic-a",
                        "category": "blur_risk", "quality": {"sharpness_p10": 0.05},
                        "ply": {"n_points": 1234}, "n_keyframes": 3}],
        }, ensure_ascii=False), encoding="utf-8")
        try:
            ctx2 = cfgmod.open_run(copy_dir)
            s05_report.run(ctx2, force=True)
            metrics = json.loads((copy_dir / "05_report" / "metrics.json")
                                 .read_text(encoding="utf-8"))
            self.assertTrue(any("플래그 1" in n for n in metrics["t3_qualitative_notes"]))
            report = (copy_dir / "05_report" / "report.md").read_text(encoding="utf-8")
            self.assertIn("T3 정성", report)
            self.assertIn("blur_risk", report)
        finally:
            shutil.rmtree(copy_dir, ignore_errors=True)

    def test_06_depth_eval_mock_skips_synthetic(self):
        # 목 실행: GT depth 데이터셋 없음 → 요약은 남기되 평가 0건·사유 명시
        summary = json.loads((self.ctx.run_dir / "06_depth_eval" / "depth_eval_summary.json")
                             .read_text(encoding="utf-8"))
        self.assertEqual(summary["n_videos_evaluated"], 0)
        self.assertTrue(summary["notes"])
        self.assertNotIn("overall", summary)
        # 보고서는 빈 정량을 반영하지 않는다(미실행과 동일 취급)
        metrics = json.loads((self.ctx.run_dir / "05_report" / "metrics.json")
                             .read_text(encoding="utf-8"))
        self.assertIsNone(metrics["t1_quantitative"])


if __name__ == "__main__":
    unittest.main()
