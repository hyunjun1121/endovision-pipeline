"""SCI 구성 검증(#44) — include 체인·변형 파생·프롬프트 사전등록 점검.

실데이터·GPU 없이 configs/ 의 정적 계약만 검증한다:
  1) sci_dev / sci_dev_t1 / 변형 7종 해석(include 체인) — videos 집합·override.
     변형이 sci_dev_t1(cecum 단독)에서 파생하는 이유: seed_run 가드는 videos
     집합 일치를 요구 — realcolon 이 B0(mode=all) 엔진 통과에 들어가는
     사고를 구조적으로 차단(#44 설계).
  2) cecum 프롬프트가 sci_dev 와 sci_dev_t1 에서 동일(변형이 '다른 영상'을
     평가하는 사고 방지).
  3) sci_test sigmoid·rectum 프롬프트 기입 상태(공란 시험 실행 방지).
  4) 빈 operator_prompts 비디오가 s02~s07 을 건너뛰고 파이프라인이 끝까지
     살아남는지(목 관통 — v1 cecum_t1_a 편성 계약, s02 프롬프트 없음 스킵).
"""

import importlib.util
import json
import shutil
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
    s05_report, s06_depth_eval, s07_lesion3d_eval,
)


def _load_make_synthetic():
    spec = importlib.util.spec_from_file_location(
        "run_pipeline", CODE_ROOT / "scripts" / "run_pipeline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.make_synthetic


VARIANTS = {
    "sci_dev_b0": [(("selection", "mode"), "all"),
                   (("geometry", "endo3r", "chunk"), 24)],
    "sci_dev_b1": [(("selection", "mode"), "uniform")],
    "sci_dev_b2": [(("geometry", "backend"), "vggt")],
    "sci_dev_budget24": [(("selection", "budget_total"), 24)],
    "sci_dev_budget12": [(("selection", "budget_total"), 12)],
    "sci_dev_budget6": [(("selection", "budget_total"), 6)],
    "sci_dev_budget3": [(("selection", "budget_total"), 3)],
}


class TestSciConfigResolution(unittest.TestCase):
    def test_sci_dev_split(self):
        cfg = cfgmod.load_config("configs/sci_dev.yaml")
        ids = [v["video_id"] for v in cfg["videos"]]
        self.assertEqual(ids, ["c3vdv2-cecum", "c3vd-cecum-v1",
                               "realcolon-1", "realcolon-2"])
        cecum = cfg["videos"][0]
        self.assertEqual([p["frame_idx"] for p in cecum["operator_prompts"]],
                         [268, 345])
        self.assertEqual(cfg["videos"][1]["operator_prompts"], [])  # v1 시트 판독 전
        self.assertTrue(cfg["topology"]["colonmapper"]["localization"]["enabled"])

    def test_variants_resolve_to_cecum_only(self):
        for name, overrides in VARIANTS.items():
            with self.subTest(variant=name):
                cfg = cfgmod.load_config(f"configs/{name}.yaml")
                ids = [v["video_id"] for v in cfg["videos"]]
                self.assertEqual(ids, ["c3vdv2-cecum"],
                                 "변형은 cecum 단독 시드에서 파생(realcolon B0 차단)")
                for path, val in overrides:
                    node = cfg
                    for key in path:
                        node = node[key]
                    self.assertEqual(node, val, f"{name}.{'.'.join(path)} 오버라이드")

    def test_cecum_prompts_identical_across_seed_configs(self):
        dev = cfgmod.load_config("configs/sci_dev.yaml")["videos"][0]
        t1 = cfgmod.load_config("configs/sci_dev_t1.yaml")["videos"][0]
        self.assertEqual(dev["operator_prompts"], t1["operator_prompts"])
        self.assertEqual(dev["path"], t1["path"])

    def test_test_variants_scope(self):
        # #54: b1 은 T1 3족 순수 부분집합 — 남은 항목은 부모와 항목 단위로 동일.
        # #58: b0 는 videos 오버라이드를 제거해 부모 11비디오 전체를 상속
        # (realcolon T2 베이스라인 — 종료 청크 크래시는 #57 확증 후 어댑터
        # _build_chunks 병합으로 해소). b0 run 의 s00/s01/s02 는 시드 복사분이라
        # 11비디오가 이미 존재 — 스코프 확장에 재시딩 불필요.
        parent = cfgmod.load_config("configs/sci_test.yaml")
        pmap = {v["video_id"]: v for v in parent["videos"]}
        for name, mode in (("sci_test_b0", "all"), ("sci_test_b1", "uniform")):
            with self.subTest(variant=name):
                cfg = cfgmod.load_config(f"configs/{name}.yaml")
                ids = [v["video_id"] for v in cfg["videos"]]
                self.assertEqual(cfg["selection"]["mode"], mode)
                self.assertEqual(cfg["identity"]["thresholds"]["auto_merge"],
                                 parent["identity"]["thresholds"]["auto_merge"],
                                 "시험 동결 임계 불변")
                for v in cfg["videos"]:
                    self.assertEqual(v, pmap[v["video_id"]],
                                     f"{name} videos[{v['video_id']}] 부모와 불일치")
                if name == "sci_test_b1":
                    self.assertEqual(
                        ids, ["c3vdv2-sigmoid", "c3vdv2-transverse", "c3vdv2-rectum"],
                        "b1 은 T1 3족만")
                else:
                    self.assertEqual(ids, list(pmap),
                                     "b0 는 부모 11비디오 전체 상속(#58)")

    def test_sci_test_prompts_filled(self):
        cfg = cfgmod.load_config("configs/sci_test.yaml")
        by_id = {v["video_id"]: v for v in cfg["videos"]}
        expect = {"c3vdv2-sigmoid": [278, 306], "c3vdv2-rectum": [30, 60],
                  "c3vdv2-transverse": [0, 381]}
        for vid, frames in expect.items():
            prompts = by_id[vid]["operator_prompts"]
            self.assertEqual([p["frame_idx"] for p in prompts], frames)
            for p in prompts:
                x1, y1, x2, y2 = p["box"]
                self.assertTrue(0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1,
                                f"{vid} 박스 정규화 범위 위반: {p['box']}")


class TestEmptyPromptVideoMock(unittest.TestCase):
    """v1 cecum_t1_a 편성 계약 — 프롬프트 없는 비디오의 기하 전용 스킵 관통."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.data_root = root / "data"
        cls.runs_root = root / "runs"
        _load_make_synthetic()(cls.data_root, n_frames=120, size=(96, 128))
        shutil.copytree(cls.data_root / "synthetic" / "synthetic-a",
                        cls.data_root / "synthetic" / "synthetic-c")

        cfg = cfgmod.load_config("configs/kci_4video_mock.yaml")
        cfg["paths"]["data_root"] = cls.data_root
        cfg["paths"]["runs_root"] = cls.runs_root
        cfg["videos"].append({
            "video_id": "synthetic-c", "dataset": "synthetic", "role": "t2",
            "path": "synthetic/synthetic-c", "prompt_source": "operator_box",
            "operator_prompts": [],
        })
        cls.ctx = cfgmod.init_run("sci-mock-empty", cfg, runs_root=cls.runs_root)
        for fn in (s00_frames.run, s01_topology.run, s02_lesion.run,
                   s03_geometry.run, s04_lesion_db.run,
                   s06_depth_eval.run, s07_lesion3d_eval.run, s05_report.run):
            fn(cls.ctx, force=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_empty_prompt_video_registered_but_trackless(self):
        frames = registry.frames(self.ctx.run_dir, "synthetic-c")
        self.assertEqual(len(frames), 120)          # s00 등록은 됨
        self.assertEqual(registry.tracks(self.ctx.run_dir, "synthetic-c"), [])

    def test_prompted_videos_unaffected(self):
        self.assertEqual(len(registry.tracks(self.ctx.run_dir, "synthetic-a")), 2)
        self.assertEqual(len(registry.tracks(self.ctx.run_dir, "synthetic-b")), 1)

    def test_s07_summary_and_report_survive(self):
        s07 = json.loads((self.ctx.run_dir / "07_lesion3d_eval" / "lesion3d_summary.json")
                         .read_text(encoding="utf-8"))
        self.assertIn("per_video", s07)             # synthetic 은 GT depth 게이트 외부
        self.assertTrue((self.ctx.run_dir / "05_report" / "report.md").exists())


if __name__ == "__main__":
    unittest.main()
