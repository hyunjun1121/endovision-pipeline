"""config 모듈 단위 테스트 — 병합·경로 정규화·run 스냅샷 왕복."""

import json
import tempfile
import unittest
from pathlib import Path

import sys
CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from endovision import config as cfgmod  # noqa: E402


class TestDeepMerge(unittest.TestCase):
    def test_override_wins_and_nested_merged(self):
        base = {"a": {"x": 1, "y": 2}, "b": 1}
        over = {"a": {"y": 9}, "b": 2}
        m = cfgmod.deep_merge(base, over)
        self.assertEqual(m, {"a": {"x": 1, "y": 9}, "b": 2})
        # 원본 불변
        self.assertEqual(base["a"]["y"], 2)


class TestLoadConfig(unittest.TestCase):
    def test_mock_config_resolves_paths_and_weights(self):
        cfg = cfgmod.load_config("configs/kci_4video_mock.yaml")
        self.assertEqual(cfg["name"], "kci_4video_mock")
        # default 병합: default 값 승계
        self.assertEqual(cfg["selection"]["min_keyframes"], 3)
        # override: backend
        self.assertEqual(cfg["topology"]["backend"], "mock")
        # 경로 절대화
        self.assertTrue(Path(cfg["paths"]["data_root"]).is_absolute())
        # 가중치 경로 절대화
        self.assertTrue(Path(cfg["lesion"]["sam2"]["ckpt"]).is_absolute())


class TestRunSnapshot(unittest.TestCase):
    def test_init_and_open_run_roundtrip(self):
        cfg = cfgmod.load_config("configs/kci_4video_mock.yaml")
        with tempfile.TemporaryDirectory() as td:
            run = cfgmod.init_run("test-run", cfg, runs_root=td)
            snap = Path(run.run_dir) / "config.yaml"
            state = Path(run.run_dir) / "state.json"
            self.assertTrue(snap.exists() and state.exists())
            run.mark_stage("s00_frames", "done", summary={"n": 1})
            reopened = cfgmod.open_run(run.run_dir)
            self.assertEqual(reopened.cfg["name"], "kci_4video_mock")
            self.assertTrue(reopened.stage_done("s00_frames"))
            self.assertEqual(
                json.loads(state.read_text(encoding="utf-8"))["stages"]["s00_frames"]["summary"],
                {"n": 1})


if __name__ == "__main__":
    unittest.main()
