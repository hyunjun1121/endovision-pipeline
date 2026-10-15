"""병렬 풀 force 계약 — #50 실측 회귀 방지.

50 b2 s03 실측: 부모는 force 로 pending 을 골라도 워커가 남아 있는 마커만
보고 스킵해 --force 재실행이 1.5s 짜리 조용한 no-op 이 됐다. 워커 force
전파와 부모 마커 선삭제(크래시 시 미완료로 드러나게)를 계약으로 고정한다.
"""

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from endovision import parallel  # noqa: E402


def _fake_module(calls):
    mod = types.ModuleType("endovision.stages._fake_pool_stage")

    def pool_unit(run, unit):
        calls.append(unit["id"])
        return {"eff_row": {"track_id": unit["id"]}}

    mod.pool_unit = pool_unit
    return mod


def _fake_unit_child(cmd, **k):
    """--unit 자식 흉내(성공 경로) — 가짜 스테이지 모듈로 result+done 기록.
    2026-10-14 유닛 격리 이후 워커는 유닛을 자식으로 띄우므로 테스트도 이를 흉내낸다."""
    unit_p = Path(cmd[cmd.index("--unit") + 1])
    spec = json.loads(unit_p.read_text(encoding="utf-8"))
    fake = sys.modules[spec["stage_module"]]

    class _P:
        def wait(self):
            try:
                from endovision import config as _cfg
                run = _cfg.open_run(spec["run_dir"])
                result = fake.pool_unit(run, spec["unit"])
                uid = spec["unit"]["id"]
                (unit_p.parent / f"{uid}.result.json").write_text(
                    json.dumps(result), encoding="utf-8")
                (unit_p.parent / f"{uid}.done").write_text("{}", encoding="utf-8")
                return 0
            except Exception:
                return 1

    return _P()


class TestWorkerForce(unittest.TestCase):
    """worker_main — spec 의 force 를 존중해 완료 마커를 무시한다."""

    def _run_worker(self, root: Path, force):
        calls = []
        fake = _fake_module(calls)
        pdir = root / "03_geometry" / "_pool"
        pdir.mkdir(parents=True)
        (pdir / "t1.done").write_text("{}", encoding="utf-8")
        # run_dir = root — 워커의 sdir 는 run_dir/stage_dir_name 이라 같은
        # 03_geometry 를 가리켜야 마커·result 를 공유한다.
        spec = {"run_dir": str(root),
                "stage_module": "endovision.stages._fake_pool_stage",
                "stage_name": "s03_geometry", "stage_dir_name": "03_geometry",
                "units": [{"id": "t1"}]}
        if force is not None:
            spec["force"] = force
        spec_p = pdir / "spec.json"
        spec_p.write_text(json.dumps(spec), encoding="utf-8")
        argv = ["endovision.parallel", "--spec", str(spec_p)]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.dict(sys.modules,
                                {"endovision.stages._fake_pool_stage": fake}), \
                mock.patch("endovision.config.open_run",
                           lambda rd: types.SimpleNamespace(run_dir=Path(rd))), \
                mock.patch.object(parallel.subprocess, "Popen", _fake_unit_child):
            rc = parallel.worker_main()
        return rc, calls, pdir

    def test_force_reruns_done_unit(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, calls, pdir = self._run_worker(Path(tmp), True)
            self.assertEqual(rc, 0)
            self.assertEqual(calls, ["t1"])  # 마커가 있어도 force 면 재실행
            self.assertTrue((pdir / "t1.result.json").exists())

    def test_no_force_skips_done_unit(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, calls, _ = self._run_worker(Path(tmp), False)
            self.assertEqual(rc, 0)
            self.assertEqual(calls, [])  # 기존 이어받기 계약 유지

    def test_spec_without_force_keeps_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, calls, _ = self._run_worker(Path(tmp), None)  # 구버전 spec 호환
            self.assertEqual(rc, 0)
            self.assertEqual(calls, [])


class TestDispatchForce(unittest.TestCase):
    """dispatch — force 시 대상 마커를 먼저 지우고 spec 에 force 를 실어 보낸다."""

    def test_force_clears_stale_markers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sdir = root / "03_geometry"
            pdir = sdir / "_pool"
            pdir.mkdir(parents=True)
            (pdir / "t1.done").write_text("{}", encoding="utf-8")
            units = [{"id": "t1", "weight": 1.0}]
            cfg = {"compute": {"devices": "0", "workers_per_gpu": 1}}
            spawn = []

            class FakeProc:
                def wait(self):
                    return 0

                def poll(self):
                    return 0

            def fake_popen(*a, **k):
                spawn.append(a)
                return FakeProc()

            with mock.patch.object(parallel.subprocess, "Popen", fake_popen):
                # 가짜 워커는 마커를 다시 만들지 않는다 — 선삭제 증명으로
                # 미완료 RuntimeError 가 떠야 한다(조용한 완료 위장 차단).
                with self.assertRaises(RuntimeError):
                    parallel.dispatch(cfg, sdir, root / "run", "s03_geometry",
                                      units, "s03_geometry", force=True)
            self.assertFalse((pdir / "t1.done").exists())
            self.assertEqual(len(spawn), 1)
            spec = json.loads((pdir / "worker_0_spec.json").read_text(encoding="utf-8"))
            self.assertTrue(spec["force"])

    def test_not_force_with_done_marker_short_circuits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sdir = root / "03_geometry"
            pdir = sdir / "_pool"
            pdir.mkdir(parents=True)
            (pdir / "t1.done").write_text("{}", encoding="utf-8")
            (pdir / "t1.result.json").write_text('{"eff_row": {}}', encoding="utf-8")
            units = [{"id": "t1", "weight": 1.0}]
            cfg = {"compute": {"devices": "0", "workers_per_gpu": 1}}
            with mock.patch.object(parallel.subprocess, "Popen") as popen:
                res = parallel.dispatch(cfg, sdir, root / "run", "s03_geometry",
                                        units, "s03_geometry", force=False)
            popen.assert_not_called()
            self.assertIn("t1", res)


if __name__ == "__main__":
    unittest.main()
