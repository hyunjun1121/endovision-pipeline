"""유닛별 자식 프로세스 격리 계약 — 2026-10-14 s02 워커 무출력 사망 대응.

실측 배경: s02 풀에서 워커가 트레이스백 없이 신호 사망(마지막 기록은 직전
유닛의 완료 줄) — 워커 프로세스가 통째로 죽어 남은 유닛이 고아가 됐다.
격리 후 계약:
- 유닛 자식이 신호로 죽으면(rc<0) 워커가 <unit>.failed.json 에 detail
  (SIGSEGV 등) 을 기록하고 다음 유닛을 계속한다(워커 rc=0 유지).
- 성공 시 failed.json 흔적은 제거되고 result+done 계약은 종전과 동일.
- dispatch 의 미완료 RuntimeError 가 유닛별 실패 상세를 나른다 —
  failed.json 이 있으면 유닛 크래시, 없으면 워커 사망으로 구분된다.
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
    mod = types.ModuleType("endovision.stages._fake_iso_stage")

    def pool_unit(run, unit):
        calls.append(unit["id"])
        return {"ok": unit["id"]}

    mod.pool_unit = pool_unit
    return mod


class _ChildProc:
    def __init__(self, rc):
        self._rc = rc

    def wait(self):
        return self._rc

    def poll(self):
        return self._rc


def _popen_router(crash_units: set):
    """--unit 자식 흉내 — crash_units 유닛은 done 없이 신호 rc(-11) 로 사망."""
    def fake_popen(cmd, **k):
        unit_p = Path(cmd[cmd.index("--unit") + 1])
        spec = json.loads(unit_p.read_text(encoding="utf-8"))
        uid = spec["unit"]["id"]
        if uid in crash_units:
            return _ChildProc(-11)
        fake = sys.modules[spec["stage_module"]]
        from endovision import config as _cfg
        run = _cfg.open_run(spec["run_dir"])
        result = fake.pool_unit(run, spec["unit"])
        (unit_p.parent / f"{uid}.result.json").write_text(
            json.dumps(result), encoding="utf-8")
        (unit_p.parent / f"{uid}.done").write_text("{}", encoding="utf-8")
        return _ChildProc(0)
    return fake_popen


class TestWorkerUnitIsolation(unittest.TestCase):
    def _run_worker(self, root: Path, units, crash_units):
        calls = []
        fake = _fake_module(calls)
        pdir = root / "02_lesion" / "_pool"
        pdir.mkdir(parents=True, exist_ok=True)
        spec = {"run_dir": str(root),
                "stage_module": "endovision.stages._fake_iso_stage",
                "stage_name": "s02_lesion", "stage_dir_name": "02_lesion",
                "units": units}
        spec_p = pdir / "worker_0_spec.json"
        spec_p.write_text(json.dumps(spec), encoding="utf-8")
        argv = ["endovision.parallel", "--spec", str(spec_p)]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.dict(sys.modules,
                                {"endovision.stages._fake_iso_stage": fake}), \
                mock.patch("endovision.config.open_run",
                           lambda rd: types.SimpleNamespace(run_dir=Path(rd))), \
                mock.patch.object(parallel.subprocess, "Popen",
                                  _popen_router(crash_units)):
            rc = parallel.worker_main()
        return rc, calls, pdir

    def test_crashed_unit_recorded_and_worker_continues(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            units = [{"id": "t1"}, {"id": "t2"}]
            rc, calls, pdir = self._run_worker(root, units, crash_units={"t1"})
            self.assertEqual(rc, 0)                      # 워커는 생존
            self.assertEqual(calls, ["t2"])              # 죽은 유닛은 실행 안 됨
            self.assertFalse((pdir / "t1.done").exists())
            self.assertTrue((pdir / "t2.done").exists())
            failed = json.loads(
                (pdir / "t1.failed.json").read_text(encoding="utf-8"))
            self.assertEqual(failed["rc"], -11)
            self.assertIn("SIGSEGV", failed["detail"])

    def test_success_clears_stale_failed_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdir = root / "02_lesion" / "_pool"
            pdir.mkdir(parents=True)
            (pdir / "t1.failed.json").write_text(
                json.dumps({"rc": -11, "detail": "SIGSEGV(rc=-11)"}),
                encoding="utf-8")
            rc, _, pdir = self._run_worker(root, [{"id": "t1"}], crash_units=set())
            self.assertEqual(rc, 0)
            self.assertTrue((pdir / "t1.done").exists())
            self.assertFalse((pdir / "t1.failed.json").exists())


class TestUnitRunner(unittest.TestCase):
    def test_writes_result_and_done(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls = []
            fake = _fake_module(calls)
            pdir = root / "02_lesion" / "_pool"
            pdir.mkdir(parents=True)
            uspec = {"run_dir": str(root),
                     "stage_module": "endovision.stages._fake_iso_stage",
                     "stage_name": "s02_lesion", "stage_dir_name": "02_lesion",
                     "unit": {"id": "u1"}}
            up = pdir / "u1.unit.json"
            up.write_text(json.dumps(uspec), encoding="utf-8")
            argv = ["endovision.parallel", "--unit", str(up)]
            with mock.patch.object(sys, "argv", argv), \
                    mock.patch.dict(
                        sys.modules,
                        {"endovision.stages._fake_iso_stage": fake}), \
                    mock.patch("endovision.config.open_run",
                               lambda rd: types.SimpleNamespace(
                                   run_dir=Path(rd))):
                rc = parallel.unit_runner_main()
            self.assertEqual(rc, 0)
            self.assertEqual(calls, ["u1"])
            self.assertTrue((pdir / "u1.result.json").exists())
            self.assertTrue((pdir / "u1.done").exists())


class TestDispatchFailureDetail(unittest.TestCase):
    def test_raise_includes_signal_and_worker_death_distinction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sdir = root / "02_lesion"
            pdir = sdir / "_pool"
            pdir.mkdir(parents=True)
            (pdir / "t1.failed.json").write_text(
                json.dumps({"rc": -11, "detail": "SIGSEGV(rc=-11)"}),
                encoding="utf-8")
            units = [{"id": "t1"}, {"id": "t2"}]   # 둘 다 미완료로 끝남
            cfg = {"compute": {"devices": "0", "workers_per_gpu": 1}}
            with mock.patch.object(parallel.subprocess, "Popen",
                                   lambda *a, **k: _ChildProc(0)):
                with self.assertRaises(RuntimeError) as cm:
                    parallel.dispatch(cfg, sdir, root / "run", "s02_lesion",
                                      units, "s02_lesion")
            msg = str(cm.exception)
            self.assertIn("SIGSEGV(rc=-11)", msg)      # t1: 유닛 크래시 기록분
            self.assertIn("failed.json 없음", msg)     # t2: 워커 사망 추정분


if __name__ == "__main__":
    unittest.main()
