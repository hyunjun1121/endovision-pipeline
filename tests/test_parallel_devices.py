"""detect_devices 좌표계 계약 — #88 실측 회귀 방지.

83 실측: 부모 셸 CUDA_VISIBLE_DEVICES=2,3 + compute.devices "2,3" 에서
detect_devices 가 가시 집합 내 논리 번호("0","1") 를 반환하고 dispatch 가
그 값으로 워커 env 를 교체하면서, 워커가 물리 0·1 번(타 세션 점유 GPU)에서
실행돼 s01 8유닛 중 6유닛이 실패했다. 반환값의 유일한 실사용처가 워커 env
교체이므로 물리 번호를 반환해야 한다.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from endovision import parallel  # noqa: E402


def _no_cvd_env() -> dict:
    return {k: v for k, v in parallel.os.environ.items()
            if k != "CUDA_VISIBLE_DEVICES"}


class TestDetectDevicesPhysical(unittest.TestCase):
    """CVD 가 걸린 셸에서도 워커 env 에 쓸 물리 번호를 반환한다."""

    def test_spec_ids_stay_physical_under_cvd(self):
        cfg = {"compute": {"devices": "2,3"}}
        with mock.patch.dict(parallel.os.environ,
                             {"CUDA_VISIBLE_DEVICES": "2,3"}):
            self.assertEqual(parallel.detect_devices(cfg), ["2", "3"])

    def test_spec_id_outside_cvd_raises(self):
        cfg = {"compute": {"devices": "0,1"}}
        with mock.patch.dict(parallel.os.environ,
                             {"CUDA_VISIBLE_DEVICES": "2,3"}):
            with self.assertRaises(RuntimeError):
                parallel.detect_devices(cfg)

    def test_auto_under_cvd_returns_visible_physical(self):
        with mock.patch.dict(parallel.os.environ,
                             {"CUDA_VISIBLE_DEVICES": "2,3"}):
            self.assertEqual(parallel.detect_devices({}), ["2", "3"])

    def test_no_cvd_returns_spec_verbatim(self):
        with mock.patch.dict(parallel.os.environ, _no_cvd_env(), clear=True):
            self.assertEqual(
                parallel.detect_devices({"compute": {"devices": "2,3"}}),
                ["2", "3"])

    def test_int_spec_without_cvd(self):
        with mock.patch.dict(parallel.os.environ, _no_cvd_env(), clear=True):
            self.assertEqual(
                parallel.detect_devices({"compute": {"devices": 2}}),
                ["0", "1"])


class TestDispatchWorkerEnvPhysical(unittest.TestCase):
    """dispatch — 워커 env CVD 는 물리 번호로 교체된다(#88 재발 방지)."""

    def test_worker_env_gets_physical_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sdir = root / "01_topology"
            pdir = sdir / "_pool"
            pdir.mkdir(parents=True)
            units = [{"id": "t1", "weight": 1.0}, {"id": "t2", "weight": 1.0}]
            cfg = {"compute": {"devices": "2,3", "workers_per_gpu": 1}}
            seen = []

            def fake_popen(cmd, cwd=None, env=None, stdout=None, stderr=None):
                seen.append(env.get("CUDA_VISIBLE_DEVICES"))
                spec_p = Path(cmd[cmd.index("--spec") + 1])
                spec = json.loads(spec_p.read_text(encoding="utf-8"))
                for u in spec["units"]:
                    (pdir / f"{u['id']}.done").write_text("{}", encoding="utf-8")
                    (pdir / f"{u['id']}.result.json").write_text(
                        "{}", encoding="utf-8")

                class FakeProc:
                    def wait(self):
                        return 0

                    def poll(self):
                        return 0

                return FakeProc()

            with mock.patch.dict(parallel.os.environ,
                                 {"CUDA_VISIBLE_DEVICES": "2,3"}):
                with mock.patch.object(parallel.subprocess, "Popen", fake_popen):
                    parallel.dispatch(cfg, sdir, root / "run", "s01_topology",
                                      units, "s01_topology", force=False)
            # 부모 CVD=2,3 하에서 논리 번호 "0"·"1" 이 아니라 물리 "2"·"3".
            self.assertEqual(sorted(seen), ["2", "3"])


if __name__ == "__main__":
    unittest.main()
