"""워커 감독 재기동 계약 — 2026-10-14 "4장 점유 유지" 대응.

실측 배경: s02 풀에서 워커가 트레이스백 없이 사망해 해당 GPU 가 장시간
방치됐다. 유닛 격리(자식 프로세스)와 함께 워커 레벨 안전망을 둔다:
- 워커가 rc!=0 로 죽으면 남은 유닛으로 같은 슬롯을 재기동(슬롯당 3회).
- 이번 실행 중 새로 남은 failed.json 유닛은 재기동 분배에서 건너뛴다.
- 과거 실행의 failed.json(stale)은 이번 실행에서 한 번 더 돈다.
- 한도 소진 후에도 남으면 최종 미완료 보고(RuntimeError)에 집계된다.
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


class _Proc:
    """이미 종료한 프로세스 흉내 — poll/wait 가 즉시 rc 반환."""

    def __init__(self, rc):
        self._rc = rc

    def wait(self):
        return self._rc

    def poll(self):
        return self._rc


class _WorkingWorker(_Proc):
    """정상 워커 흉내 — 첫 poll 시 자기 spec 의 유닛 전부 result+done 기록.
    spec 파일은 dispatch 가 실제 _pool 안에 쓰므로 그 부모가 곧 pool 디렉터리다."""

    def __init__(self, cmd):
        super().__init__(None)
        self._cmd = cmd

    def poll(self):
        if self._rc is None:
            spec_p = Path(self._cmd[self._cmd.index("--spec") + 1])
            spec = json.loads(spec_p.read_text(encoding="utf-8"))
            for u in spec["units"]:
                (spec_p.parent / f"{u['id']}.result.json").write_text(
                    json.dumps({"ok": u["id"]}), encoding="utf-8")
                (spec_p.parent / f"{u['id']}.done").write_text("{}", encoding="utf-8")
                (spec_p.parent / f"{u['id']}.failed.json").unlink(missing_ok=True)
            self._rc = 0
        return self._rc


class TestSupervision(unittest.TestCase):
    def _dispatch(self, root: Path, units, log=None):
        cfg = {"compute": {"devices": "0", "workers_per_gpu": 1}}
        return parallel.dispatch(cfg, root / "02_lesion", root / "run",
                                 "s02_lesion", units, "s02_lesion",
                                 log=log or (lambda *a: None))

    def test_dead_worker_restarted_and_completes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "02_lesion" / "_pool").mkdir(parents=True)
            launches, logs = [], []

            def fake_popen(cmd, **k):
                launches.append(list(cmd))
                if len(launches) == 1:
                    return _Proc(-9)          # 첫 워커는 즉사(신호)
                return _WorkingWorker(cmd)    # 재기동분은 정상 완료

            with mock.patch.object(parallel.subprocess, "Popen", fake_popen):
                res = self._dispatch(root, [{"id": "t1"}, {"id": "t2"}],
                                     log=logs.append)
            self.assertEqual(len(launches), 2)                 # 재기동 1회
            self.assertTrue(any("재기동 1/3" in m for m in logs))
            self.assertEqual(sorted(res), ["t1", "t2"])        # 전량 완료

    def test_restart_budget_exhausted_reports_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "02_lesion" / "_pool").mkdir(parents=True)
            launches, logs = [], []

            def fake_popen(cmd, **k):
                launches.append(list(cmd))
                return _Proc(-9)              # 항상 즉사

            with mock.patch.object(parallel.subprocess, "Popen", fake_popen):
                with self.assertRaises(RuntimeError) as cm:
                    self._dispatch(root, [{"id": "t1"}, {"id": "t2"}],
                                   log=logs.append)
            self.assertEqual(len(launches), 4)   # 초동 1 + 재기동 3
            self.assertTrue(any("한도" in m for m in logs))
            self.assertIn("failed.json 없음", str(cm.exception))

    def test_new_failed_json_skipped_on_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdir = root / "02_lesion" / "_pool"
            pdir.mkdir(parents=True)
            launches = []

            class _HalfDead(_Proc):
                """t1 유닛 크래시 기록을 남긴 뒤 워커도 사망."""

                def poll(self):
                    if self._rc is None:
                        (pdir / "t1.failed.json").write_text(
                            json.dumps({"rc": -11,
                                        "detail": "SIGSEGV(rc=-11)"}),
                            encoding="utf-8")
                        self._rc = -9
                    return self._rc

            def fake_popen(cmd, **k):
                launches.append(list(cmd))
                if len(launches) == 1:
                    return _HalfDead(None)
                return _WorkingWorker(cmd)

            with mock.patch.object(parallel.subprocess, "Popen", fake_popen):
                with self.assertRaises(RuntimeError) as cm:
                    self._dispatch(root, [{"id": "t1"}, {"id": "t2"}])
            # 재기동 spec 은 이번 실행에서 실패한 t1 을 건너뛴다
            spec2 = json.loads(
                Path(launches[1][launches[1].index("--spec") + 1])
                .read_text(encoding="utf-8"))
            self.assertEqual([u["id"] for u in spec2["units"]], ["t2"])
            self.assertIn("SIGSEGV(rc=-11)", str(cm.exception))  # t1 최종 보고

    def test_stale_failed_json_retried_this_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdir = root / "02_lesion" / "_pool"
            pdir.mkdir(parents=True)
            (pdir / "t1.failed.json").write_text(
                json.dumps({"rc": -11, "detail": "SIGSEGV(rc=-11)"}),
                encoding="utf-8")
            launches = []

            def fake_popen(cmd, **k):
                launches.append(list(cmd))
                if len(launches) == 1:
                    return _Proc(-9)
                return _WorkingWorker(cmd)

            with mock.patch.object(parallel.subprocess, "Popen", fake_popen):
                res = self._dispatch(root, [{"id": "t1"}, {"id": "t2"}])
            # 과거 실행 기록은 재기동 분배에 포함돼 이번 실행에서 만회된다
            spec2 = json.loads(
                Path(launches[1][launches[1].index("--spec") + 1])
                .read_text(encoding="utf-8"))
            self.assertEqual(sorted(u["id"] for u in spec2["units"]),
                             ["t1", "t2"])
            self.assertEqual(sorted(res), ["t1", "t2"])
            self.assertTrue((pdir / "t1.done").exists())
            self.assertFalse((pdir / "t1.failed.json").exists())


if __name__ == "__main__":
    unittest.main()
