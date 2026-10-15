"""다중 GPU 작업단위 풀 — 스폰 프로세스 디바이스 고정·단위 완료 마커·부모 단일 기록.

계약(#46 다중 GPU):
- 유닛 payload 는 JSON 직렬화 가능 — 워커는 run_dir 만으로 상태를 재구성한다.
- 부모(스테이지 run)만 레지스트리·요약을 기록한다. 워커는 유닛 result json 과
  유닛 산출물(자기 유닛 전용 경로)만 쓴다 — 병렬 기록 경쟁이 없다.
- `<unit>.done` 마커는 result 기록 직후 마지막으로 만든다. 재실행 시 완료 유닛은
  스킵되므로 장시간 스테이지도 중단→재실행으로 이어받는다(tmux 운용 계약).
- force 재실행은 워커까지 전파된다(#51 실측 — 부모만 force 를 적용하면 워커가
  남아 있는 마커를 보고 스킵해 재실행이 소식 조용한 no-op 이 된다). force 시
  부모가 대상 마커를 먼저 지운다 — 워커가 죽어도 미완료로 드러난다.
- 워커는 `python -m endovision.parallel --spec <json>` 서브프로세스로 뜨고
  부모가 CUDA_VISIBLE_DEVICES 를 시작 환경으로 고정한다 — torch 초기화 전에
  적용돼 어댑터 코드 수정 없이 디바이스가 분리된다.
- 유닛은 워커의 자식 프로세스로 격리 실행된다(2026-10-14): s02 에서 워커가
  트레이스백 없이 신호 사망하는 사건이 재현되어, 유닛이 죽어도 워커가 rc 를
  `<unit>.failed.json`(음수 rc = 신호: -11 SIGSEGV / -9 SIGKILL) 에 기록하고
  다음 유닛을 계속한다. 성공 경로(result+done 기록) 계약은 불변이며,
  워커 프로세스 자체가 죽은 경우만 failed.json 이 남지 않는다(dispatch 가
  이를 구분 보고한다).
- 워커가 비정상 종료(rc!=0)하면 dispatch 가 해당 슬롯을 남은 유닛으로
  자동 재기동한다(슬롯당 3회 — 2026-10-14): 워커 사망이 반복돼도 전체 GPU
  점유가 유지되고 사망 rc 패턴이 script.log 에 증거로 남는다. 이번 실행
  중 failed.json 을 남긴 유닛은 재기동 분배에서 건너뛴다(과거 실행 기록은
  이번 실행에서 한 번 더 기회를 준다).
- 배분은 무거운 유닛 우선 정렬 후 라운드로빈 — 유닛 소요 편차가 클 때 꼬리
  지연을 줄인다(정확성은 유닛 처리 순서와 무관).
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

_SIGNAL_NAMES = {-6: "SIGABRT", -9: "SIGKILL", -11: "SIGSEGV", -15: "SIGTERM"}
_RESTART_LIMIT = 3   # 워커 슬롯당 감독 재기동 한도
_POLL_SECONDS = 0.5  # 감독 루프 폴링 간격


def _visible_gpus() -> list[str] | None:
    """부모 셸의 CUDA_VISIBLE_DEVICES 목록(물리 번호) — 미설정이면 None.

    CVD 가 걸린 부모 프로세스의 cuda:N 은 이 목록의 N 번째(논리)를 가리키지만,
    워커는 env 를 단일 번호로 교체받아 새 좌표계에서 시작하므로 물리 번호를
    그대로 받아야 같은 GPU 를 가리킨다.
    """
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not cvd:
        return None
    ids = [d.strip() for d in cvd.split(",") if d.strip() != ""]
    return ids or None


def detect_devices(cfg: dict) -> list[str]:
    """compute.devices 해석 — "auto" | 정수(앞쪽 N개) | "0,1,2,3" | 빈 문자열(CPU).

    반환값은 물리 GPU 번호다. 유일한 실사용처가 워커 env(CVD 단일값 교체,
    dispatch)라 논리 번호로 환산하면 워커가 다른 물리 GPU 로 떨어진다
    (#88 실측: 부모 CVD=2,3 + devices "2,3" 에서 논리 "0"·"1" 로 교체된
    워커가 물리 0·1 번 — 타 세션 점유 GPU — 에서 실행돼 6유닛 실패).
    셸 CVD 가 걸려 있으면 설정 물리 번호의 가시성만 검사한다.
    """
    spec = (cfg.get("compute") or {}).get("devices", "auto")
    visible = _visible_gpus()
    if spec is None or spec == "auto":
        try:
            import torch

            n = torch.cuda.device_count() if torch.cuda.is_available() else 0
        except Exception:
            n = 0
        if n == 0:
            try:
                out = subprocess.run(["nvidia-smi", "-L"], capture_output=True,
                                     text=True, timeout=30).stdout
                n = sum(1 for ln in out.splitlines() if ln.startswith("GPU "))
            except Exception:
                n = 0
        if visible:  # nvidia-smi 는 CVD 를 무시하므로 가시 집합(물리)이 전부다
            return list(visible)
        return [str(i) for i in range(max(n, 1))]
    if isinstance(spec, int):
        ids = [str(i) for i in range(spec)] if spec > 0 else [""]
    else:
        ids = [d.strip() for d in str(spec).split(",") if d.strip() != ""]
    if visible:
        for d in ids:
            if d not in visible:
                raise RuntimeError(
                    f"compute.devices '{d}' 가 CUDA_VISIBLE_DEVICES({','.join(visible)}) "
                    "에 없다 — 설정과 실행 환경 좌표계가 어긋났다")
    return ids


def pool_dir(stage_dir: Path) -> Path:
    return stage_dir / "_pool"


def unit_done(stage_dir: Path, unit_id: str) -> bool:
    return (pool_dir(stage_dir) / f"{_safe(unit_id)}.done").exists()


def _safe(unit_id: str) -> str:
    return unit_id.replace("/", "__")


def _partition(units: list[dict], devices: list[str], workers_per_gpu: int
               ) -> list[dict]:
    """무거운 유닛 우선 → 워커 수 W = len(devices)×workers_per_gpu 라운드로빈."""
    n_workers = max(1, len(devices) * max(1, int(workers_per_gpu)))
    ordered = sorted(units, key=lambda u: -float(u.get("weight", 1.0)))
    workers = []
    for i in range(n_workers):
        workers.append({
            "device": devices[i % len(devices)] if devices else "",
            "worker_id": i,
            "units": [u for j, u in enumerate(ordered) if j % n_workers == i],
        })
    return [w for w in workers if w["units"]]


def dispatch(cfg: dict, stage_dir: Path, run_dir: Path, stage_name: str,
             units: list[dict], stage_module: str, force: bool = False,
             log=print) -> dict:
    """유닛을 다중 GPU 워커로 분배 실행 — {unit_id: result} 반환.

    실패(완료 마커 부재)가 하나라도 있으면 RuntimeError — script.log 의
    워커 로그(pool/worker_<i>.log)로 원인을 추적한다. 워커는 유닛 완료
    마커를 남기므로 재실행하면 남은 유닛만 다시 돈다. 반환은 요청 유닛
    전체의 결과(이전 실행 완료분 포함) — 부모 재개 시 병합 원천이 된다.

    감독 재기동: 워커가 rc!=0 로 죽으면 0.5 초 폴링으로 감지해 남은 유닛
    으로 같은 GPU 슬롯을 재기동한다(슬롯당 3회). 워커가 죽어도 카드가
    방치되지 않게 하는 것이 목적이다.
    """
    all_ids = [u["id"] for u in units]
    pending = [u for u in units if force or not unit_done(stage_dir, u["id"])]
    if not pending:
        return _collect(stage_dir, all_ids)
    pdir = pool_dir(stage_dir)
    if force:
        # #51 — 재실행 대상의 마커를 먼저 지운다. 남겨두면 워커 크래시 시
        # 이전 실행의 마커가 완료로 위장한다(50 b2 s03 1.5s no-op 실측).
        for u in pending:
            (pdir / f"{_safe(u['id'])}.done").unlink(missing_ok=True)
    cc = cfg.get("compute") or {}
    devices = detect_devices(cfg)
    workers = _partition(pending, devices, int(cc.get("workers_per_gpu", 1)))
    pdir.mkdir(parents=True, exist_ok=True)
    log(f"[{stage_name}] 풀 실행 — 유닛 {len(pending)}개 × 워커 {len(workers)}개"
        f" (device {sorted({w['device'] for w in workers})})")
    t0 = time.time()
    # 감독 재기동 판정 기준 — dispatch 시작 시점의 failed.json 은 과거 실행
    # 기록(stale)으로 치고 이번 실행에서 한 번 더 돈다. 이번 실행 중 새로
    # 남은 failed.json 만 재기동 분배에서 건너뛴다(반복 크래시 방지).
    stale_failed = {u["id"] for u in units
                    if (pdir / f"{_safe(u['id'])}.failed.json").exists()}

    def _remaining(w: dict) -> list[dict]:
        rem = [u for u in w["units"]
               if force or not unit_done(stage_dir, u["id"])]
        if force:
            return rem
        return [u for u in rem if u["id"] in stale_failed
                or not (pdir / f"{_safe(u['id'])}.failed.json").exists()]

    def _launch(w: dict):
        rem = _remaining(w)
        spec = {"run_dir": str(run_dir), "stage_module": stage_module,
                "stage_name": stage_name, "units": rem,
                # force 재실행은 워커까지 전파 — 워커의 완료 스킵이 force 를
                # 무시하지 않게 한다(#51 실측 — 50 b2 s03 no-op 원인).
                "force": bool(force),
                # 확장 스테이지(expand.*)는 endovision STAGE_KEYS 밖이므로
                # dir 이름을 명시 전달 — 구버전 spec(키 부재)은 기존 동작 유지.
                "stage_dir_name": stage_dir.name}
        spec_p = pdir / f"worker_{w['worker_id']}_spec.json"
        spec_p.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
        env = dict(os.environ)
        if w["device"]:
            # 물리 번호로 교체 — 논리 번호를 주면 워커의 새 좌표계에서
            # 다른 GPU 를 가리킨다(#88).
            env["CUDA_VISIBLE_DEVICES"] = w["device"]
        logf = open(pdir / f"worker_{w['worker_id']}.log", "a", encoding="utf-8")
        p = subprocess.Popen(
            [sys.executable, "-m", "endovision.parallel", "--spec", str(spec_p)],
            cwd=os.getcwd(), env=env, stdout=logf, stderr=subprocess.STDOUT)
        log(f"  worker {w['worker_id']} → GPU {w['device'] or 'cpu'} "
            f"유닛 {len(rem)}개")
        return w, logf, p

    live = [_launch(w) for w in workers]
    restarts = {w["worker_id"]: 0 for w in workers}
    failed = []
    while live:
        still = []
        for w, logf, p in live:
            rc = p.poll()
            if rc is None:
                still.append((w, logf, p))
                continue
            logf.close()
            if rc == 0:
                # 정상 종료 — 완료 못 한 유닛은 실패 기록으로 최종 보고된다.
                continue
            rem = _remaining(w)
            failed.append((w["worker_id"], rc))
            if not rem:
                log(f"  worker {w['worker_id']} 사망(rc={rc}) — 남은 유닛 없음")
            elif restarts[w["worker_id"]] >= _RESTART_LIMIT:
                log(f"  worker {w['worker_id']} 사망(rc={rc}) — 재기동 한도 "
                    f"소진({_RESTART_LIMIT}회) · 남은 유닛 {len(rem)}개는 "
                    "미완료로 집계")
            else:
                restarts[w["worker_id"]] += 1
                log(f"  worker {w['worker_id']} 사망(rc={rc}) — 재기동 "
                    f"{restarts[w['worker_id']]}/{_RESTART_LIMIT} · 남은 유닛 "
                    f"{len(rem)}개")
                still.append(_launch(w))
        live = still
        if live:
            time.sleep(_POLL_SECONDS)
    done_ids = [u for u in all_ids if unit_done(stage_dir, u)]
    missing = [u for u in all_ids if not unit_done(stage_dir, u)]
    rst = {k: v for k, v in restarts.items() if v}
    log(f"[{stage_name}] 풀 완료 {time.time() - t0:.0f}s — 완료 {len(done_ids)}"
        f"/{len(all_ids)} · 실패 워커 {failed or '없음'} · 재기동 {rst or '없음'} · "
        f"미완료 {len(missing)}")
    if missing:
        raise RuntimeError(
            f"{stage_name} 유닛 {len(missing)}개 미완료 — worker 로그 확인: "
            f"{pdir}/worker_*.log · 미완료: {missing} · "
            f"실패 상세: {_failed_details(pdir, missing)}")
    return _collect(stage_dir, done_ids)


def _collect(stage_dir: Path, ids: list[str]) -> dict:
    out = {}
    for uid in ids:
        rp = pool_dir(stage_dir) / f"{_safe(uid)}.result.json"
        if rp.exists():
            out[uid] = json.loads(rp.read_text(encoding="utf-8"))
    return out


def _fail_detail(rc: int) -> str:
    if rc < 0:
        return f"{_SIGNAL_NAMES.get(rc, f'SIG{-rc}')}(rc={rc})"
    return f"rc={rc}"


def _failed_details(pdir: Path, missing: list[str], limit: int = 20) -> list[str]:
    """미완료 유닛의 실패 상세 — failed.json 없음은 워커 사망(기록 주체 소멸)."""
    out = []
    for uid in missing[:limit]:
        fp = pdir / f"{_safe(uid)}.failed.json"
        if fp.exists():
            try:
                d = json.loads(fp.read_text(encoding="utf-8"))
                out.append(f"{uid}: {d.get('detail', '?')}")
                continue
            except Exception:
                pass
        out.append(f"{uid}: failed.json 없음(워커 사망 추정)")
    return out


def _load_spec_stage(spec: dict):
    """spec 공통 복구 — run·스테이지 모듈·stage_dir (worker/유닛 runner 공용)."""
    from .config import open_run

    run = open_run(spec["run_dir"])
    module_name = spec["stage_module"]
    if "." in module_name:
        mod = importlib.import_module(module_name)
    else:
        mod = importlib.import_module(f"endovision.stages.{module_name}")
    if "stage_dir_name" in spec:
        sdir = run.run_dir / spec["stage_dir_name"]
    else:
        sdir = run.stage_dir(spec["stage_name"])
    return run, mod, sdir


def worker_main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    _, _, sdir = _load_spec_stage(spec)
    force = bool(spec.get("force"))
    for unit in spec["units"]:
        uid = unit["id"]
        pdir = pool_dir(sdir)
        marker = pdir / f"{_safe(uid)}.done"
        if not force and marker.exists():
            print(f"[worker] {uid}: 이미 완료 — 스킵", flush=True)
            continue
        uspec_p = pdir / f"{_safe(uid)}.unit.json"
        uspec = {k: v for k, v in spec.items() if k != "units"}
        uspec["unit"] = unit
        uspec_p.write_text(json.dumps(uspec, ensure_ascii=False), encoding="utf-8")
        t0 = time.time()
        # 유닛별 자식 프로세스 격리(2026-10-14) — 유닛이 신호로 죽어도 워커가
        # 살아 기록하고 계속한다. 성공 판정은 자식 rc + done 마커의 양쪽.
        proc = subprocess.Popen(
            [sys.executable, "-m", "endovision.parallel", "--unit", str(uspec_p)],
            cwd=os.getcwd())
        rc = proc.wait()
        if rc == 0 and marker.exists():
            (pdir / f"{_safe(uid)}.failed.json").unlink(missing_ok=True)
            print(f"[worker] {uid}: 완료 {time.time() - t0:.0f}s", flush=True)
        else:
            detail = _fail_detail(rc)
            if rc == 0:
                detail = "rc=0 그러나 done 마커 부재"
            (pdir / f"{_safe(uid)}.failed.json").write_text(
                json.dumps({"rc": rc, "detail": detail}, ensure_ascii=False),
                encoding="utf-8")
            print(f"[worker] {uid}: 실패 {detail} — 워커 생존·다음 유닛 계속",
                  flush=True)
    return 0


def unit_runner_main() -> int:
    """격리 자식 — 단일 유닛 실행·result/done 기록. 예외는 트레이스백(stdout
    상속 → 워커 로그)과 rc=1 로, 신호 사망은 음수 rc 로 부모 워커에 전달된다."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", required=True)
    args = ap.parse_args()
    spec = json.loads(Path(args.unit).read_text(encoding="utf-8"))
    run, mod, sdir = _load_spec_stage(spec)
    unit = spec["unit"]
    pdir = pool_dir(sdir)
    t0 = time.time()
    result = mod.pool_unit(run, unit)
    rp = pdir / f"{_safe(unit['id'])}.result.json"
    rp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    (pdir / f"{_safe(unit['id'])}.done").write_text(
        json.dumps({"seconds": round(time.time() - t0, 1)}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--unit":
        raise SystemExit(unit_runner_main())
    raise SystemExit(worker_main())
