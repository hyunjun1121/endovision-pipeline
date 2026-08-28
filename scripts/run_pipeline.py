"""파이프라인 오케스트레이터.

사용 예:
  # 목 관통 실행(데이터·가중치 불필요 — 계약 검증)
  python scripts/run_pipeline.py --config configs/kci_4video_mock.yaml --make-synthetic

  # KCI 본 실행(위크0 자산 확보 후)
  python scripts/run_pipeline.py --config configs/kci_4video.yaml --exp-id kci-4v-001

  # 재개/선택 실행
  python scripts/run_pipeline.py --run runs/kci-4v-001 --stages 2,3 --force

  # T1 국소 3D 정량만 단독 실행(GT depth 데이터셋 대상 — 파이프라인 의존 없음)
  python scripts/run_pipeline.py --config configs/kci_4video.yaml --exp-id kci-t1-eval-002 --stages 6

run 단위 재현성: config 스냅샷 + state.json 으로 재개 가능.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from endovision import config as cfgmod  # noqa: E402
from endovision.stages import (  # noqa: E402
    s00_frames, s01_topology, s02_lesion, s03_geometry, s04_lesion_db,
    s05_report, s06_depth_eval, s07_lesion3d_eval,
)

STAGE_FNS = {
    0: ("s00_frames", s00_frames.run),
    1: ("s01_topology", s01_topology.run),
    2: ("s02_lesion", s02_lesion.run),
    3: ("s03_geometry", s03_geometry.run),
    4: ("s04_lesion_db", s04_lesion_db.run),
    5: ("s05_report", s05_report.run),
    6: ("s06_depth_eval", s06_depth_eval.run),
    7: ("s07_lesion3d_eval", s07_lesion3d_eval.run),
}

# 기본 실행 순서: 번호 순이되 6·7(정량 평가)을 5(보고서) 직전에 둔다 —
# 보고서가 t1_quantitative 를 반영할 수 있게. 보고서는 항상 마지막.
DEFAULT_ORDER = [0, 1, 2, 3, 4, 6, 7, 5]


def make_synthetic(data_root: Path, n_frames: int = 120, size: tuple = (288, 384)) -> None:
    """목 관통용 합성 프레임 생성 — 위상 반전(전/후반 밝기 반전) 이동 병변 디스크.

    위상 구조를 모사: 전반부(삽입상)는 어두운 조명, 후반부(회수상)는 밝은 조명.
    논문 데이터 아님 — 계약 검증 전용.
    """
    import hashlib

    import cv2
    import numpy as np

    for vid in ("synthetic-a", "synthetic-b"):
        d = data_root / "synthetic" / vid
        d.mkdir(parents=True, exist_ok=True)
        h, w = size
        # hash() 는 프로세스마다 달라지므로(해시 랜덤화) 결정론 시드 사용
        seed = int.from_bytes(hashlib.sha256(vid.encode()).digest()[:4], "little")
        rng = np.random.default_rng(seed)
        for i in range(n_frames):
            phase = i / n_frames
            base = np.full((h, w, 3), 40 + int(120 * phase), dtype=np.uint8)  # 조명 변화
            noise = rng.normal(0, 6, (h, w, 1)).astype(np.float32)
            img = np.clip(base.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            # 병변 디스크: 느린 원운동 (두 위상에서 유사 위치 재방문)
            cx = int(w * (0.5 + 0.18 * np.sin(2 * np.pi * phase)))
            cy = int(h * (0.5 + 0.15 * np.cos(2 * np.pi * phase)))
            cv2.circle(img, (cx, cy), int(h * 0.09), (90, 60, 150), -1)
            cv2.circle(img, (cx, cy), int(h * 0.11), (200, 170, 230), 2)
            # 후반부 일부 프레임에 블러(품질 변화 — 선별 알고리즘 자극)
            if 60 <= i < 75 and i % 3 == 0:
                img = cv2.GaussianBlur(img, (9, 9), 0)
            cv2.imwrite(str(d / f"{i:06d}.png"), img)
        print(f"[synthetic] {d} — {n_frames}프레임")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="configs/ 상대 또는 절대경로")
    ap.add_argument("--run", default=None, help="기존 run 디렉터리(재개)")
    ap.add_argument("--exp-id", default=None)
    ap.add_argument("--stages", default=None, help="예: 0,2,3,6 (기본: 전체)")
    ap.add_argument("--until", type=int, default=7)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--make-synthetic", action="store_true",
                    help="목 실행용 합성 프레임 생성 후 진행")
    args = ap.parse_args()

    if args.run:
        run = cfgmod.open_run(args.run)
    else:
        if not args.config:
            ap.error("--config 또는 --run 중 하나 필수")
        cfg = cfgmod.load_config(args.config)
        exp_id = args.exp_id or f"{cfg.get('name', 'run')}-{time.strftime('%Y%m%d-%H%M%S')}"
        run = cfgmod.init_run(exp_id, cfg)
        print(f"[run] {run.run_dir}")

    if args.make_synthetic:
        make_synthetic(Path(run.cfg["paths"]["data_root"]))
        # synthetic 데이터 참조는 config videos.path 가 data/synthetic/... 를 이미 가리킴

    stage_nums = ([int(s) for s in args.stages.split(",")] if args.stages
                  else [n for n in DEFAULT_ORDER if n <= args.until])
    failed = False
    for n in stage_nums:
        name, fn = STAGE_FNS[n]
        if run.stage_done(name) and not args.force:
            print(f"[{name}] 이미 완료 — 생략")
            continue
        t0 = time.time()
        try:
            summary = fn(run, force=args.force)
            run.mark_stage(name, "done", seconds=round(time.time() - t0, 2),
                           summary=summary or {})
            print(f"[{name}] 완료 ({time.time() - t0:.1f}s) {summary or ''}")
        except Exception as e:  # noqa: BLE001 — 스테이지별 오류 명시 보고 후 정지
            run.mark_stage(name, "failed", error=str(e))
            print(f"[{name}] 실패: {e}", file=sys.stderr)
            failed = True
            break
    print(f"[최종] state: {run.run_dir / 'state.json'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
