"""스테이지 공용 유틸 — CLI 래퍼, 프레임 로더, 스테이지 등록."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from .. import registry


def stage_cli(stage_fn, stage_name: str):
    """python -m endovision.stages.s01_topology --run runs/<exp_id> [--force]"""

    def main() -> int:
        ap = argparse.ArgumentParser()
        ap.add_argument("--run", required=True, help="run 디렉터리 (runs/<exp_id>)")
        ap.add_argument("--force", action="store_true")
        args = ap.parse_args()
        from ..config import open_run

        run = open_run(args.run)
        if run.stage_done(stage_name) and not args.force:
            print(f"[{stage_name}] 이미 완료 — 생략 (--force 로 재실행)")
            return 0
        t0 = time.time()
        summary = stage_fn(run, force=args.force)
        run.mark_stage(stage_name, "done", seconds=round(time.time() - t0, 2),
                       summary=summary or {})
        print(f"[{stage_name}] 완료 ({time.time() - t0:.1f}s)")
        return 0

    return main


def read_frame(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"프레임 읽기 실패: {path}")
    return img


def read_mask(path: str | Path) -> np.ndarray | None:
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return None if m is None else (m > 127)


def frames_by_video(run) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for row in registry.frames(run.run_dir):
        out.setdefault(row["video_id"], []).append(row)
    for vid in out:
        out[vid].sort(key=lambda r: r["idx"])
    return out


def nodes_by_frame(run) -> dict[str, dict]:
    return {r["frame_id"]: r for r in registry.nodes(run.run_dir)}


def mock_active(cfg: dict, section: str) -> bool:
    return cfg.get(section, {}).get("backend") == "mock"
