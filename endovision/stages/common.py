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


def scoped_tracks(run) -> list[dict]:
    """config videos 로 트랙 스코프 한정.

    부분집합 시드(#54)는 02_lesion 산출물을 통째로 복사하므로 track 레지스트리에
    config 에 없는 비디오(예: realcolon)의 트랙이 남는다. s03 이 이를 그대로
    유닛화하면 all-frames(B0) 변형이 스코프 밖 장기 트랙까지 엔진에 통과시켜
    워커가 죽는다(#55 실측 — b0 300유닛 미완료·워커 4개 전멸). videos 미기재
    레거시 config 는 기존대로 전체 트랙.
    """
    tracks = registry.tracks(run.run_dir)
    vids = {v.get("video_id") for v in run.videos()}
    if not vids:
        return tracks
    return [t for t in tracks if t.get("video_id") in vids]


def mock_active(cfg: dict, section: str) -> bool:
    return cfg.get(section, {}).get("backend") == "mock"
