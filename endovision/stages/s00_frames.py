"""스테이지 00 — 프레임 전개 + 품질점수 (frame registry).

입력: config videos → 데이터셋 manifest.
출력: 00_frames/frame_registry.jsonl, manifest.json,
      00_frames/<video_id>/frame_%06d.jpg (영상 파일 입력·리사이즈 시만).
계약: {frame_id, video_id, idx, path, width, height, sharpness, specular}
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2

from .. import registry
from ..datasets.manifest import build_manifest
from ..features import sharpness, specular_ratio
from . import common


def run(run, force: bool = False) -> dict:
    stage_dir = run.stage_dir("s00_frames")
    entries, errors = build_manifest(run.cfg)
    if not entries:
        raise RuntimeError("실행 가능한 비디오 없음:\n  " + "\n  ".join(errors))

    stride = int(run.cfg.get("frames", {}).get("stride", 1))
    max_side = int(run.cfg.get("frames", {}).get("max_side", 0))
    rows: list[dict] = []

    for entry in entries:
        vid = entry["video_id"]
        # per-video stride(t2 전체 검사 등) — 없으면 전역 값. src_idx 는 원본 순번.
        st = int(entry.get("stride", stride))
        if entry["kind"] == "video":
            frame_paths = _extract_video(entry, stage_dir / vid, st, max_side)
        else:
            # frames_dir: frames/ 하위 배치(polypgen_run — manifest 계약).
            # 직접 배치 데이터셋은 기록 없음 → path 그대로.
            root = Path(entry.get("frames_dir", entry["path"]))
            frame_paths = [root / f for f in entry["frames"][::st]]

        for out_idx, fp in enumerate(frame_paths):
            img = common.read_frame(fp)
            rows.append({
                "frame_id": f"{vid}:{out_idx:06d}",
                "video_id": vid,
                "idx": out_idx,
                "src_idx": out_idx * st,
                "path": str(fp),
                "width": int(img.shape[1]),
                "height": int(img.shape[0]),
                "sharpness": round(sharpness(img), 4),
                "specular": round(specular_ratio(img), 4),
            })

    errs = registry.validate("frames", rows)
    if errs:
        raise RuntimeError(f"frame registry 스키마 오류: {errs[:3]}")
    n = registry.write_jsonl(stage_dir / "frame_registry.jsonl", rows)
    (stage_dir / "manifest.json").write_text(
        json.dumps({"entries": entries, "errors": errors}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    return {"n_frames": n, "n_videos": len(entries), "manifest_errors": errors}


def _extract_video(entry: dict, out_dir: Path, stride: int, max_side: int) -> list[Path]:
    """비디오 파일 → 프레임 PNG 추출(stride·리사이즈 적용)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(entry["path"])
    paths: list[Path] = []
    src_idx = 0
    out_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if src_idx % stride == 0:
            if max_side > 0:
                h, w = frame.shape[:2]
                scale = max_side / max(h, w)
                if scale < 1.0:
                    frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
            p = out_dir / f"frame_{out_idx:06d}.png"
            cv2.imwrite(str(p), frame)
            paths.append(p)
            out_idx += 1
        src_idx += 1
    cap.release()
    return paths


main = common.stage_cli(run, "s00_frames")

if __name__ == "__main__":
    raise SystemExit(main())
