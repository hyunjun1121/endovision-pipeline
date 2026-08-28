"""스테이지 06 — T1 국소 3D 정량 평가 (GT depth 비교).

스모크 5차(2026-08-24, #14 d0433a6)에서 검증한 정량 로직의 stages/ 편입
(metrics.json 노트 "정식 평가는 stages/ 로 편입" 이행). 계약 변경 없음:

  - 대상: GT depth 가 있는 데이터셋(c3vd/c3vdv2) 비디오만. 프레임 레지스트리나
    track과 무관하게 시퀀스 폴더를 직접 스캔 — 엔진 품질 프로토콜은
    파이프라인 전개(stride)·병변 선별과 독립이며 스모크와 동일 채택.
  - 프로토콜: 비디오별 linspace frames_per_video(기본 32) 프레임만 엔진 통과.
  - 지표(프레임별, DUSt3R 계열 up-to-scale 깊이):
      scale = median(GT/pred) (mask GT>1e-6, 유효화소 ≥ min_valid_px)
      AbsRel = mean(|s·pred − GT| / GT)
      RMSE   = sqrt(mean((s·pred − GT)²))   (GT 단위 — c3vdv2 tif는 mm)
      δ<1.25 = mean(max(e/g, g/e) < 1.25)
    요약은 프레임별 값의 중앙값 + scale IQR (스모크 보고와 동일).

출력: 06_depth_eval/depth_eval_summary.json
      06_depth_eval/<video_id>/per_frame.jsonl, engine_stats.json(어댑터)
s05_report 는 이 요약을 t1_quantitative 로 반영한다(있을 때만).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np

from ..adapters import endo3r, vggt
from ..config import resolve_video_path
from ..datasets.manifest import scan_frames_dir
from . import common

# GT depth 가 확인된 데이터셋. realcolon(비디오 박스 GT만)·synthetic은 제외.
# c3vd(v1) depth 단위(스모크 전 판독: raw median 23344)는 미검증 —
# t1 슬롯 확정(2026-08-24)으로 v2만 활성, v1은 예비.
GT_DEPTH_DATASETS = {"c3vd", "c3vdv2"}


def run(run, force: bool = False) -> dict:
    ecfg = run.cfg.get("eval", {})
    n_eval = int(ecfg.get("frames_per_video", 32))
    min_px = int(ecfg.get("min_valid_px", 100))
    backend = run.cfg.get("geometry", {}).get("backend", "endo3r")
    stage_dir = run.stage_dir("s06_depth_eval")

    per_video, notes = [], []
    for video in run.videos():
        vid = video["video_id"]
        if video.get("dataset") not in GT_DEPTH_DATASETS:
            notes.append(f"{vid}: GT depth 없는 데이터셋({video.get('dataset')}) — 평가 제외")
            continue
        seq = resolve_video_path(run.cfg, video)
        if seq is None:
            notes.append(f"{vid}: path 미확정 — 평가 제외")
            continue
        if not seq.exists():
            notes.append(f"{vid}: 경로 없음({seq}) — 평가 제외")
            continue

        frames = [seq / f for f in scan_frames_dir(seq, video["dataset"])]
        idx = np.linspace(0, len(frames) - 1, min(n_eval, len(frames)), dtype=int)
        sel = [frames[int(i)] for i in idx]

        vdir = stage_dir / vid
        vdir.mkdir(parents=True, exist_ok=True)
        if backend == "vggt":
            stats = vggt.reconstruct([str(p) for p in sel], vdir, run.cfg,
                                     seed=run.cfg.get("seed", 0))
        else:
            stats = endo3r.reconstruct([str(p) for p in sel], vdir, run.cfg,
                                       seed=run.cfg.get("seed", 0))
        rows = _evaluate_sequence(vdir, seq, sel, min_px, stats)
        registry_rows = [{
            "frame": r["frame"], "gt": r["gt_file"],
            "scale": round(r["scale"], 4), "absrel": round(r["absrel"], 4),
            "rmse": round(r["rmse"], 2), "d1": round(r["d1"], 4),
            "n_valid_px": r["n_valid_px"],
        } for r in rows]
        (vdir / "per_frame.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in registry_rows),
            encoding="utf-8")
        per_video.append(_video_summary(video, rows, stats, n_eval))

    summary = _overall_summary(per_video, notes, backend, n_eval)
    (stage_dir / "depth_eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _frame_num(name: str) -> int | None:
    """파일명 선두 숫자그룹 → 프레임 번호 (스모크 정산과 동일 매칭 규칙).

    c3vdv2('0000_color') 전제. 선두에 숫자 없는 v1 파일명은 None → 불일치 보고.
    """
    m = re.match(r"(\d+)", name)
    return int(m.group(1)) if m else None


def _load_gt_depth(path: Path) -> np.ndarray:
    """GT depth 로드 → (H,W) float64. tif(c3vdv2, mm) 우선, png/npy 확장 확보."""
    import tifffile

    if path.suffix.lower() in {".tif", ".tiff"}:
        g = tifffile.imread(str(path)).astype(np.float64)
    elif path.suffix.lower() == ".npy":
        g = np.load(path).astype(np.float64)
    else:
        g = cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.float64)
    return g[..., 0] if g.ndim == 3 else g


def _load_pred_depth(path: Path) -> np.ndarray:
    d = np.load(path).astype(np.float64)
    if d.ndim == 3:
        d = d[..., 0] if d.shape[-1] <= 4 else d[0]
    return d


def _eval_pair(pred: np.ndarray, gt: np.ndarray, min_valid_px: int) -> dict | None:
    """up-to-scale pred 를 GT 에 중앙값 스케일 정렬해 평가 (스모크 5차 동일식)."""
    if gt.shape != pred.shape:
        gt = cv2.resize(gt, (pred.shape[1], pred.shape[0]), interpolation=cv2.INTER_LINEAR)
    m = gt > 1e-6
    if m.sum() < min_valid_px:
        return None
    s = float(np.median(gt[m] / np.maximum(pred[m], 1e-9)))
    e = pred * s
    r = np.maximum(e[m] / gt[m], gt[m] / e[m])
    return {
        "scale": s,
        "absrel": float(np.mean(np.abs(e[m] - gt[m]) / gt[m])),
        "rmse": float(np.sqrt(np.mean((e[m] - gt[m]) ** 2))),
        "d1": float(np.mean(r < 1.25)),
        "n_valid_px": int(m.sum()),
    }


def _evaluate_sequence(vdir: Path, seq: Path, sel: list[Path], min_px: int,
                       stats: dict | None = None) -> list[dict]:
    """어댑터가 내민 depth npy ↔ GT(depth/).

    depth npy 위치는 stats["depth_dir"](어댑터가 보고) 우선, 없으면 Endo3R
    레거시 경로(<vdir>/_endo3r_out/_input/depth — #14 스모크 산출 규약).
    """
    depth_dir = (Path(stats["depth_dir"]) if stats and stats.get("depth_dir")
                 else vdir / "_endo3r_out" / "_input" / "depth")
    gt_map = {}
    for p in (seq / "depth").glob("*"):
        k = _frame_num(p.name)
        if k is not None:
            gt_map[k] = p
    rows, misses = [], []
    for f in sel:
        k = _frame_num(f.name)
        pred_f = depth_dir / (f.stem + ".npy")
        if k is None or k not in gt_map or not pred_f.exists():
            misses.append(f.name)
            continue
        pred = _load_pred_depth(pred_f)
        gt = _load_gt_depth(gt_map[k])
        m = _eval_pair(pred, gt, min_px)
        if m is None:
            misses.append(f.name)
            continue
        rows.append({"frame": f.name, "gt_file": gt_map[k].name, **m})
    if misses:
        (vdir / "match_misses.json").write_text(json.dumps(
            {"unmatched": misses}, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


def _video_summary(video: dict, rows: list[dict], stats: dict, n_eval: int) -> dict:
    out = {
        "video_id": video["video_id"], "dataset": video.get("dataset"),
        "role": video.get("role"), "path": video.get("path"),
        "n_selected": n_eval, "n_evaluated": len(rows),
        "mock": bool(stats.get("mock")), "engine": stats.get("engine"),
        "gt_unit": "mm (c3vdv2 depth tif, #14 실측)" if video.get("dataset") == "c3vdv2" else None,
    }
    if rows:
        out.update({
            "absrel_median": round(float(np.median([r["absrel"] for r in rows])), 4),
            "rmse_median": round(float(np.median([r["rmse"] for r in rows])), 2),
            "d1_median": round(float(np.median([r["d1"] for r in rows])), 4),
            "scale_median": round(float(np.median([r["scale"] for r in rows])), 2),
            "scale_iqr": round(float(np.percentile([r["scale"] for r in rows], 75)
                                     - np.percentile([r["scale"] for r in rows], 25)), 2),
        })
    return out


def _overall_summary(per_video: list[dict], notes: list[str], backend: str,
                     n_eval: int) -> dict:
    all_rows_sources = [v for v in per_video if v.get("absrel_median") is not None]
    summary = {
        "protocol": {"frames_per_video": n_eval, "selection": "linspace",
                     "alignment": "per-frame median scale (GT>1e-6)",
                     "source": "스모크 5차(#14) 검증 로직의 stages/ 편입"},
        "backend": backend,
        "mock": all(v.get("mock") for v in per_video) if per_video else False,
        "n_videos_evaluated": len(per_video),
        "per_video": per_video,
        "notes": notes,
    }
    if all_rows_sources:
        summary["overall"] = {
            k: round(float(np.mean([v[k] for v in all_rows_sources])), 4)
            for k in ("absrel_median", "d1_median")}
        summary["overall"]["rmse_median"] = round(
            float(np.mean([v["rmse_median"] for v in all_rows_sources])), 2)
    return summary


main = common.stage_cli(run, "s06_depth_eval")

if __name__ == "__main__":
    raise SystemExit(main())
