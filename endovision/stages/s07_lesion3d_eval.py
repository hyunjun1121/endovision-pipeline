"""스테이지 07 — T1 병변 구간 3D 오차 평가 (SCI 핵심 그림의 y축).

제안 vs B0/B1/B2 를 같은 프로토콜로 비교하는 병변 중심 지표(s06 이 프레임
전체 depth 품질이라면, s07 은 병변 마스크 영역의 3D 충실도):

  1) 프레임별 병변 점군 RMSE(mm) — 엔진 그리드에서 마스크 픽셀을
     GT·엔진 depth 로 각각 역투영(엔진 intrinsic 사용, 레이 공유)해
     중앙값 스케일 정렬 후 점 단위 RMSE. DUSt3R 계열 pointmap 오차의
     병변 한정 변형 — 포즈·트랙스레이션 불필요(모호성 없음).
  2) 구간 Chamfer(mm) — GT: GT depth+pose(원본 그리드) 월드 점군,
     엔진: 엔진 depth+pose(엔진 그리드) 점군 × 전역 스케일(프레임 스케일
     중앙값). 관측 통합 일관성 — "같은 병변이 한 덩어리로 찍히는가".
     GT pose·GT intrinsic·엔진 pose 가 갖춰진 프레임만.
  3) 상대 자세 오차(°) — 평가 프레임 연속쌍의 상대회전 각오차(엔진 vs GT).

공정성: 각 변형(run)은 자신이 처리한 keyframe(03_geometry/keyframes.json)
에서 평가된다 — 처리량(processed_ratio, efficiency.jsonl)과 함께 읽으면
트레이드오프 곡선의 한 점이 된다. GT 는 평가에만 쓰인다(선택·정체성 미사용).

출력: 07_lesion3d_eval/<video_id>/per_track/<track>.json
      07_lesion3d_eval/lesion3d_summary.json
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from ..config import resolve_video_path
from . import common
from .s06_depth_eval import (GT_DEPTH_DATASETS, _frame_num, _load_gt_depth,
                             _load_pred_depth)


def run(run, force: bool = False) -> dict:
    ecfg = run.cfg.get("eval", {})
    min_px = int(ecfg.get("lesion_min_px", 50))
    max_pts = int(ecfg.get("interval_max_points", 50_000))
    chamfer_n = int(ecfg.get("chamfer_sample", 4000))
    # GT pose 프레임 매핑(행 k = 프레임 번호 k)은 c3vdv2 에서만 검증됨 —
    # v1(276행/552프레임 불일치)은 #41 배치 계약 확정 전 비활성.
    pose_datasets = set(ecfg.get("pose_datasets", ["c3vdv2"]))
    stage_dir = run.stage_dir("s07_lesion3d_eval")
    geo_dir = run.run_dir / "03_geometry"

    per_video, notes = [], []
    for video in run.videos():
        vid = video["video_id"]
        if video.get("dataset") not in GT_DEPTH_DATASETS:
            continue
        seq = resolve_video_path(run.cfg, video)
        if seq is None or not seq.exists():
            notes.append(f"{vid}: 경로 미확정 — 평가 제외")
            continue

        gt_map = {}
        for p in (seq / "depth").glob("*"):
            k = _frame_num(p.name)
            if k is not None:
                gt_map[k] = p
        gt_poses = (load_poses(seq / "pose.txt")
                    if video.get("dataset") in pose_datasets
                    and (seq / "pose.txt").exists() else None)
        k_gt = load_gt_intrinsics(seq, video)

        vdir = stage_dir / vid
        track_dirs = (sorted(d for d in geo_dir.glob(f"{vid}/*") if d.is_dir())
                      if (geo_dir / vid).is_dir() else [])
        track_rows = []
        for tdir in track_dirs:
            kf_p = tdir / "keyframes.json"
            es_p = tdir / "engine_stats.json"
            if not kf_p.exists() or not es_p.exists():
                continue
            kf = json.loads(kf_p.read_text(encoding="utf-8"))
            estats = json.loads(es_p.read_text(encoding="utf-8"))
            if estats.get("skipped_single_frame"):
                continue  # 단일 프레임 트랙 — 엔진 미실행(s03 가드), 평가 제외
            depth_dir = (Path(estats["depth_dir"]) if estats.get("depth_dir")
                         else tdir / "_endo3r_out" / "_input" / "depth")
            eng = load_engine_pose_intrinsic(tdir)  # stem → (K, pose)

            row = _eval_track(run, kf, estats, depth_dir, eng, gt_map, gt_poses,
                              k_gt, min_px, max_pts, chamfer_n)
            if row is not None:
                (vdir / "per_track").mkdir(parents=True, exist_ok=True)
                (vdir / "per_track" / f"{tdir.name}.json").write_text(
                    json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
                if row.get("n_frames_evaluated"):
                    track_rows.append(row)
                else:
                    # 영평가도 기록은 남긴다(#44: 0비디오 원인이 요약에 무흔적)
                    notes.append(f"{vid}/{tdir.name}: 평가 프레임 0 — "
                                 + "; ".join(row.get("misses", [])[:4]))

        if track_rows:
            per_video.append(_video_summary(video, track_rows))

    summary = _overall_summary(per_video, notes,
                               run.cfg.get("geometry", {}).get("backend", "endo3r"),
                               _efficiency_by_video(geo_dir))
    (stage_dir / "lesion3d_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _eval_track(run, kf: dict, estats: dict, depth_dir: Path,
                eng: dict, gt_map: dict, gt_poses: list | None,
                k_gt: np.ndarray | None, min_px: int, max_pts: int,
                chamfer_n: int) -> dict | None:
    """keyframes.json 의 선택 프레임에 대한 병변 구간 평가 (GT 마스크 영역)."""
    vid = kf["track_id"].split(":")[0]
    tlocal = kf["track_id"].split(":")[1]
    masks = run.run_dir / "02_lesion" / "masks" / vid / tlocal
    frames = []
    gt_world, pred_world, scales = [], [], []
    misses = []
    # 엔진 depth npy 색인 — 출력 파일명이 소스 스템과 일치하지 않는 경우를 위한
    # 위치 매칭(개수 일치 시 demo 의 정렬 입력 순서와 대응). 스템 불일치인지
    # npy 자체 부재인지 misses 로 판별된다(#44 전 트랙 영평가 대응).
    sel_rows = kf.get("selected", [])
    npys = sorted(depth_dir.glob("*.npy")) if depth_dir.is_dir() else []
    by_stem = {p.stem: p for p in npys}
    positional = {}
    if npys and len(npys) == len(sel_rows) \
            and not all(Path(s.get("path", "")).stem in by_stem for s in sel_rows):
        positional = dict(zip(sorted(Path(s.get("path", "")).stem for s in sel_rows), npys))
    for sel in sel_rows:
        idx = int(sel["idx"])
        stem = Path(sel.get("path", "")).stem
        mask_p = masks / f"{idx:06d}.png"
        pred_p = by_stem.get(stem) or positional.get(stem)
        if not mask_p.exists():
            misses.append(f"F{idx}: mask 없음")
            continue
        mask = common.read_mask(mask_p)
        if mask is None or not mask.any():
            misses.append(f"F{idx}: 빈 마스크")
            continue
        k = _frame_num(Path(sel.get("path", "x.png")).name)
        gt_p = gt_map.get(k)
        if pred_p is not None and pred_p.exists() and gt_p is not None:
            e = eng.get(stem)
            if e is not None:
                r = eval_frame_lesion_rmse(
                    _load_pred_depth(pred_p), _load_gt_depth(gt_p), mask,
                    e[0], min_px)
                if r is None:
                    misses.append(f"F{idx}: 병변 유효화소 {min_px} 미만")
                else:
                    frames.append({"idx": idx, **r})
                    scales.append(r["scale"])
            else:
                misses.append(f"F{idx}: 엔진 intrinsic 없음(npz {len(eng)}항)")
        else:
            misses.append(f"F{idx}: depth/GT 미매칭(npy {len(npys)}개)")

        # 구간 Chamfer 용 월드 점군 — GT(GT K·pose·원본 그리드)와 엔진(K·pose)
        if k_gt is not None and gt_poses is not None and 0 <= k < len(gt_poses) \
                and k in gt_map:
            gt_d = _load_gt_depth(gt_map[k])
            if gt_d.shape == mask.shape:
                pts = pixel_points(gt_d, k_gt, mask)
                if len(pts):
                    gt_world.append(_apply_pose(pts, gt_poses[k]))
            e = eng.get(stem)
            if e is not None and e[1] is not None \
                    and pred_p is not None and pred_p.exists():
                pred = _load_pred_depth(pred_p)
                h, w = pred.shape
                mr = cv2.resize(mask.astype(np.uint8), (w, h),
                                interpolation=cv2.INTER_NEAREST) > 0
                pts = pixel_points(pred, e[0], mr)
                if len(pts):
                    pred_world.append(_apply_pose(pts, e[1]))

    if not frames:
        # 진단 행 — 평가 0프레임 사유(npy 부재·명 불일치·npz 부재)를 요약 notes 로
        # 승격하기 위해 호출부에 돌려준다(#44 영평가 무흔적 문제).
        return {"track_id": kf["track_id"], "engine": estats.get("engine"),
                "n_frames_evaluated": 0, "n_frames_selected": len(sel_rows),
                "depth_dir": str(depth_dir), "n_depth_npys": len(npys),
                "depth_names_sample": [p.name for p in npys[:3]],
                "engine_npz_entries": len(eng), "misses": misses}
    out = {
        "track_id": kf["track_id"], "selection_mode": kf.get("selection_mode"),
        "engine": estats.get("engine"), "chunked": bool(estats.get("chunked")),
        "n_frames_selected": len(kf.get("selected", [])),
        "n_frames_evaluated": len(frames),
        "rmse_lesion_median": round(float(np.median([f["rmse"] for f in frames])), 2),
        "scale_median": round(float(np.median([f["scale"] for f in frames])), 4),
        "frames": [{k2: (round(v, 4) if isinstance(v, float) else v)
                    for k2, v in f.items()} for f in frames],
    }
    if misses:
        out["misses"] = misses

    # 구간 Chamfer — 전역 스케일(프레임 스케일 중앙값)로 엔진 월드 점군 정렬
    if len(gt_world) >= 2 and len(pred_world) >= 2 and scales:
        g = _subsample(np.concatenate(gt_world, axis=0), max_pts)
        s = float(np.median(scales))
        p = _subsample(np.concatenate(pred_world, axis=0), max_pts) * s
        c = chamfer(g, p, chamfer_n)
        out["interval"] = {"n_gt_points": int(len(np.concatenate(gt_world, axis=0))),
                           "n_pred_points": int(len(p)),
                           "global_scale": round(s, 4), **c}
    else:
        out["interval"] = None
        out["interval_note"] = ("월드 점군 프레임 부족(GT pose/intrinsic·엔진 pose "
                                "매칭 2프레임 미만)")
    return out


# ── 순수 함수(단위 테스트 대상) ──────────────────────────────────────


def eval_frame_lesion_rmse(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray,
                           k_engine: np.ndarray, min_px: int) -> dict | None:
    """엔진 그리드에서 병변 마스크 픽셀의 점군 RMSE (중앙값 스케일 정렬).

    GT depth 를 엔진 그리드로 리샘플(s06 과 동일 INTER_LINEAR)하고 마스크는
    INTER_NEAREST 로 축소 — 두 점군이 같은 레이(엔진 K)를 공유하므로 RMSE 는
    포즈·게이지와 무관한 순수 국소 형상 오차가 된다.
    스케일은 병변 픽셀 중앙값(GT/pred), 병변 유효화소 부족 시 프레임 유효화소.
    """
    if gt.shape != pred.shape:
        gt = cv2.resize(gt, (pred.shape[1], pred.shape[0]), interpolation=cv2.INTER_LINEAR)
    if mask.shape != pred.shape:
        mask = cv2.resize(mask.astype(np.uint8), (pred.shape[1], pred.shape[0]),
                          interpolation=cv2.INTER_NEAREST) > 0
    valid = (gt > 1e-6) & (pred > 1e-9)
    m = mask & valid
    if m.sum() < min_px:
        return None
    scale_px = m
    if int(m.sum()) < max(min_px, 30):
        scale_px = valid
        if scale_px.sum() < min_px:
            return None
    s = float(np.median(gt[scale_px] / pred[scale_px]))
    p_gt = pixel_points(gt, k_engine, m)
    p_pr = pixel_points(pred * s, k_engine, m)
    rmse = float(np.sqrt(np.mean(np.sum((p_gt - p_pr) ** 2, axis=1))))
    return {"scale": s, "rmse": rmse, "n_px": int(m.sum())}


def pixel_points(depth: np.ndarray, K: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(H,W) depth + 3×3 K + 마스크 → (N,3) 카메라좌표 점군 (핀홀 무왜곡)."""
    h, w = depth.shape
    u = np.tile(np.arange(w, dtype=np.float64), h)
    v = np.repeat(np.arange(h, dtype=np.float64), w)
    d = depth.reshape(-1)
    x = (u - K[0, 2]) / K[0, 0] * d
    y = (v - K[1, 2]) / K[1, 1] * d
    pts = np.stack([x, y, d], axis=1)
    return pts[mask.reshape(-1)]


def _apply_pose(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    """(N,3) 점군에 4×4 cam2world 적용."""
    return pts @ T[:3, :3].T + T[:3, 3]


def chamfer(a: np.ndarray, b: np.ndarray, sample: int = 4000,
            block: int = 512, seed: int = 0) -> dict:
    """대칭 Chamfer(mm) — 양방향 최근접거리 평균. 표본화·블록 연산으로 축소."""
    a = _subsample(a, sample, seed)
    b = _subsample(b, sample, seed + 1)

    def one_way(src, dst):
        best = np.empty(len(src))
        for i in range(0, len(src), block):
            chunk = src[i:i + block]
            d2 = ((chunk[:, None, :] - dst[None, :, :]) ** 2).sum(axis=2)
            best[i:i + block] = np.sqrt(d2.min(axis=1))
        return float(best.mean())

    return {"chamfer_gt_to_pred": round(one_way(a, b), 2),
            "chamfer_pred_to_gt": round(one_way(b, a), 2),
            "chamfer_symmetric": round((one_way(a, b) + one_way(b, a)) / 2, 2)}


def _subsample(pts: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    if n and len(pts) > n:
        idx = np.random.default_rng(seed).choice(len(pts), n, replace=False)
        return pts[idx]
    return pts


def load_poses(path: Path) -> list[np.ndarray] | None:
    """pose.txt → 4×4 cam2world 목록. 행 k = 프레임 번호 k(자연정렬 가정).

    지원 형식: 행당 16수(평탄화 4×4) · 행당 12수(3×4) · 4행×4수 묶음.
    파싱 불가면 None(호출부가 pose 계열 지표를 스킵).
    """
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            rows.append([float(x) for x in line.replace(",", " ").split()])
        except ValueError:
            return None
    if rows and all(len(r) == 16 for r in rows):
        return [np.array(r).reshape(4, 4) for r in rows]
    if rows and all(len(r) == 12 for r in rows):
        return [np.vstack([np.array(r).reshape(3, 4), [0.0, 0.0, 0.0, 1.0]])
                for r in rows]
    if rows and len(rows) % 4 == 0 and all(len(r) == 4 for r in rows):
        return list(np.array(rows).reshape(-1, 4, 4))
    return None


def _parse_intrinsics_txt(p: Path) -> np.ndarray | None:
    """intrinsics.txt 형식 확장 파싱(#44 재실행 — 파일 존재·3×3 파싱 실패 실측).
    선두 3행×3수(왜곡 등 여분 행 허용) · 단일 행 9값 · 단일 행 4값
    (fx fy cx cy) · 4행×1값(세로 나열) 지원. 그 외 형식은 None."""
    try:
        rows = [[float(x) for x in ln.strip().replace(",", " ").split()]
                for ln in p.read_text(encoding="utf-8", errors="replace").splitlines()
                if ln.strip() and not ln.strip().startswith("#")]
    except (ValueError, OSError):
        return None
    if not rows:
        return None
    if len(rows) >= 3 and all(len(r) == 3 for r in rows[:3]):
        return np.array(rows[:3])
    vals = [v for r in rows for v in r]
    if len(rows) == 1 and len(vals) == 9:
        return np.array(vals).reshape(3, 3)
    if len(vals) == 4:
        fx, fy, cx, cy = vals
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    return None


def load_gt_intrinsics(seq: Path, video: dict) -> np.ndarray | None:
    """GT 원본 그리드 intrinsic — seq/intrinsics.txt 우선(형식은
    _parse_intrinsics_txt), 없으면 video.gt_intrinsics {fx,fy,cx,cy}.
    둘 다 없으면 None(Chamfer 스킵)."""
    p = seq / "intrinsics.txt"
    if p.exists():
        K = _parse_intrinsics_txt(p)
        if K is not None:
            return K
    g = video.get("gt_intrinsics") or {}
    if {"fx", "fy", "cx", "cy"} <= set(g):
        return np.array([[g["fx"], 0.0, g["cx"]],
                         [0.0, g["fy"], g["cy"]],
                         [0.0, 0.0, 1.0]])
    return None


def load_engine_pose_intrinsic(tdir: Path) -> dict:
    """engine_pose_intrinsic*.npz(단일·청크) → {stem: (K 3×3, pose 4×4)}.

    intrinsic 이 (3,3) 이면 전 프레임 공유, (N,3,3) 이면 프레임별.
    npz 부재 엔진(vggt 규약 밖 등)은 빈 dict — 호출부가 스킵·기록한다.
    """
    out: dict = {}
    for npz_p in sorted(tdir.glob("engine_pose_intrinsic*.npz")):
        z = np.load(npz_p, allow_pickle=True)
        intr = np.asarray(z["intrinsic"], dtype=np.float64)
        intr = intr[0] if intr.ndim == 3 and intr.shape[0] > 1 and intr.shape[1:] == (3, 3) \
            else (intr if intr.shape == (3, 3) else None)
        poses = np.asarray(z["poses"], dtype=np.float64)
        for stem, pose in zip([str(s) for s in z["stems"]], poses):
            k = intr if intr is not None else None
            out[stem] = (k, pose if pose.shape == (4, 4) else None)
    return out


def relative_rot_error(T0: np.ndarray, T1: np.ndarray,
                       G0: np.ndarray, G1: np.ndarray) -> float:
    """연속 프레임 상대회전 각오차(°) — R_err = R_gt_relᵀ R_pred_rel."""
    R = T0[:3, :3].T @ T1[:3, :3]
    G = G0[:3, :3].T @ G1[:3, :3]
    c = (np.trace(G.T @ R) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


# ── 요약 ──────────────────────────────────────────────────────────


def _video_summary(video: dict, track_rows: list[dict]) -> dict:
    frames = [f for r in track_rows for f in r["frames"]]
    out = {
        "video_id": video["video_id"], "dataset": video.get("dataset"),
        "role": video.get("role"), "n_tracks": len(track_rows),
        "n_frames_evaluated": len(frames),
        "rmse_lesion_median": round(float(np.median([f["rmse"] for f in frames])), 2),
    }
    ch = [r["interval"]["chamfer_symmetric"] for r in track_rows if r.get("interval")]
    if ch:
        out["chamfer_median"] = round(float(np.median(ch)), 2)
    return out


def _overall_summary(per_video: list[dict], notes: list[str], backend: str,
                     eff: dict) -> dict:
    out = {
        "protocol": {
            "per_frame": "엔진 그리드 마스크 점군 RMSE(중앙값 스케일, 엔진 K 공유 레이)",
            "interval": "GT 월드 점군 vs 엔진 월드 점군(전역 스케일) 대칭 Chamfer",
            "evaluated_on": "각 run 의 선택 keyframe(공정성: 변형별 처리 프레임)",
        },
        "backend": backend, "n_videos_evaluated": len(per_video),
        "per_video": per_video, "notes": notes,
    }
    src = [v for v in per_video if v.get("rmse_lesion_median") is not None]
    if src:
        out["overall"] = {
            "rmse_lesion_median": round(
                float(np.mean([v["rmse_lesion_median"] for v in src])), 2)}
        ch = [v["chamfer_median"] for v in src if v.get("chamfer_median") is not None]
        if ch:
            out["overall"]["chamfer_median"] = round(float(np.mean(ch)), 2)
    if eff:
        out["efficiency_by_video"] = eff
    return out


def _efficiency_by_video(geo_dir: Path) -> dict:
    """03_geometry/efficiency.jsonl → video별 평균 processed_ratio(곡선 x축)."""
    p = geo_dir / "efficiency.jsonl"
    if not p.exists():
        return {}
    per: dict[str, list[float]] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        per.setdefault(row["video_id"], []).append(float(row["processed_ratio"]))
    return {v: round(float(np.mean(xs)), 4) for v, xs in per.items()}


main = common.stage_cli(run, "s07_lesion3d_eval")

if __name__ == "__main__":
    raise SystemExit(main())
