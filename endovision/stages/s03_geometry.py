"""스테이지 03 — [기여: 선별·예산] 병변별 keyframe 선별 → 엔진 배치 → 국소 3D.

흐름(구현계획 §5): track별 프레임 특징 → 유틸리티 → 예산 배분 →
선별(utility greedy + min_keyframes 하한 보장 폴백) → 선택 프레임만 엔진 통과.

selection.mode(SCI 베이스라인): greedy(제안·기본) | uniform(B1 균등 샘플링) |
all(B0 전체 프레임 — 특징 계산 없이 엔진에 전부 통과, 예산·배분 무의미).
엔진 청크(geometry.chunk)로 B0 의 OOM 을 방지한다.

후보 제한: 02_lesion/visibility_profile.json(s02 편입 산출)이 있으면 후보를
track 구간이 아닌 최대 가시 구간(largest_visible_span)으로 좁힌다 —
빈 마스크(병소 미가시) 구간 프레임은 병변 국소 3D 관측으로 무의미.

출력: 03_geometry/<video>/<track>/keyframes.json, local.ply, engine_stats.json
      03_geometry/efficiency.jsonl  (track별 처리 프레임 비율 — 효율 주장의 원천)
효율 주장: 엔진이 전체가 아닌 선별 프레임만 통과 — processed_ratio 로 정량.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .. import registry
from ..adapters import endo3r, endofm, vggt
from ..features import compute_frame_features, utility
from ..selection import (allocate_budget, select_keyframes, track_priority,
                         uniform_select)
from . import common


def run(run, force: bool = False) -> dict:
    stage_dir = run.stage_dir("s03_geometry")
    sel_cfg = run.cfg.get("selection", {})
    mode = sel_cfg.get("mode", "greedy")   # greedy(제안) | uniform(B1) | all(B0)
    min_k = int(sel_cfg.get("min_keyframes", 3))
    cap = int(sel_cfg.get("per_track_cap", 12))
    min_sep = int(sel_cfg.get("min_sep_frames", 15))
    refs = sel_cfg.get("feature_refs", {})
    weights = sel_cfg.get("weights", {})

    fbv = common.frames_by_video(run)
    tracks = registry.tracks(run.run_dir)

    # 예산 배분: budget_total > 0 이면 전체 예산 우선, 아니면 track별 상한만
    budget_total = int(sel_cfg.get("budget_total", 0))
    tw = {t["track_id"]: track_priority(t) for t in tracks}
    budgets = (allocate_budget(tw, budget_total, min_k, cap) if budget_total > 0
               else {tid: cap for tid in tw})

    engine_backend = run.cfg.get("geometry", {}).get("backend", "endo3r")
    emb_backend = run.cfg.get("embedding", {}).get("backend", "endofm")
    eff_rows: list[dict] = []

    # 가시성 프로파일(있을 때만) — 최대 가시 구간으로 후보 제한.
    # 키는 track_id(s02 편입판) — 레거시 #24 산출물은 vid 키로 폴백.
    vp_path = run.run_dir / "02_lesion" / "visibility_profile.json"
    vis = json.loads(vp_path.read_text(encoding="utf-8")) if vp_path.exists() else {}

    for tr in tracks:
        vid = tr["video_id"]
        lo, hi = tr["frame_start"], tr["frame_end"]
        span_src = "track"
        lvs = ((vis.get(tr["track_id"]) or vis.get(vid) or {})
               .get("largest_visible_span"))
        if lvs:
            nlo, nhi = max(lo, int(lvs[0])), min(hi, int(lvs[1]))
            if nlo <= nhi:  # 무겹침(클램프 반전)이면 track 전체로 폴백
                lo, hi, span_src = nlo, nhi, "largest_visible_span"
        frame_rows = [fr for fr in fbv[vid] if lo <= fr["idx"] <= hi]
        if not frame_rows:
            continue

        if mode == "all":
            # B0 — 선택 단계 없음: 특징·임베딩·마스크 스캔 없이 전체 후보를
            # 엔진에 통과(베이스라인 정의상 selection 이 존재하지 않는다).
            selected, sel_mode, budget = frame_rows, "all", len(frame_rows)
        else:
            # track 프레임별 임베딩(시차 특징용) — 목이면 노드 시드 결정론 벡터
            if emb_backend == "mock":
                embs = np.stack([endofm.mock_embed([fr["path"]], run.cfg,
                                                   seed_key=f"{vid}:cell{fr['idx'] // 40}")[0]
                                 for fr in frame_rows])
            else:
                embs = endofm.embed([fr["path"] for fr in frame_rows], run.cfg, seed_key=vid)
            ref_emb = embs.mean(axis=0)

            # 마스크 면적 중위값 = 가림 기준
            areas = []
            for fr in frame_rows:
                mp = _mask_path(run, tr["track_id"], fr["idx"])
                m = common.read_mask(mp) if mp else None
                areas.append(np.count_nonzero(m) / (fr["height"] * fr["width"]) if m is not None else 0.0)
            med_area = float(np.median(areas)) if areas else None

            cands = []
            for i, fr in enumerate(frame_rows):
                mp = _mask_path(run, tr["track_id"], fr["idx"])
                mask = common.read_mask(mp) if mp else None
                feats = compute_frame_features(
                    common.read_frame(fr["path"]), mask, ref_area=med_area,
                    emb=embs[i], track_ref_emb=ref_emb, refs=refs)
                cands.append({
                    "frame_id": fr["frame_id"], "idx": fr["idx"], "path": fr["path"],
                    "utility": round(utility(feats, weights), 4), "features": feats,
                })

            budget = budgets.get(tr["track_id"], cap)
            if mode == "uniform":
                selected, sel_mode = uniform_select(cands, budget), "uniform"
            else:
                selected, sel_mode = select_keyframes(cands, budget, min_sep, min_k)

        # track_id 콜론 제외 — 03_geometry/<video>/<track>/ 디렉터리 계약
        tdir = stage_dir / vid / tr["track_id"].split(":")[1]
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "keyframes.json").write_text(json.dumps({
            "track_id": tr["track_id"], "budget": budget, "min_sep": min_sep,
            "candidate_span": [lo, hi], "span_source": span_src,
            "selection_mode": sel_mode,
            "selected": [{"frame_id": c["frame_id"], "idx": c["idx"],
                          "utility": c.get("utility")} for c in selected],
        }, ensure_ascii=False, indent=2), encoding="utf-8")

        # Endo3R 상류 forward 는 프레임 1개에서 preds=None 크래시(wrld/Endo3R
        # dust3r/model.py — 마지막 프레임 break 후 append). externals 무수정
        # 원칙하에 다중 뷰가 성립하지 않는 트랙은 엔진을 부르지 않고 기록만
        # 남긴다(#44 realcolon-1 track_0007 실측).
        if engine_backend != "mock" and len(selected) < 2:
            stats = {"engine": engine_backend, "mock": False,
                     "skipped_single_frame": True, "n_frames": len(selected)}
            (tdir / "engine_stats.json").write_text(
                json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        elif engine_backend == "vggt":
            stats = vggt.reconstruct([c["path"] for c in selected], tdir, run.cfg,
                                     seed=run.cfg.get("seed", 0))
        else:
            stats = endo3r.reconstruct([c["path"] for c in selected], tdir, run.cfg,
                                       seed=run.cfg.get("seed", 0))

        eff_rows.append({
            "track_id": tr["track_id"], "video_id": vid,
            "track_span": [tr["frame_start"], tr["frame_end"]],
            "candidate_span": [lo, hi], "span_source": span_src,
            "selection_mode": sel_mode,
            "n_candidates": len(frame_rows), "n_selected": len(selected),
            "budget": budget,
            "processed_ratio": round(len(selected) / len(frame_rows), 4) if frame_rows else 0.0,
            "engine": engine_backend, "mock": bool(stats.get("mock")),
            "skipped_single_frame": bool(stats.get("skipped_single_frame")),
        })

    registry.write_jsonl(stage_dir / "efficiency.jsonl", eff_rows)
    summary = {
        "backend": engine_backend, "mock": engine_backend == "mock",
        "selection_mode": mode, "n_tracks": len(eff_rows),
        "mean_processed_ratio": round(float(np.mean([r["processed_ratio"] for r in eff_rows])), 4)
        if eff_rows else 0.0,
    }
    (stage_dir / "geometry_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _mask_path(run, track_id: str, idx: int) -> Path | None:
    p = run.run_dir / "02_lesion" / "masks" / track_id.split(":")[0] \
        / track_id.split(":")[1] / f"{idx:06d}.png"
    return p if p.exists() else None


main = common.stage_cli(run, "s03_geometry")

if __name__ == "__main__":
    raise SystemExit(main())
