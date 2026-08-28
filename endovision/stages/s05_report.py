"""스테이지 05 — 지표 통합 + 보고서 (KCI 4장 결과 표 초안).

출력: 05_report/metrics.json, report.md

3계층 평가(구현계획 §7) 중 이 코드가 내는 것은 집계·효율 지표다:
  T1 정량(depth AbsRel·RMSE·δ)은 s06_depth_eval 요약이 run 에 있으면
  t1_quantitative 로 반영한다(스모크 5차 로직의 stages/ 편입, 2026-08-24).
  목 모드 실행은 보고서 상단에 명시 대문짝 표기.
  s01_topology 미실행(가중치 확보 전)이면 위상 지표를 보류로 내고 명시 —
  map_summary.json 부재 시 n_nodes·revisit_nodes 는 None (2026-08-24 #30).
  03_geometry/t3_classification.json(classify_t3 산출물)이 있으면 T3 정성
  노트·표에 반영, 없으면 기존 플레이스홀더 유지 (2026-08-26 #36).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .. import registry
from . import common


def run(run, force: bool = False) -> dict:
    stage_dir = run.stage_dir("s05_report")
    fbv = common.frames_by_video(run)
    tracks = registry.tracks(run.run_dir)
    lesions = registry.lesions(run.run_dir)
    candidates = registry.merge_candidates(run.run_dir)
    eff = registry.read_jsonl(run.run_dir / "03_geometry" / "efficiency.jsonl")

    # s01 은 사용자 제공 가중치(ColonMapper) 확보 전까지 미실행일 수 있다 —
    # 집계는 계속 진행하고 위상 지표만 보류로 명시한다.
    topo_path = run.run_dir / "01_topology" / "map_summary.json"
    topo_summary = (json.loads(topo_path.read_text(encoding="utf-8"))
                    if topo_path.exists() else {"videos": []})
    ident_summary = json.loads(
        (run.run_dir / "04_lesion_db" / "identity_summary.json").read_text(encoding="utf-8"))

    # T3 정성 분류(classify_t3, #36) — 산출물이 있을 때만 반영
    t3_path = run.run_dir / "03_geometry" / "t3_classification.json"
    t3_cls = (json.loads(t3_path.read_text(encoding="utf-8"))
              if t3_path.exists() else None)

    # T1 정량은 s06_depth_eval 요약이 있을 때만 반영(독립 실행 스테이지 —
    # 없으면 None 유지). run_pipeline 기본 순서는 6→5라 함께 생성된다.
    eval_summary_path = run.run_dir / "06_depth_eval" / "depth_eval_summary.json"
    eval_summary = (json.loads(eval_summary_path.read_text(encoding="utf-8"))
                    if eval_summary_path.exists() else None)
    if eval_summary and not eval_summary.get("per_video"):
        eval_summary = None  # 평가 대상 없음(목 실행 등) — 미실행과 동일 취급

    any_mock = any(run.cfg.get(s, {}).get("backend") == "mock"
                   for s in ("topology", "lesion", "geometry", "embedding")) \
        or any(t.get("mock") for t in tracks)

    per_video = []
    for vid, frame_rows in fbv.items():
        v_tracks = [t for t in tracks if t["video_id"] == vid]
        v_lesions = [l for l in lesions if l["video_id"] == vid]
        v_eff = [e for e in eff if e["video_id"] == vid]
        topo = next((t for t in topo_summary["videos"] if t["video_id"] == vid), {})
        loc = topo.get("localization") or {}
        per_video.append({
            "video_id": vid,
            "n_frames": len(frame_rows),
            "n_nodes": topo.get("n_nodes"),
            "revisit_nodes": topo.get("revisit_nodes"),
            "loc_localized_rate": loc.get("localized_rate"),
            "loc_revisit_events": loc.get("revisit_events"),
            "loc_revisit_nodes": loc.get("revisit_nodes"),
            "loc_max_gap": loc.get("max_assignment_gap"),
            "n_tracks": len(v_tracks),
            "n_lesions": len(v_lesions),
            "n_merged_lesions": sum(1 for l in v_lesions if l["n_tracks"] > 1),
            "mean_processed_ratio": round(float(np.mean(
                [e["processed_ratio"] for e in v_eff])), 4) if v_eff else None,
            "n_keyframes": sum(e["n_selected"] for e in v_eff),
        })

    metrics = {
        "exp_id": run.state.get("exp_id"),
        "config_name": run.cfg.get("name"),
        "mock": bool(any_mock),
        "topology_pending": not topo_path.exists(),
        "backends": {
            "topology": run.cfg.get("topology", {}).get("backend"),
            "lesion": run.cfg.get("lesion", {}).get("backend"),
            "geometry": run.cfg.get("geometry", {}).get("backend"),
            "embedding": run.cfg.get("embedding", {}).get("backend"),
        },
        "per_video": per_video,
        "identity_thresholds": dict(run.cfg.get("identity", {}).get("thresholds", {})),
        "totals": {
            "n_videos": len(per_video),
            "n_frames": sum(v["n_frames"] for v in per_video),
            "n_tracks": len(tracks),
            "n_lesions": len(lesions),
            "auto_merges": ident_summary["n_auto_pairs"],
            "review_queue": ident_summary["n_queue"],
            "rejects": ident_summary["n_reject"],
            "mean_processed_ratio": round(float(np.mean(
                [e["processed_ratio"] for e in eff])), 4) if eff else None,
        },
        "t1_quantitative": ({
            "overall": eval_summary.get("overall"),
            "per_video": [{"video_id": v["video_id"],
                           "n_evaluated": v["n_evaluated"],
                           "absrel_median": v.get("absrel_median"),
                           "rmse_median": v.get("rmse_median"),
                           "d1_median": v.get("d1_median")}
                          for v in eval_summary.get("per_video", [])],
        } if eval_summary else None),  # s06_depth_eval 실행 시 채워짐(GT depth 슬롯)
        "t3_qualitative_notes": _t3_notes(t3_cls),
    }
    (stage_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (stage_dir / "report.md").write_text(
        _report_md(metrics, candidates, lesions, t3_cls), encoding="utf-8")
    return {"n_videos": len(per_video), "mock": metrics["mock"]}


def _t3_notes(t3_cls: dict | None) -> list[str]:
    """T3 정성 노트 — 분류 산출물 없으면 플레이스홀더(목 실행 등)."""
    if not t3_cls:
        return ["국소 3D 사례·실패 사례 분류는 실제 엔진 확정 후 수행"]
    s = t3_cls.get("summary", {})
    flags = ", ".join(f"{k} {v}" for k, v in sorted(s.get("flag_counts", {}).items())) or "없음"
    return [
        f"트랙 {s.get('n_tracks', 0)}개 중 ok {s.get('n_ok', 0)} · 플래그 {s.get('n_flagged', 0)}",
        f"플래그 분포: {flags}",
        "규칙 기반 프록시 분류(블러·세척·표류·국소3D) — 기준은 t3_classification.json rules",
    ]


def _report_md(metrics: dict, candidates: list[dict], lesions: list[dict],
               t3_cls: dict | None = None) -> str:
    lines = ["# 실험 보고서 — " + str(metrics.get("exp_id", "")), ""]
    if metrics.get("mock"):
        lines += [
            "> **[목 모드 실행]** 이 보고서는 목 백엔드로 생성된 계약 검증 결과다.",
            "> 수치는 실제 모델 성능이 아니며 논문 인용 불가.", "",
        ]
    if metrics.get("topology_pending"):
        lines += [
            "> **[위상 스테이지 보류]** s01_topology 미실행(가중치 확보 전) —",
            "> 노드·재방문 지표는 미반영. 확보 후 재실행 시 반영된다.", "",
        ]
    lines += [
        f"- config: `{metrics.get('config_name')}`",
        f"- 백엔드: {metrics['backends']}", "",
        "## 비디오별 요약", "",
        "| 비디오 | 프레임 | 노드 | 재방문노드 | track | 병변객체(통합) | "
        "keyframe | 처리 프레임 비율 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for v in metrics["per_video"]:
        lines.append(
            f"| {v['video_id']} | {v['n_frames']} | {v['n_nodes']} | "
            f"{v['revisit_nodes']} | {v['n_tracks']} | {v['n_lesions']}({v['n_merged_lesions']}) | "
            f"{v['n_keyframes']} | {v['mean_processed_ratio']} |")
    t = metrics["totals"]
    thr = metrics.get("identity_thresholds") or {}
    lines += [
        "", "## 통합 지표", "",
        f"- 자동 통합 쌍: {t['auto_merges']} / 대기열: {t['review_queue']} / 기각: {t['rejects']}"
        f" (임계 auto_merge={thr.get('auto_merge')} · reject={thr.get('reject')})",
        f"- 평균 처리 프레임 비율: {t['mean_processed_ratio']}"
        " (엔진이 선별 프레임만 통과 — 효율 주장의 원천)",
        "",
    ]
    loc_videos = [v for v in metrics["per_video"]
                  if v.get("loc_revisit_events") is not None]
    if loc_videos:
        lines += [
            "## 재방문 검출 (entry-map 로컬라이제이션)", "",
            "매핑은 전방향 성장만 하므로 삽입상 entry 부분그래프에 회수상 프레임을",
            "베이지안 로컬라이제이션으로 배정해 재방문을 검출한다(갭 기준은",
            "map_summary.localization.revisit_gap — 레지스트리 프레임).", "",
            "| 비디오 | localized | 재방문 이벤트 | 재방문 노드 | 최대 갭 |",
            "|---|---|---|---|---|",
        ]
        for v in loc_videos:
            lines.append(
                f"| {v['video_id']} | {v['loc_localized_rate']} | "
                f"{v['loc_revisit_events']} | {v['loc_revisit_nodes']} | {v['loc_max_gap']} |")
        lines += [""]
    if metrics.get("t1_quantitative"):
        q = metrics["t1_quantitative"]
        lines += [
            "## T1 정량 (GT depth — up-to-scale 중앙값 정렬)", "",
            "| 비디오 | 평가 프레임 | AbsRel | RMSE(mm) | δ<1.25 |",
            "|---|---|---|---|---|",
        ]
        for v in q["per_video"]:
            lines.append(f"| {v['video_id']} | {v['n_evaluated']} | "
                         f"{v['absrel_median']} | {v['rmse_median']} | {v['d1_median']} |")
        if q.get("overall"):
            lines += ["", f"전체 평균: AbsRel={q['overall']['absrel_median']} "
                          f"RMSE={q['overall']['rmse_median']}mm δ<1.25={q['overall']['d1_median']}"]
        lines += [""]
    if t3_cls:
        s = t3_cls.get("summary", {})
        lines += [
            "## T3 정성 (국소 3D 사례·실패 분류)", "",
            f"- 트랙 {s.get('n_tracks', 0)}개: ok {s.get('n_ok', 0)} · "
            f"플래그 {s.get('n_flagged', 0)} — 프록시 기반 규칙 분류", "",
            "| 트랙 | 비디오 | 분류 | 선명도 p10 | PLY 점수 | keyframe |",
            "|---|---|---|---|---|---|",
        ]
        for r in t3_cls.get("tracks", []):
            q, ply = r.get("quality", {}), r.get("ply") or {}
            lines.append(
                f"| {r['track_id'].split(':')[-1]} | {r['video_id']} | {r.get('category')} | "
                f"{q.get('sharpness_p10')} | {ply.get('n_points')} | {r.get('n_keyframes')} |")
        lines += [""]
    lines += [
        "## 병변 객체 (지속 ID)", "",
        "| 병변 | 비디오 | 소속 track | 신뢰도 |", "|---|---|---|---|",
    ]
    for l in lesions:
        lines.append(f"| {l['lesion_id']} | {l['video_id']} | "
                     f"{', '.join(l['member_tracks'])} | {l['confidence']} |")
    return "\n".join(lines)


main = common.stage_cli(run, "s05_report")

if __name__ == "__main__":
    raise SystemExit(main())
