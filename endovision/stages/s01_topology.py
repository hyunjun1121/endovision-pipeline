"""스테이지 01 — 전역 위상지도 (ColonMapper) → node registry.

출력: 01_topology/node_registry.jsonl {frame_id, video_id, node_id, t, assigned,
      loc_node?, loc_prob?, revisit?} — loc_* 는 로컬라이제이션 국면 활성 시
      (topology.colonmapper.localization.enabled — #38 kci-4v-s04-001).
      01_topology/map_summary.json   {backend, mock, n_nodes, revisit_nodes, ...}
      01_topology/<vid>_localization.jsonl  (활성 시 — 서브샘픨 프레임 배정 원본)

ColonMapper 실제 경로: 어댑터가 라이브러리 함수 직접 호출(레포 무수정).
미배정 프레임도 node_id=null 로 유지 — 버려진 프레임 은폐 금지.
매핑은 전방향 성장만 해 결과에 재방문이 원리적으로 발생하지 않는다(#37
회수 소스 판독) — 재방문 검출은 저자 2국면 프로토콜대로 별도 로컬라이제이션
국면이 담당한다(#37b 확정 변형 entry_tp050: entry 부분그래프 × 게이트 0.5).
"""

from __future__ import annotations

import json
from pathlib import Path

from .. import registry
from ..adapters import colonmapper
from ..parallel import detect_devices, dispatch
from . import common


def run(run, force: bool = False) -> dict:
    stage_dir = run.stage_dir("s01_topology")
    backend = run.cfg.get("topology", {}).get("backend", "colonmapper")
    fbv = common.frames_by_video(run)
    all_rows: list[dict] = []
    summaries: list[dict] = []

    if backend not in ("mock", "none"):
        avail = colonmapper.available(run.cfg)
        if not avail.ok:
            raise RuntimeError(
                f"ColonMapper 사용 불가: {avail.reasons} — "
                f"목 검증은 configs/kci_4video_mock.yaml 사용"
            )

    devices = detect_devices(run.cfg)
    if len(devices) > 1 and backend == "colonmapper":
        # 비디오 단위 풀 — graph pickle·localization jsonl 은 영상별 파일이라
        # 워커 간 기록 충돌이 없다. node rows 는 유닛 result 로 모아 부모가
        # 단독 기록한다. 36k 프레임급 실검사 하나가 지배하는 편차는 무거운
        # 유닛 우선 배분으로 완화한다(#46 다중 GPU).
        units = [{"id": vid, "video_id": vid, "weight": float(len(frame_rows)),
                  "force": force} for vid, frame_rows in fbv.items()]
        results = dispatch(run.cfg, stage_dir, run.run_dir, "s01_topology",
                           units, "s01_topology", force=force)
        for vid in fbv:  # registry 순서 유지 — 결과는 프레임 순서에 무관하지만 통일
            all_rows.extend(results[vid]["rows"])
            summaries.append(results[vid]["summary"])
    else:
        for vid, frame_rows in fbv.items():
            res = pool_unit(run, {"id": vid, "video_id": vid, "force": force})
            all_rows.extend(res["rows"])
            summaries.append(res["summary"])

    errs = registry.validate("nodes", all_rows)
    if errs:
        raise RuntimeError(f"node registry 스키마 오류: {errs[:3]}")
    registry.write_jsonl(stage_dir / "node_registry.jsonl", all_rows)
    summary = {
        "backend": backend, "mock": backend == "mock",
        "n_frames": len(all_rows), "videos": summaries,
    }
    (stage_dir / "map_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


_WORKER_MODEL = None  # 워커 프로세스 내 비디오 간 모델 재사용(로딩 절약 전용)


def pool_unit(run, unit: dict) -> dict:
    """비디오 1개의 매핑(+로컬라이제이션) — 풀 워커·순차 공용.

    graph pickle·<vid>_localization.jsonl 은 이 비디오 전용 파일이므로
    병렬 워커 간 충돌이 없다. node rows 는 result 로 반환해 부모가
    node_registry.jsonl 에 단독 기록한다.
    """
    global _WORKER_MODEL
    vid = unit["video_id"]
    backend = run.cfg.get("topology", {}).get("backend", "colonmapper")
    stage_dir = run.stage_dir("s01_topology")
    frame_rows = common.frames_by_video(run)[vid]
    model = _WORKER_MODEL
    loc = None
    if backend == "mock":
        rows = colonmapper.mock_node_rows(frame_rows, span=40)
        graph_pkl = None
    elif backend == "none":
        rows = [{**{k: fr[k] for k in ("frame_id", "video_id", "idx")},
                 "node_id": None, "t": fr["idx"], "assigned": False,
                 "quality": fr.get("sharpness")} for fr in frame_rows]
        graph_pkl = None
    else:
        graph_pkl = stage_dir / f"{vid}_graph.pkl"
        if graph_pkl.exists() and not unit.get("force"):
            # seed_run(#38) 복사본 등 기존 pickle 재사용 — 매핑은 결정론이라
            # 같은 conf·프레임이면 같은 그래프(재실행 --force 로 무효화).
            print(f"[s01_topology] {vid}: 그래프 pickle 존재 — 매핑 생략({graph_pkl.name})")
            rows = colonmapper.node_rows_from_graph(graph_pkl, frame_rows)
        else:
            result = colonmapper.run_mapping(
                run.cfg, [fr["path"] for fr in frame_rows], graph_pkl, model=model)
            model = result["model"]
            rows = colonmapper.node_rows_from_graph(graph_pkl, frame_rows)
        loc = _localization_phase(run, frame_rows, graph_pkl, model)
        if loc is not None:
            model = loc["model"]  # 매핑 생략 시 부트스트랩된 모델을 다음 영상과 공유
            apply_localization(rows, loc["rows"], loc["node_max_idx"],
                               loc["revisit_gap"])
            registry.write_jsonl(stage_dir / f"{vid}_localization.jsonl", loc["rows"])
    _WORKER_MODEL = model

    summary = _summarize_video(vid, rows)
    if loc is not None:
        summary["localization"] = loc["stats"]
    return {"rows": rows, "summary": summary}


def _entry_boundary(ts: list[int]) -> int:
    """entry 절단 idx — #37 sweep 의 int(np.median)과 동일(하중앙값).

    레지스트리 idx 는 0..n-1 밀집이라 int(np.median) 은 항상 하중앙값과
    일치한다(n 짝수 16608→8303, 22832→11415 — 37b validation boundary 부합).
    """
    return sorted(ts)[(len(ts) - 1) // 2]


def _localization_phase(run, frame_rows: list[dict], graph_pkl, model) -> dict | None:
    """매핑 직후 로컬라이제이션 국면 — enabled 기본 false(s03 재현성).

    entry 절단 위치는 레지스트리 idx 중앙값(삽입/회수 분할 — 저자 entry-map
    프로토콜). 매핑 생략(seed) 시 model 이 None 으로 들어오면 여기서 적재.
    반환: {rows, node_max_idx, revisit_gap, stats, model} / 미활성 None.
    """
    params = colonmapper.localization_params(run.cfg)
    if not params.get("enabled"):
        return None
    if model is None:
        ckpt = Path(run.cfg.get("topology", {}).get("colonmapper", {})
                    .get("ckpt", colonmapper.DEFAULT_CKPT))
        model = colonmapper.build_model(run.cfg, ckpt)
    ts = [fr["idx"] for fr in frame_rows]
    boundary = _entry_boundary(ts)
    out = colonmapper.run_localization(
        run.cfg, graph_pkl, [fr["path"] for fr in frame_rows], ts,
        model=model, boundary=boundary)
    gap = int(params.get("revisit_gap", 150))
    stats = localization_stats(out["rows"], out.get("node_max_idx", {}), gap)
    stats.update({
        "boundary": boundary, "n_nodes": out["n_nodes"],
        "entry_only": out["entry_only"], "multiple": int(params["multiple"]),
        "threshold_probability": params["threshold_probability"],
        "revisit_gap": gap, "degenerate": bool(out.get("degenerate", False)),
    })
    return {"rows": out["rows"], "node_max_idx": out.get("node_max_idx", {}),
            "revisit_gap": gap, "stats": stats, "model": model}


def localization_stats(loc_rows: list[dict], node_max_idx: dict, gap: int) -> dict:
    """로컬라이제이션 배정 통계 — s01_sweep(#37) 재방문 기준과 동일(t-최대구성idx>gap)."""
    n = len(loc_rows)
    n_loc = sum(1 for r in loc_rows if r.get("loop_id") is not None)
    events, max_gap = 0, 0
    nodes: set = set()
    for r in loc_rows:
        nid = r.get("loop_id")
        if nid is None:
            continue
        g = int(r["t"]) - int(node_max_idx.get(nid, r["t"]))
        max_gap = max(max_gap, g)
        if g > gap:
            events += 1
            nodes.add(nid)
    return {
        "localized_rate": round(n_loc / n, 4) if n else 0.0,
        "revisit_events": events,
        "revisit_nodes": len(nodes),
        "max_assignment_gap": max_gap,
    }


def apply_localization(rows: list[dict], loc_rows: list[dict],
                       node_max_idx: dict, gap: int) -> None:
    """node registry 행에 배정 부착(loc_node·loc_prob·revisit).

    서브샘픨(multiple) 외 프레임과 미배정 프레임은 loc_node=None — 은폐
    금지 원칙대로 명시적 미배정으로 기록한다.
    """
    by_t = {r["t"]: r for r in loc_rows}
    for row in rows:
        lr = by_t.get(row["t"])
        if lr is not None and lr.get("loop_id") is not None:
            nid = lr["loop_id"]
            row["loc_node"] = nid
            row["loc_prob"] = lr.get("prob")
            row["revisit"] = bool(row["t"] - node_max_idx.get(nid, row["t"]) > gap)
        else:
            row["loc_node"] = None
            row["loc_prob"] = None
            row["revisit"] = False


def _summarize_video(vid: str, rows: list[dict]) -> dict:
    """재방문 통계: 한 node가 서로 다른(간격 있는) 프레임 구간에 배정된 경우."""
    by_node: dict[str, list[int]] = {}
    for r in rows:
        if r.get("node_id") is not None:
            by_node.setdefault(r["node_id"], []).append(r["t"])
    revisits = 0
    for nid, ts in by_node.items():
        ts = sorted(ts)
        gaps = [b - a for a, b in zip(ts, ts[1:])]
        if any(g > 30 for g in gaps):  # 30프레임 이상 떨어진 재배정 = 재방문
            revisits += 1
    return {
        "video_id": vid,
        "n_nodes": len(by_node),
        "n_assigned": sum(len(v) for v in by_node.values()),
        "n_unassigned": sum(1 for r in rows if r.get("node_id") is None),
        "revisit_nodes": revisits,
    }


main = common.stage_cli(run, "s01_topology")

if __name__ == "__main__":
    raise SystemExit(main())
