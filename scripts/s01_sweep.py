"""재방문 sweep(#37) — kci-4v-s03-001 그래프 pickle 위 로컬라이제이션 변형 비교.

배경(#36 회수 소스 판독, 2026-08-26): topological_mapping 은 전방향 성장만
하고 들어오는 프레임을 현재 proto-node 와만 비교한다(check_medium_term_
similarity_proto_node). 과거 노드와의 재비교가 없으므로 매핑 결과에 재방문이
원리적으로 발생하지 않는다 — s03-001 revisit_nodes 0 의 구조적 원인.
재방문 검출은 저자 2국면 프로토콜의 로컬라이제이션 국면
(TopologicalMapLocalization.localize, mapping_vg.py "entry map → withdrawal
localize")이 담당한다. 이 스크립트는 완성 run 의 그래프 pickle 을 재사용해
매핑 재실행 없이 변형을 평가한다(모델 1회 로딩 공유).

변형:
  entry_tp033/entry_tp050 — entry(삽입상) 부분그래프 + 베이지안 임계 0.33/0.50
  full_tp050             — 전체 그래프 진단(회수상 노드 자기오염 하 관찰)
  컨틴전시(--rebuild)     — 모든 변형 재방문 0 시 endomapper 분기 conf
                            (max_skipped 7·matching_node last)로 맵 재구축 후
                            동일 변형 재평가(접미사 _rb)

채택 기준(#38 반영값 선정): t2 에서 revisit_nodes_gt150 > 0 ∧ localized_rate
붕괴 없음. gap 150(레지스트리 좌표)=원프레임 300≈10초 — 실제 재관찰 규모.
GT 는 미사용(평가 없음 — 위상 단계 순수 기술 지표).

사용: python scripts/s01_sweep.py --run runs/kci-4v-s03-001 \
        [--videos realcolon-2,...] [--out-dir ...] [--rebuild]
출력: <out>/<vid>__<variant>.jsonl(프레임별 배정) · sweep_summary.json
멱등: jsonl 이 있으면 로컬라이제이션 생략(요약은 항상 재계산).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from endovision import config as cfgmod  # noqa: E402
from endovision import registry  # noqa: E402
from endovision.adapters import colonmapper  # noqa: E402

GAPS = (30, 150)  # s01 재방문 정의(>30)와 보수 기준(>150) 병기
VARIANTS = [
    {"name": "entry_tp033", "tp": 0.33, "entry_only": True},
    {"name": "entry_tp050", "tp": 0.50, "entry_only": True},
    {"name": "full_tp050", "tp": 0.50, "entry_only": False},
]


def member_index_map(node_ids: list, images: list,
                     idx_of: dict[str, int]) -> dict[int, list[int]]:
    """노드별 구성 프레임 idx(배정 노드 재방문 판정의 기준선)."""
    return {
        nid: [idx_of[Path(p).name] for p in paths if Path(p).name in idx_of]
        for nid, paths in zip(node_ids, images)
    }


def revisit_stats(rows: list[dict], member_idxs: dict[int, list[int]],
                  gaps: tuple[int, ...] = GAPS, boundary: int | None = None) -> dict:
    """재방문 = 배정 노드의 마지막 구성프레임 이후 gap 초과 시점의 재배정."""
    localized = [r for r in rows if r.get("loop_id") is not None]
    out: dict = {
        "n_frames": len(rows),
        "n_localized": len(localized),
        "localized_rate": round(len(localized) / max(len(rows), 1), 4),
    }
    max_gap = 0
    for g in gaps:
        events, nodes = [], set()
        for r in localized:
            members = member_idxs.get(r["loop_id"]) or []
            if not members:
                continue
            gap = r["t"] - max(members)
            max_gap = max(max_gap, gap if gap > 0 else 0)
            if gap > g:
                events.append({"t": r["t"], "node": r["loop_id"], "gap": gap})
                nodes.add(r["loop_id"])
        out[f"revisit_events_gt{g}"] = len(events)
        out[f"revisit_nodes_gt{g}"] = len(nodes)
        if events:
            out[f"revisit_examples_gt{g}"] = sorted(
                events, key=lambda e: -e["gap"])[:5]
    out["max_assignment_gap"] = max_gap
    if boundary is not None:
        for name, want in (("first_half", True), ("second_half", False)):
            half = [r for r in rows if (r["t"] < boundary) is want]
            loc = sum(1 for r in half if r.get("loop_id") is not None)
            out[f"localized_rate_{name}"] = round(loc / max(len(half), 1), 4)
    return out


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def sweep_video(run, vid: str, out_dir: Path, state: dict,
                variants: list[dict] | None = None, graph_pkl: Path | None = None,
                suffix: str = "") -> dict:
    """한 비디오의 변형별 로컬라이제이션 — jsonl 있으면 스킵(멱등)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_rows = registry.frames(run.run_dir, vid)
    if not frame_rows:
        raise FileNotFoundError(f"frame registry 없음: {vid}")
    paths = [fr["path"] for fr in frame_rows]
    idxs = [int(fr["idx"]) for fr in frame_rows]
    boundary = int(np.median(idxs))
    graph_pkl = graph_pkl or run.run_dir / "01_topology" / f"{vid}_graph.pkl"
    if not graph_pkl.exists():
        raise FileNotFoundError(f"그래프 pickle 없음: {graph_pkl}")

    import pickle
    with open(graph_pkl, "rb") as f:
        graph_dict = pickle.load(f)
    idx_of = {Path(p).name: t for p, t in zip(paths, idxs)}
    member_full = member_index_map(graph_dict["node_ids"], graph_dict["images"], idx_of)
    sub = colonmapper.entry_subgraph(graph_dict, member_full, boundary)
    k_entry = sub["entry_boundary_node"]
    member_entry = {nid: m for nid, m in member_full.items() if nid <= k_entry}

    result: dict = {
        "n_frames": len(paths),
        "boundary_idx": boundary,
        "n_nodes_full": len(graph_dict["node_ids"]),
        "n_nodes_entry": k_entry + 1,
        "variants": {},
    }
    for var in variants or VARIANTS:
        name = var["name"] + suffix
        rows_path = out_dir / f"{vid}__{name}.jsonl"
        t0 = time.time()
        if rows_path.exists() and rows_path.stat().st_size > 0:
            rows = _read_jsonl(rows_path)
            skipped = True
        else:
            if state.get("model") is None:
                ckpt = Path(run.cfg.get("topology", {}).get("colonmapper", {})
                            .get("ckpt", colonmapper.DEFAULT_CKPT))
                state["model"] = colonmapper.build_model(run.cfg, ckpt)
            out = colonmapper.run_localization(
                run.cfg, graph_pkl, paths, idxs, model=state["model"],
                boundary=boundary if var["entry_only"] else None,
                threshold_probability=var["tp"])
            rows = [{"frame": Path(r["path"]).name, "t": r["t"],
                     "loop_id": r["loop_id"], "prob": r["prob"]} for r in out["rows"]]
            _write_jsonl(rows_path, rows)
            skipped = False
        members = member_entry if var["entry_only"] else member_full
        stats = revisit_stats(rows, members, boundary=boundary)
        stats["skipped"] = skipped
        stats["elapsed_s"] = round(time.time() - t0, 1)
        result["variants"][name] = stats
        took = "스킵" if skipped else f"{stats['elapsed_s']}s"
        print(f"[sweep] {vid} {name}: localized {stats['localized_rate']} · "
              f"revisit(>30) {stats['revisit_events_gt30']} · "
              f"revisit(>150) {stats['revisit_events_gt150']} · {took}")
    return result


def rebuild_graph(run, vid: str, out_dir: Path, model) -> tuple[Path, object]:
    """컨틴전시 맵 재구축 — endomapper 분기 conf(저자 실내시경 값)."""
    new_pkl = out_dir / f"{vid}_rebuild_graph.pkl"
    if new_pkl.exists() and new_pkl.stat().st_size > 0:
        print(f"[sweep] {vid}: 재구축 pickle 존재 — 스킵")
        return new_pkl, model
    import copy
    cfg2 = copy.deepcopy(dict(run.cfg))
    cfg2.setdefault("topology", {}).setdefault("colonmapper", {})["conf"] = {
        "max_skipped": 7, "matching_node": "last",
    }
    frame_rows = registry.frames(run.run_dir, vid)
    paths = [fr["path"] for fr in frame_rows]
    t0 = time.time()
    out = colonmapper.run_mapping(cfg2, paths, new_pkl, model=model)
    print(f"[sweep] {vid}: 맵 재구축 {time.time() - t0:.0f}s → {new_pkl.name}")
    return new_pkl, out["model"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run 디렉터리 (runs/<exp_id>)")
    ap.add_argument("--videos", default="realcolon-2,realcolon-1,c3vdv2-cecum,c3vdv2-transverse")
    ap.add_argument("--out-dir", default=None, help="기본: <run>/01_topology/sweep")
    ap.add_argument("--rebuild", action="store_true",
                    help="컨틴전시: 모든 변형 재방문 0 인 t2 비디오만 endomapper conf 로 "
                         "맵 재구축 후 _rb 변형 추가 평가")
    args = ap.parse_args(argv)

    run = cfgmod.open_run(args.run)
    out_dir = Path(args.out_dir) if args.out_dir else run.run_dir / "01_topology" / "sweep"
    out_dir.mkdir(parents=True, exist_ok=True)

    state: dict = {"model": None}
    summary: dict = {
        "run_id": run.run_dir.name,
        "gaps": list(GAPS),
        "videos": {},
        "revisit_positive": False,
        "contingency_used": False,
        "note": "채택기준: t2 revisit_nodes_gt150>0 ∧ localized_rate 붕괴 없음. "
                "gap 150(레지스트리)=원프레임 300≈10초. GT 미사용.",
    }
    vids = [v.strip() for v in args.videos.split(",") if v.strip()]
    for vid in vids:
        summary["videos"][vid] = sweep_video(run, vid, out_dir, state)

    positive = any(
        s.get("revisit_nodes_gt150", 0) > 0
        for v in summary["videos"].values()
        for s in v["variants"].values())
    summary["revisit_positive"] = positive

    if args.rebuild:
        for vid in vids:
            if not vid.startswith("realcolon"):
                continue
            best = max(s.get("revisit_nodes_gt150", 0)
                       for s in summary["videos"][vid]["variants"].values())
            if best > 0:
                print(f"[sweep] {vid}: 재방문 양성 — 컨틴전시 불필요")
                continue
            summary["contingency_used"] = True
            new_pkl, state["model"] = rebuild_graph(run, vid, out_dir, state["model"])
            summary["videos"][vid]["rebuild"] = sweep_video(
                run, vid, out_dir, state, graph_pkl=Path(new_pkl), suffix="_rb")

    (out_dir / "sweep_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[sweep] 요약 → {out_dir / 'sweep_summary.json'} · "
          f"revisit_positive={summary['revisit_positive']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
