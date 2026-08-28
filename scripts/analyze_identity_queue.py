"""통합 대기열 분석(#36) — 자동 통합 임계 조정 근거 산출.

kci-4v-s03-001 의 s04 결과(merge_candidates.jsonl — 성분 점수 포함)를
gt_lesion 라벨과 교차해 same_gt/diff_gt/unknown 쌍 분포를 내고, 임계 그리드
시뮬레이션(UnionFind 클러스터링 → 순도·파편화)으로 "정밀도 1.0 유지 조건의
최대 재현율 임계"를 도출한다. GT 는 평가용으로만 사용(s04 점수 미사용 —
누출 방지 규칙 계승). 도출된 임계의 채택은 별도 실행(#38, 병기 보고)에서.

사용: python scripts/analyze_identity_queue.py --run runs/<exp_id> [--out-dir ...]
출력: 04_lesion_db/identity_queue_analysis.json · .md
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from endovision import registry  # noqa: E402
from endovision.identity import UnionFind, decide  # noqa: E402

GRID = [0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35]


def label_pairs(candidates: list[dict], tracks: list[dict]) -> tuple[list[str], dict]:
    """쌍 라벨 same_gt/diff_gt/unknown(gt 미기록 트랙 관여)과 gt 사상."""
    gt_of = {t["track_id"]: t.get("gt_lesion") for t in tracks}
    labels = []
    for c in candidates:
        ga, gb = gt_of.get(c["track_a"]), gt_of.get(c["track_b"])
        if ga is None or gb is None:
            labels.append("unknown")
        elif ga == gb:
            labels.append("same_gt")
        else:
            labels.append("diff_gt")
    return labels, gt_of


def _dist(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    s = sorted(values)
    return {"n": len(s), "min": round(s[0], 4), "median": round(s[len(s) // 2], 4),
            "max": round(s[-1], 4)}


def _median(values: list[float]):
    return round(float(np.median(values)), 4) if values else None


def simulate(candidates: list[dict], labels: list[str], tracks: list[dict],
             gt_of: dict, auto_merge: float, reject: float) -> dict:
    """임계 (auto_merge, reject) 에서의 의사결정·클러스터 GT 평가 재현."""
    idx_of = {t["track_id"]: i for i, t in enumerate(tracks)}
    uf = UnionFind(len(tracks))
    n_auto = n_queue = n_reject = auto_same = auto_diff = 0
    for c, lab in zip(candidates, labels):
        d = decide(c["score"], {"auto_merge": auto_merge, "reject": reject})
        if d == "auto":
            n_auto += 1
            uf.union(idx_of[c["track_a"]], idx_of[c["track_b"]])
            auto_same += lab == "same_gt"
            auto_diff += lab == "diff_gt"
        elif d == "queue":
            n_queue += 1
        else:
            n_reject += 1

    clusters: dict[int, list[str]] = {}
    for i, t in enumerate(tracks):
        clusters.setdefault(uf.find(i), []).append(t["track_id"])
    mixed, purity_vals, frag = 0, [], {}
    for k, members in enumerate(clusters.values()):
        uids = [gt_of[tid] for tid in members if gt_of.get(tid)]
        if not uids:
            continue
        top = Counter(uids).most_common(1)[0][0]
        purity_vals.append(uids.count(top) / len(uids))
        if len(set(uids)) > 1:
            mixed += 1
        frag.setdefault(top, set()).add(f"C{k:03d}")
    n_same = labels.count("same_gt")
    denom = auto_same + auto_diff
    return {
        "auto_merge": auto_merge, "reject": reject,
        "n_auto": n_auto, "n_queue": n_queue, "n_reject": n_reject,
        "mixed_clusters": mixed,
        "mean_purity": round(float(np.mean(purity_vals)), 4) if purity_vals else None,
        "fragmentation_per_uid": {u: len(v) for u, v in frag.items()},
        "pairwise_precision": round(auto_same / denom, 4) if denom else None,
        "same_gt_recall": round(auto_same / n_same, 4) if n_same else None,
    }


def recommend(rows: list[dict], default_row: dict) -> dict:
    """정밀도 1.0(pairwise·클러스터 혼합 0) 유지 최저 임계 — 최대 재현율."""
    base_recall = default_row.get("same_gt_recall") or 0.0
    ok = [r for r in rows
          if r["auto_merge"] < default_row["auto_merge"]
          and r.get("pairwise_precision") == 1.0
          and r.get("mixed_clusters") == 0
          and (r.get("same_gt_recall") or 0.0) > base_recall]
    if not ok:
        return {"adopt": False, "reason": "정밀도 1.0 유지 + 재현율 개선 임계 없음 — 기본값 유지",
                "default_auto_merge": default_row["auto_merge"]}
    best = min(ok, key=lambda r: r["auto_merge"])
    return {"adopt": True, "auto_merge": best["auto_merge"],
            "same_gt_recall": best["same_gt_recall"], "default_auto_merge": default_row["auto_merge"],
            "default_same_gt_recall": default_row.get("same_gt_recall"),
            "note": "채택 시 #38 실행 config 에 반영하고 논문에는 default/tuned 병기"}


def analyze(run_dir: Path) -> dict:
    candidates = registry.merge_candidates(run_dir)
    tracks = registry.tracks(run_dir)
    labels, gt_of = label_pairs(candidates, tracks)

    snap = run_dir / "config.yaml"
    cfg_identity = {}
    if snap.exists():
        import yaml
        cfg_identity = (yaml.safe_load(snap.read_text(encoding="utf-8"))
                        or {}).get("identity", {})
    default_auto = float(cfg_identity.get("thresholds", {}).get("auto_merge", 0.75))
    reject = float(cfg_identity.get("thresholds", {}).get("reject", 0.35))

    by_label: dict[str, list[dict]] = {lab: [] for lab in ("same_gt", "diff_gt", "unknown")}
    for c, lab in zip(candidates, labels):
        by_label[lab].append(c)
    distributions = {}
    for lab, rows in by_label.items():
        distributions[lab] = {
            "pairs": _dist([c["score"] for c in rows]),
            **{f"{k}_median": _median([c["components"][k] for c in rows])
               for k in ("appearance", "node", "temporal")},
        }

    grid = sorted({*GRID, default_auto}, reverse=True)
    rows = [simulate(candidates, labels, tracks, gt_of, t, reject) for t in grid]
    default_row = next(r for r in rows if r["auto_merge"] == default_auto)
    counts = Counter(labels)
    return {
        "run_id": run_dir.name,
        "n_pairs": len(candidates),
        "n_tracks": len(tracks),
        # 세 라벨 키를 항상 출력(0 이어도) — 서버 검증식이 고정 dict 와 비교하기 때문
        "labels": {lab: counts.get(lab, 0) for lab in ("same_gt", "diff_gt", "unknown")},
        "reject_threshold": reject,
        "distributions": distributions,
        "grid": rows,
        "recommendation": recommend(rows, default_row),
        "note": "GT(gt_lesion)는 라벨링·평가 전용 — s04 점수 계산에 미사용",
    }


def _md(result: dict) -> str:
    lines = [f"# 통합 대기열 분석 — {result['run_id']}", "",
             f"- 쌍 {result['n_pairs']} (same_gt {result['labels'].get('same_gt', 0)} · "
             f"diff_gt {result['labels'].get('diff_gt', 0)} · "
             f"unknown {result['labels'].get('unknown', 0)}) · reject 임계 {result['reject_threshold']}",
             "", "## 라벨별 점수 분포", "",
             "| 라벨 | 쌍 | score 중위 | appearance 중위 | node 중위 | temporal 중위 |",
             "|---|---|---|---|---|---|"]
    for lab in ("same_gt", "diff_gt", "unknown"):
        d = result["distributions"][lab]
        p = d["pairs"]
        lines.append(f"| {lab} | {p.get('n', 0)} | {p.get('median')} | "
                     f"{d.get('appearance_median')} | {d.get('node_median')} | {d.get('temporal_median')} |")
    lines += ["", "## 임계 시뮬레이션 (auto_merge 하향 — reject 고정)", "",
              "| auto_merge | auto | queue | reject | 혼합 클러스터 | 순도 | same-GT 재현율 | 정밀도 |",
              "|---|---|---|---|---|---|---|---|"]
    for r in result["grid"]:
        lines.append(f"| {r['auto_merge']} | {r['n_auto']} | {r['n_queue']} | {r['n_reject']} | "
                     f"{r['mixed_clusters']} | {r['mean_purity']} | {r['same_gt_recall']} | "
                     f"{r['pairwise_precision']} |")
    rec = result["recommendation"]
    lines += ["", f"**권고**: adopt={rec['adopt']}" +
              (f" — auto_merge {rec['auto_merge']} (재현율 {rec['default_same_gt_recall']} → "
               f"{rec['same_gt_recall']})" if rec["adopt"] else f" — {rec['reason']}"), ""]
    frag_default = next(r for r in result["grid"] if r["auto_merge"] == rec["default_auto_merge"])
    lines += ["파편화(기본 임계): " + json.dumps(frag_default["fragmentation_per_uid"],
                                               ensure_ascii=False), ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run 디렉터리 (runs/<exp_id>)")
    ap.add_argument("--out-dir", default=None, help="기본: <run>/04_lesion_db")
    args = ap.parse_args(argv)
    run_dir = Path(args.run)
    if not run_dir.exists():
        ap.error(f"run 디렉터리 없음: {run_dir}")

    result = analyze(run_dir)
    out_dir = Path(args.out_dir) if args.out_dir else run_dir / "04_lesion_db"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "identity_queue_analysis.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "identity_queue_analysis.md").write_text(_md(result), encoding="utf-8")
    rec = result["recommendation"]
    print(f"[대기열 분석] 쌍 {result['n_pairs']} · same_gt {result['labels'].get('same_gt', 0)} · "
          f"권고 adopt={rec['adopt']}" +
          (f" auto_merge={rec['auto_merge']}" if rec["adopt"] else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
