"""SCI 통계 분석 — 시퀀스 단위 대응표본 검정 + Holm 다중보정 (sci/readme §4.8).

비교 단위는 시퀀스(비디오) — 변형 run 들이 같은 비디오 집합에 대해 낸
지표를 짝지어 Wilcoxon 부호순위 검정(이득 방향 단측이 아닌 양측)으로
비교한다. 짝 수 부족(n<5)이면 검정 대신 대응차 기술통계만 보고한다
(논문 표기: leave-one-out 평균±편차 병기).

지표 소스(첫 인자 우선):
  rmse_lesion_median | chamfer_median  ← 07_lesion3d_eval/lesion3d_summary.json
  absrel_median | d1_median | rmse_median ← 06_depth_eval/depth_eval_summary.json
  processed_ratio ← 03_geometry/efficiency.jsonl(비디오 평균 — 곡선 x축)

사용 예:
  python scripts/analyze_stats.py \\
      --metric rmse_lesion_median --output ../server/out/44_sci_test/collected/stats.json \\
      --pair greedy=runs/sci-dev-greedy --pair b0=runs/sci-dev-b0all \\
      --pair b1=runs/sci-dev-b1

출력: JSON(대응표·검정·Holm) + 콘솔 표.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

LESION3D_METRICS = {"rmse_lesion_median", "chamfer_median"}
DEPTH_METRICS = {"absrel_median", "d1_median", "rmse_median"}


def metric_by_video(run_dir: Path, metric: str) -> dict[str, float]:
    if metric in LESION3D_METRICS:
        p = run_dir / "07_lesion3d_eval" / "lesion3d_summary.json"
        if not p.exists():
            raise FileNotFoundError(f"{run_dir}: {p.name} 없음")
        rows = json.loads(p.read_text(encoding="utf-8"))["per_video"]
        out = {r["video_id"]: r[metric] for r in rows if r.get(metric) is not None}
        if not out:
            raise ValueError(f"{run_dir}: 지표 '{metric}' 값이 비어 있음")
        return out
    if metric in DEPTH_METRICS:
        p = run_dir / "06_depth_eval" / "depth_eval_summary.json"
        if not p.exists():
            raise FileNotFoundError(f"{run_dir}: {p.name} 없음")
        rows = json.loads(p.read_text(encoding="utf-8"))["per_video"]
        out = {r["video_id"]: r[metric] for r in rows if r.get(metric) is not None}
        if not out:
            raise ValueError(f"{run_dir}: 지표 '{metric}' 값이 비어 있음")
        return out
    if metric == "processed_ratio":
        p = run_dir / "03_geometry" / "efficiency.jsonl"
        if not p.exists():
            raise FileNotFoundError(f"{run_dir}: efficiency.jsonl 없음")
        per: dict[str, list[float]] = {}
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                per.setdefault(r["video_id"], []).append(float(r["processed_ratio"]))
        return {v: sum(xs) / len(xs) for v, xs in per.items()}
    raise ValueError(f"알 수 없는 지표: {metric}")


def wilcoxon_signed_rank(deltas: list[float]) -> dict:
    """Wilcoxon 부호순위(양측). 0차는 제외(표준 관행, n 감소 보고).

    n ≤ 12: 부호 배치 2^n 전수열거로 정확 p. 초과: 정규근사(분산에 동순위
    보정). n < 5: 검정 생략(Warn — 기술통계만).
    """
    import numpy as np

    d = [x for x in deltas if x != 0.0]
    n = len(d)
    out = {"n_pairs": len(deltas), "n_zero_excluded": len(deltas) - n, "n": n}
    if n == 0:
        return {**out, "test": None, "note": "전 대응차 0 — 검정 불가"}
    absd = np.abs(d)
    # 동순위 평균순위
    order = np.argsort(absd, kind="stable")
    ranks = np.empty(n)
    sorted_abs = absd[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_abs[j + 1] == sorted_abs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    w_obs = float(sum(r * (1 if x > 0 else -1) for r, x in zip(ranks, d)))
    out["w_signed_rank"] = round(w_obs, 2)
    if n < 5:
        return {**out, "test": None,
                "note": "n<5 — 검정 대신 기술통계(논문: leave-one-out 병기)"}
    if n <= 12:
        # 부호 있는 W = Σ sign·rank 전수열거 — 양·음 미러 꼬리 모두 계산
        sums = np.array([sum(r * s for r, s in zip(ranks, signs))
                         for signs in itertools.product((-1, 1), repeat=n)])
        p = float(np.mean(np.abs(sums) >= abs(w_obs) - 1e-9))
        out.update({"test": "wilcoxon_exact_two_sided", "p_value": p})
    else:
        mu, var = 0.0, n * (n + 1) * (2 * n + 1) / 6.0
        # 동순위 분산 보정
        _, counts = np.unique(absd, return_counts=True)
        var -= float(sum(c ** 3 - c for c in counts if c > 1)) / 2
        if var <= 0:
            return {**out, "test": None, "note": "분산 0 — 검정 불가"}
        z = (abs(w_obs) - 0.5) / var ** 0.5   # 연속성 보정
        p = float(2 * (1 - 0.5 * (1 + _phi_abs(z))))
        out.update({"test": "wilcoxon_normal_approx_two_sided", "p_value": p,
                    "z": round(z, 4)})
    return out


def _phi_abs(z: float) -> float:
    """표준정규 CDF(|z|) — erf 없는 환경 대비 급수 근사( 충분 정밀)."""
    import math

    t = 1.0 / (1.0 + 0.2316419 * abs(z))
    poly = t * (0.319381530 + t * (-0.356563782 + t * (1.781477937
            + t * (-1.821255978 + t * 1.330274429))))
    return 1.0 - math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi) * poly


def holm(pvals: list[float]) -> list[float]:
    """Holm 단계적 보정 — p_adj[i] = max_{j<=i}( (m-j) p_(j) ), 상한 1."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = max(prev, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, val)
        prev = adj[idx]
    return adj


def describe(values: list[float]) -> dict:
    """§4.8 소표본 보고 — 평균±표준편차 + leave-one-out 평균 범위.

    사전등록("시퀀스 수 부족 시 leave-one-out 평균±편차")의 기계 판독형:
    loo_range = 각 비디오를 하나씩 빼고 계산한 평균의 (최소, 최대) —
    n=3 에서 어느 한 비디오가 결과를 지배하는지 즉시 드러낸다.
    """
    import numpy as np
    vals = [float(v) for v in values]
    if not vals:
        return {"n": 0, "mean": None, "sd": None, "loo_range": None}
    loo = sorted(sum(vals[:i] + vals[i + 1:]) / (len(vals) - 1)
                 for i in range(len(vals))) if len(vals) > 1 else None
    # sd 는 모집단 표준편차(ddof=0) — paper_fig_data rmse_agg.dev(5.88) 와
    # 동일 관례(사전등록 보고 일관성 우선).
    return {"n": len(vals),
            "mean": round(float(np.mean(vals)), 4),
            "sd": round(float(np.std(vals)), 4),
            "loo_range": (round(loo[0], 4), round(loo[-1], 4)) if loo else None}


def analyze(pairs: list[tuple[str, str, str]], metric: str) -> dict:
    """pairs: [(a_label, a_run, b_label, b_run)] 형태 아님 — (label, run) 쌍들에서
    첫 번째가 제안, 나머지와 각각 비교한다."""
    runs = {label: metric_by_video(Path(r), metric) for label, r in pairs}
    proposal = pairs[0][0]
    shared = set(runs[proposal])
    for label, _ in pairs[1:]:
        shared &= set(runs[label])
    shared = sorted(shared)
    tests = []
    for label, _ in pairs[1:]:
        deltas = [runs[proposal][v] - runs[label][v] for v in shared]
        res = wilcoxon_signed_rank(deltas)
        import numpy as np
        tests.append({
            "comparison": f"{proposal} vs {label}", "metric": metric,
            "videos": shared,
            "proposal_mean": round(float(np.mean([runs[proposal][v] for v in shared])), 4),
            "baseline_mean": round(float(np.mean([runs[label][v] for v in shared])), 4),
            "delta_mean": round(float(np.mean(deltas)), 4),
            "delta_median": round(float(np.median(deltas)), 4),
            "proposal_better_videos": int(sum(d < 0 for d in deltas)),
            # §4.8 소표본 보고(n<5 로 검정 생략 시 본 필드가 주 보고)
            "proposal_desc": describe([runs[proposal][v] for v in shared]),
            "baseline_desc": describe([runs[label][v] for v in shared]),
            **res,
        })
    tested = [t for t in tests if t.get("p_value") is not None]
    if tested:
        adj = holm([t["p_value"] for t in tested])
        for t, a in zip(tested, adj):
            t["p_holm"] = a
    return {"metric": metric, "proposal": proposal, "n_videos": len(shared),
            "pairs": [{"label": lb, "run": r} for lb, r in pairs],
            "per_video": {v: {lb: runs[lb].get(v) for lb, _ in pairs}
                          for v in shared},
            "tests": tests}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pair", action="append", required=True, metavar="LABEL=RUN",
                    help="변형 run (label=runs/...). 첫 항목이 제안")
    ap.add_argument("--metric", default="rmse_lesion_median")
    ap.add_argument("--output", default=None, help="결과 JSON 경로(미지정 시 콘솔만)")
    args = ap.parse_args(argv)

    pairs = []
    for spec in args.pair:
        label, _, run = spec.partition("=")
        if not label or not run:
            ap.error(f"--pair 형식 오류: {spec} (LABEL=RUN)")
        pairs.append((label, run))

    result = analyze(pairs, args.metric)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"[stats] {args.metric} → {args.output}")
    for t in result["tests"]:
        p = t.get("p_value")
        ph = f" p={p:.4f}" if p is not None else ""
        phm = f" p_holm={t['p_holm']:.4f}" if "p_holm" in t else ""
        print(f"  {t['comparison']:<24} Δmean={t['delta_mean']:>9.4f} "
              f"({t['proposal_better_videos']}/{len(t['videos'])} 우세){ph}{phm}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
