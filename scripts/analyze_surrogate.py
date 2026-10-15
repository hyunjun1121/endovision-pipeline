# -*- coding: utf-8 -*-
"""대리지표 검증(§4-5·사전등록) — T2 준정량 지표 × T1 진GT 품질 상관 분석.

입력: server/63_surrogate_validation 수집물 surrogate_pairs.json
  {"units": [{"run","arm","video","track","selection_mode",
              "surrogates": {processed_ratio, n_selected, n_candidates,
                             n_nodes, coverage?, ...},
              "gt": {rmse_lesion_median, chamfer_median, absrel_median}}],
   ...}
  — GT 없는 유닛(gt null)은 수집 단계에서 이미 제외되어 있다(REAL-Colon).

출력: JSON — 지표쌍×그룹(pooled/per-arm/per-video)별 Spearman ρ 와 순열 p.
  n<5 쌍은 검정하지 않고 기술만(analyze_stats 의 n<5 정책 계승).
  순열검정: n≤8 전열거(n!), 초과 시 시드 고정 몬테카를로 20000.
  scipy 무의존 — 평균 동순위 순위+Spearman=rank Pearson 자체 구현.

--plot 지정 시 산점 다중패널(대리지표 × rmse, pooled)을 Agg 로 출력.

실행 예:
  python scripts/analyze_surrogate.py --pairs surrogate_pairs.json \\
      --output surrogate_validation.json --plot surrogate_scatter.png
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from pathlib import Path

SURROGATE_KEYS = ("processed_ratio", "n_selected", "n_candidates",
                  "n_nodes", "coverage")
GT_KEYS = ("rmse_lesion_median", "chamfer_median", "absrel_median")
MIN_N = 5                 # 검정 최소 쌍 수(analyze_stats 정책 계승)
EXACT_MAX_N = 8           # 순열 전열거 상한
MC_PERMS = 20_000
MC_SEED = 20260905


def _ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        r = (i + j) / 2 + 1.0                    # 동순위 평균 순위
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    return ranks


def _pearson(a: list[float], b: list[float]) -> float:
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    da = [x - ma for x in a]
    db = [x - mb for x in b]
    num = sum(x * y for x, y in zip(da, db))
    den = (sum(x * x for x in da) * sum(y * y for y in db)) ** 0.5
    return num / den if den else 0.0


def spearman(xs: list[float], ys: list[float]) -> float:
    return _pearson(_ranks(xs), _ranks(ys))


def perm_pvalue(xs: list[float], ys: list[float]) -> tuple[float, str]:
    """양측 순열 p — |ρ_perm| ≥ |ρ_obs| 비율."""
    rho = abs(spearman(xs, ys))
    n = len(ys)
    if n <= EXACT_MAX_N:
        perms = (list(p) for p in itertools.permutations(range(n)))
        total = hit = 0
        for p in perms:
            total += 1
            if abs(spearman(xs, [ys[i] for i in p])) >= rho - 1e-12:
                hit += 1
        return hit / total, f"exact_{total}perms"
    rng = random.Random(MC_SEED)
    hit = 0
    for _ in range(MC_PERMS):
        shuf = ys[:]
        rng.shuffle(shuf)
        if abs(spearman(xs, shuf)) >= rho - 1e-12:
            hit += 1
    return hit / MC_PERMS, f"montecarlo_{MC_PERMS}"


def _groups(units: list[dict]) -> dict[str, dict[str, list[dict]]]:
    """그룹화 — pooled / arm 별 / video 평균(유닛→비디오 평균 후 상관)."""
    out: dict[str, dict[str, list[dict]]] = {"pooled": {"__all__": units}}
    by_arm: dict[str, list[dict]] = {}
    for u in units:
        by_arm.setdefault(u["arm"], []).append(u)
    out["arm"] = by_arm
    by_video: dict[str, list[dict]] = {}
    for u in units:
        by_video.setdefault(u["video"], []).append(u)
    return out


def _video_means(units: list[dict]) -> list[dict]:
    vids: dict[str, list[dict]] = {}
    for u in units:
        vids.setdefault(u["video"], []).append(u)

    def mean(rows: list[dict], key: str, sub: str) -> float:
        vals = [r[sub][key] for r in rows if r[sub].get(key) is not None]
        return sum(vals) / len(vals) if vals else float("nan")

    rows = []
    for vid, rs in vids.items():
        row = {"run": vid, "arm": "video-mean", "video": vid,
               "track": f"{vid}:mean",
               "selection_mode": rs[0].get("selection_mode", "")}
        row["surrogates"] = {k: mean(rs, k, "surrogates")
                             for k in SURROGATE_KEYS
                             if rs[0]["surrogates"].get(k) is not None}
        row["gt"] = {k: mean(rs, k, "gt") for k in GT_KEYS
                     if rs[0]["gt"].get(k) is not None}
        rows.append(row)
    return rows


def analyze(units: list[dict]) -> dict:
    results = []
    groups = [("pooled", "__all__", units)]
    by_arm: dict[str, list[dict]] = {}
    for u in units:
        by_arm.setdefault(u["arm"], []).append(u)
    groups += [("arm", a, us) for a, us in sorted(by_arm.items())]
    vmeans = _video_means(units)
    groups.append(("video-mean", "__all__", vmeans))

    for gname, gkey, rows in groups:
        for sk in SURROGATE_KEYS:
            for gk in GT_KEYS:
                pairs = [(r["surrogates"][sk], r["gt"][gk]) for r in rows
                         if r["surrogates"].get(sk) is not None
                         and r["gt"].get(gk) is not None]
                n = len(pairs)
                entry = {"group": gname, "key": gkey, "surrogate": sk,
                         "gt": gk, "n": n}
                if n == 0:
                    continue
                xs, ys = (list(p) for p in zip(*pairs))
                # 완전 동순위(상수) 축은 ρ 미정의 — 기술만.
                if len(set(xs)) < 2 or len(set(ys)) < 2:
                    entry.update({"rho": None, "p": None,
                                  "note": "degenerate (constant axis)"})
                elif n < MIN_N:
                    entry.update({"rho": round(spearman(xs, ys), 4),
                                  "p": None, "note": f"n<{MIN_N}, "
                                  "descriptive only"})
                else:
                    p, method = perm_pvalue(xs, ys)
                    entry.update({"rho": round(spearman(xs, ys), 4),
                                  "p": round(p, 5), "perm": method})
                results.append(entry)
    return {"n_units": len(units), "n_video_means": len(vmeans),
            "min_n": MIN_N, "results": results}


def plot(units: list[dict], dest: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = [k for k in SURROGATE_KEYS
            if any(u["surrogates"].get(k) is not None for u in units)]
    fig, axes = plt.subplots(1, len(keys),
                             figsize=(3.1 * len(keys), 3.0), dpi=200)
    if len(keys) == 1:
        axes = [axes]
    arms = sorted({u["arm"] for u in units})
    colors = dict(zip(arms, ["#0072B2", "#D55E00", "#009E73", "#8C8C8C",
                             "#CC79A7", "#E69F00", "#56B4E9", "#000000"]))
    for ax, sk in zip(axes, keys):
        for u in units:
            if u["surrogates"].get(sk) is None or \
                    u["gt"].get("rmse_lesion_median") is None:
                continue
            ax.plot(u["surrogates"][sk], u["gt"]["rmse_lesion_median"],
                    "o", ms=3, alpha=0.7,
                    color=colors.get(u["arm"], "#333333"))
        ax.set_xlabel(sk, fontsize=8)
        ax.set_ylabel("rmse_lesion_median (mm)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.legend(arms, loc="upper center", ncol=min(len(arms), 8),
               fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", required=True, type=Path,
                    help="surrogate_pairs.json (server #63 수집물)")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--plot", type=Path, default=None)
    args = ap.parse_args()

    data = json.loads(args.pairs.read_text(encoding="utf-8"))
    units = [u for u in data["units"]
             if u.get("gt") and u["gt"].get("rmse_lesion_median") is not None]
    dropped = len(data["units"]) - len(units)
    out = analyze(units)
    out["source"] = str(args.pairs)
    out["n_input_units"] = len(data["units"])
    out["n_dropped_no_gt"] = dropped
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    tested = [r for r in out["results"] if r.get("p") is not None]
    print(f"OK {args.output} — units={len(units)} (no-GT 제외 {dropped})"
          f"·결과 {len(out['results'])}항(검정 {len(tested)}·기술 "
          f"{len(out['results']) - len(tested)})")
    if args.plot:
        plot(units, args.plot)
        print(f"OK {args.plot}")


if __name__ == "__main__":
    main()
