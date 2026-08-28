"""[기여 2] 병변 중심 keyframe 선별·예산 배분 (구현계획 §6 2순위).

- greedy_select: 유틸리티 내림차순 그리디 + 최소 시차(프레임 간격) 다양성 제약.
- select_keyframes: greedy 위에 min_keyframes 보장 — 결과가 하한 미달이고
  스팬이 수용 가능하면 earliest-fit 체인 골격 + utility 국소 교체 폴백
  (2026-08-25 #27 라이브 실측: 39F 스팬·min_sep 15 에서 greedy 가 2선택 후
  데드엔드 — greedy 는 개수를 보장하지 않는다).
- allocate_budget: 병변 우선순위 비례 예산 배분(최대 잔여법), track별 하한·상한.
- uniform_select / mode="all": SCI 베이스라인(B1 균등 샘플링·B0 전체 프레임) —
  제안과 동일 예산·동일 엔진에서 "선별 규칙의 이득"만 분리하는 대조군.
  B1/B0 은 유틸리티·min_sep·min_k 를 전혀 보지 않는다(규칙 없음이 규칙).

순수 함수만 사용(torch 불필요) → 단위 테스트로 동작 보장.
"""

from __future__ import annotations

import numpy as np


def greedy_select(
    candidates: list[dict],
    budget: int,
    min_sep: int,
) -> list[dict]:
    """후보(frame 인덱스 idx 포함)에서 예산·최소간격 제약 하 그리디 선택.

    candidates: [{frame_id, idx, utility, ...}]
    반환: idx 오름차순 선택 목록.
    """
    if budget <= 0:
        return []
    ordered = sorted(candidates, key=lambda c: (-c["utility"], c["idx"]))
    chosen: list[dict] = []
    for cand in ordered:
        if len(chosen) >= budget:
            break
        if all(abs(cand["idx"] - c["idx"]) >= min_sep for c in chosen):
            chosen.append(cand)
    return sorted(chosen, key=lambda c: c["idx"])


def _earliest_fit_chain(sorted_cands: list[dict], min_sep: int) -> list[dict]:
    """정방향 스캔 최장 체인 — min_sep 제약 하 최대 선택 가능 수의 골격.

    연속 원소 간격 ≥ min_sep 인 체인의 어떤 부분수열도 간격 제약을 유지한다.
    """
    chain: list[dict] = []
    last: int | None = None
    for c in sorted_cands:
        if last is None or c["idx"] - last >= min_sep:
            chain.append(c)
            last = c["idx"]
    return chain


def _improve_by_utility(picks: list[dict], sorted_cands: list[dict],
                        min_sep: int) -> list[dict]:
    """골격 각 슬롯을 인접 간격을 깨지 않는 창에서 최대 utility 로 교체.

    좌→우 처리: 하한은 갱신된 직전 선택 + min_sep, 상한은 원래 다음 선택 − min_sep.
    원래 선택이 항상 창 안에 남으므로 공집합이 없고, 모든 인접 쌍 간격 ≥ min_sep
    이 유지된다(이후 슬롯 교체는 직전 갱신값 기준 하한을 다시 지킨다).
    """
    out = list(picks)
    for i in range(len(out)):
        lo = out[i - 1]["idx"] + min_sep if i > 0 else None
        hi = picks[i + 1]["idx"] - min_sep if i + 1 < len(picks) else None
        window = [c for c in sorted_cands
                  if (lo is None or c["idx"] >= lo) and (hi is None or c["idx"] <= hi)]
        if window:
            out[i] = max(window, key=lambda c: (c["utility"], -c["idx"]))
    return out


def select_keyframes(
    candidates: list[dict],
    budget: int,
    min_sep: int,
    min_k: int = 0,
) -> tuple[list[dict], str]:
    """min_keyframes 보장 keyframe 선별.

    1단계 utility greedy → 선택 수가 min_k 미만이고 스팬이 min_k 를 수용
    가능하면(earliest-fit 체인 ≥ min_k) 2단계 폴백: 체인을 min_k 개로 균등
    서브샘플한 골격을 utility 국소 교체로 다듬는다.

    반환: (선택 목록[idx 오름차순], mode)
      mode = "utility_greedy"   greedy 결과 그대로(하한 충족 또는 하한 미지정)
             "min_k_fallback"   폴백으로 min_k 개 보장
             "span_infeasible"  스팬 자체가 min_k 미수용 — greedy 결과 그대로
    """
    selected = greedy_select(candidates, budget, min_sep)
    k = min(min_k, budget)
    if k <= 1 or len(selected) >= k or not candidates:
        return selected, "utility_greedy"
    srt = sorted(candidates, key=lambda c: c["idx"])
    chain = _earliest_fit_chain(srt, min_sep)
    if len(chain) < k:
        return selected, "span_infeasible"
    picks = [chain[round(j * (len(chain) - 1) / (k - 1))] for j in range(k)]
    return _improve_by_utility(picks, srt, min_sep), "min_k_fallback"


def allocate_budget(
    track_weights: dict[str, float],
    total: int,
    min_k: int,
    cap: int,
) -> dict[str, int]:
    """track 가중치 비례 정수 예산 배분(최대 잔여법).

    1) 모든 track에 min_k 보장 → 2) 남은 예산을 가중치 비례 배분(상한 cap).
    total < min_k·N 인 경우 min_k 를 우선한다(예산 상향 없이는 불가능한 경우만 단축).
    """
    ids = list(track_weights)
    if not ids:
        return {}
    alloc = {tid: min_k for tid in ids}
    if total < sum(alloc.values()):
        # 예산 부족: 균등 분배(정수), 나머지는 가중치 순
        base = total // len(ids)
        rem = total - base * len(ids)
        order = sorted(ids, key=lambda t: -track_weights[t])
        alloc = {}
        for i, tid in enumerate(ids):
            alloc[tid] = base + (1 if order.index(tid) < rem else 0)
        return {t: max(0, min(v, cap)) for t, v in alloc.items()}
    remaining = total - sum(alloc.values())
    w = np.array([max(track_weights[t], 0.0) for t in ids], dtype=np.float64)
    if w.sum() <= 0:
        w = np.ones(len(ids))
    # 상한 여유분 기준으로 비례 배분 (floor + 최대 잔여법 — 초과 분배 없음)
    room = np.array([max(cap - alloc[t], 0) for t in ids], dtype=np.float64)
    if room.sum() <= 0 or remaining <= 0:
        return alloc
    exact = w / w.sum() * remaining
    share = np.minimum(room, np.floor(exact)).astype(int)
    left = remaining - int(share.sum())
    order = np.argsort(-(exact - share))  # 소수부 큰 순서
    for i in order:
        if left <= 0:
            break
        if room[i] - share[i] > 0:
            share[i] += 1
            left -= 1
    for t, s in zip(ids, share):
        alloc[t] = min(alloc[t] + int(s), cap)
    return alloc


def track_priority(track: dict) -> float:
    """예산 배분 우선순위: 관찰 지속시간 × 프롬프트 신뢰(있을 경우)."""
    duration = track["frame_end"] - track["frame_start"] + 1
    conf = float(track.get("prompt_confidence", 1.0))
    return max(duration, 1) * conf


def uniform_select(candidates: list[dict], budget: int) -> list[dict]:
    """B1 베이스라인 — 후보 스팬의 등간격 샘플링 (utility 불사용).

    같은 예산을 받고 순서만 idx 로 정하는 규칙: linspace 위치 선택.
    후보 수 ≤ 예산이면 전체(=예산이 남아도 균등 규칙상 전부 처리).
    """
    if budget <= 0 or not candidates:
        return []
    srt = sorted(candidates, key=lambda c: c["idx"])
    if len(srt) <= budget:
        return srt
    pos = np.linspace(0, len(srt) - 1, budget, dtype=int)
    return [srt[i] for i in pos]


def select_for_track(
    candidates: list[dict],
    budget: int,
    min_sep: int,
    min_k: int = 0,
    mode: str = "greedy",
) -> dict:
    """한 track에 대한 선별 실행 + 효율 지표(처리 프레임 비율).

    mode: "greedy"(제안) | "uniform"(B1) | "all"(B0 — 예산 무시 전체 처리).
    """
    if mode == "all":
        selected = sorted(candidates, key=lambda c: c["idx"])
        sel_mode = "all"
    elif mode == "uniform":
        selected = uniform_select(candidates, budget)
        sel_mode = "uniform"
    else:
        selected, sel_mode = select_keyframes(candidates, budget, min_sep, min_k)
    return {
        "keyframes": selected,
        "selection_mode": sel_mode,
        "n_candidates": len(candidates),
        "n_selected": len(selected),
        "processed_ratio": (len(selected) / len(candidates)) if candidates else 0.0,
    }
