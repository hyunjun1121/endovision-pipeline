# -*- coding: utf-8 -*-
"""SAM 2 입력 공정성 지표(§4-5 사전등록 · #64 실험용).

정의(운영 정의 — 근거: SUN-SEG 평가 관례의 Dice(gewelsji/VPS) 와 폴립
카운팅 문헌의 fragmentation rate[Parolari ISBI 2025] 에 준거):

- dice(pred, gt) — 이진 마스크(0/1 또는 0/255) Dice. GT 비어있으면 평가에서
  제외(공정성 축은 병변 보임 프레임 품질). GT 비음+예측 공석 = 0.
- series_metrics(pred_masks, gt_masks, eval_stems) — 평가 프레임 집합 E 에서:
    mean_dice    = E 중 GT 비음 프레임의 Dice 평균(예측 부재는 0으로 카운트)
    dropout_rate = E 중 GT 비음 프레임에서 예측 마스크 부재/공석 비율
                   (=트랙 단절률 — 선택 입력이 마스크 공급을 끊는지)
  두 레짐(전프레임 전파 vs keyframe 윈도우 전파)을 같은 프레임 집합에서
  비교하는 것이 공정성 실험의 본체(스크립트 #64 참조).
"""

from __future__ import annotations

import numpy as np


def _binary(m) -> np.ndarray:
    arr = np.asarray(m)
    return arr > 0


def dice(pred, gt) -> float:
    p, g = _binary(pred), _binary(gt)
    denom = p.sum() + g.sum()
    if denom == 0:
        return 1.0        # 둘 다 비음 — 평가 집합에서는 원래 제외되는 경우
    return float(2.0 * np.logical_and(p, g).sum() / denom)


def gt_bbox(mask) -> tuple[int, int, int, int]:
    """GT 마스크에서 픽셀 박스(x1,y1,x2,y2) — SAM 2 프롬프트 유도용."""
    ys, xs = np.nonzero(_binary(mask))
    if len(xs) == 0:
        raise ValueError("빈 GT 마스크 — 프롬프트 유도 불가")
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def keyframe_indices(pos_idx: list[int], n: int,
                     ratio: float = 0.0642, kmin: int = 3) -> list[int]:
    """GT 양성 프레임 인덱스 내에서 등간격 keyframe 선정(첫·끝 양성 보장).

    박스 프롬프트는 GT 박스에서 유도되므로 keyframe 은 양성 프레임이어야
    한다 — 전체 프레임 범위 등간격은 빈-마스크 프레임을 칠 수 있다
    (2026-09-07 3차 정정: PolypGen 빈-마스크 관례에서 프롬프트 크래시).
    k = max(kmin, round(ratio·n)) 목표 개수(±1), 양성 수가 적으면 전체 양성.
    """
    if not pos_idx:
        return []
    k = max(kmin, round(ratio * n))
    step_i = max(1, (len(pos_idx) - 1) // max(1, k - 1))
    return sorted(set(pos_idx[::step_i]) | {pos_idx[0], pos_idx[-1]})


def series_metrics(pred_masks: dict, gt_masks: dict,
                   eval_stems: list[str]) -> dict:
    """eval_stems: 이 레짐이 기록을 담당하는 프레임 스템 집합(순서 무관).

    pred_masks: {stem: 배열 또는 None(부재)} — 전파 결과 재그룹.
    gt_masks:   {stem: 배열}.
    """
    gt_pos = [s for s in eval_stems
              if s in gt_masks and _binary(gt_masks[s]).any()]
    if not gt_pos:
        return {"n_eval": len(eval_stems), "n_gt_pos": 0,
                "mean_dice": None, "dropout_rate": None}
    dices, dropped = [], 0
    for s in gt_pos:
        p = pred_masks.get(s)
        if p is None or not _binary(p).any():
            dices.append(0.0)
            dropped += 1
        else:
            dices.append(dice(p, gt_masks[s]))
    return {"n_eval": len(eval_stems), "n_gt_pos": len(gt_pos),
            "mean_dice": float(np.mean(dices)),
            "dropout_rate": dropped / len(gt_pos)}
