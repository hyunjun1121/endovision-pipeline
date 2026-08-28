"""프레임·마스크 품질 특징 및 keyframe 유틸리티 점수.

구현계획 §6 (기여 2): S(f) = 선명도·시차·가시성 − 가림·반사광.
모든 특징은 [0,1] 로 정규화한다(기준점 feature_refs — dev 동결 대상 잠정치).
numpy/cv2 만 사용: torch 없이 어디서든 실행·테스트 가능.
"""

from __future__ import annotations

import cv2
import numpy as np


def sharpness(img_bgr: np.ndarray, ref: float = 500.0) -> float:
    """라플라시안 분산 기반 선명도 → [0,1]."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return float(np.clip(var / max(ref, 1e-6), 0.0, 1.0))


def specular_ratio(img_bgr: np.ndarray) -> float:
    """반사광(젖은 점막의 하이라이트) 비율 → [0,1]. HSV에서 V↑·S↓ 픽셀."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    v, s = hsv[..., 2].astype(np.float32) / 255.0, hsv[..., 1].astype(np.float32) / 255.0
    return float(np.mean((v > 0.92) & (s < 0.10)))


def mask_visibility(mask: np.ndarray, area_ref: float = 0.01) -> float:
    """병변 가시성: 마스크 면적비 / 기준면적 → [0,1]."""
    if mask is None:
        return 0.0
    area = float(np.count_nonzero(mask)) / mask.size
    return float(np.clip(area / max(area_ref, 1e-6), 0.0, 1.0))


def mask_occlusion(mask: np.ndarray | None, ref_area: float | None) -> float:
    """가림 추정: 기준(트랙 중위) 면적 대비 면적 감소 → [0,1]."""
    if mask is None or not ref_area or ref_area <= 0:
        return 1.0  # 마스크 소실 = 최대 가림
    area = float(np.count_nonzero(mask)) / mask.size
    return float(np.clip((ref_area - area) / ref_area, 0.0, 1.0))


def disparity_embedding(emb_a: np.ndarray, emb_b: np.ndarray, ref: float = 0.30) -> float:
    """시차 대리지표: EndoFM 임베딩 코사인 거리 / 기준 → [0,1]."""
    a, b = np.asarray(emb_a, dtype=np.float64), np.asarray(emb_b, dtype=np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    cos = float(np.dot(a, b) / (na * nb))
    return float(np.clip((1.0 - cos) / max(ref, 1e-6), 0.0, 1.0))


def compute_frame_features(
    img_bgr: np.ndarray,
    mask: np.ndarray | None,
    ref_area: float | None = None,
    emb: np.ndarray | None = None,
    track_ref_emb: np.ndarray | None = None,
    refs: dict | None = None,
) -> dict:
    """한 프레임의 특징 dict. refs = selection.feature_refs."""
    refs = refs or {}
    sharp_ref = refs.get("sharp_ref", 500.0)
    area_ref = refs.get("area_ref", 0.01)
    disp_ref = refs.get("disp_ref", 0.30)
    feats = {
        "sharpness": sharpness(img_bgr, sharp_ref),
        "specular": specular_ratio(img_bgr),
        "visibility": mask_visibility(mask, area_ref) if mask is not None else 0.0,
        "occlusion": mask_occlusion(mask, ref_area),
        "disparity": (
            disparity_embedding(emb, track_ref_emb, disp_ref)
            if emb is not None and track_ref_emb is not None
            else 0.0
        ),
    }
    return feats


def utility(feats: dict, weights: dict) -> float:
    """S(f) = Σ w·특징 (occlusion·specular 가중치는 음수로 설정됨)."""
    terms = {
        "sharpness": feats.get("sharpness", 0.0),
        "disparity": feats.get("disparity", 0.0),
        "visibility": feats.get("visibility", 0.0),
        "occlusion": feats.get("occlusion", 0.0),
        "specular": feats.get("specular", 0.0),
    }
    s = sum(weights.get(k, 0.0) * v for k, v in terms.items())
    return float(max(0.0, s))
