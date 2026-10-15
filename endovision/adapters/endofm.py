"""EndoFM 어댑터 — 재식별 임베딩 (기여 1 의 외관 성분).

ColonSLAM 계열이 실제 사용한 특징 추출기(도메인·호환성 근거, 대체제 문서 §2B).
가중치는 Drive 배포 — 링크 부식 대비 위크0 전량 백업(구현계획 §12).
실제 로딩 코드는 가중치 확보 후 레포 API 확인 시점에 채운다(아래 run_real).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from . import Availability, repo_available


def available(cfg: dict) -> Availability:
    reasons, warnings = [], []
    ok, msg = repo_available(cfg, "Endo-FM")
    if not ok:
        reasons.append(msg)
    try:
        import torch  # noqa: F401
    except ImportError:
        reasons.append("torch 미설치")
    ckpt = Path(cfg.get("embedding", {}).get("endofm", {}).get("ckpt", "weights/endofm/endofm.pth"))
    if not ckpt.exists():
        reasons.append(f"가중치 없음: {ckpt} (Drive 배포 — 위크0 백업)")
    warnings.append("로딩 경로 검증됨(eval_finetune.py 원 블록) — CLS 768차원 정규화 출력")
    return Availability(ok=not reasons, reasons=reasons, warnings=warnings)


def run_real(frame_paths: list[str], cfg: dict) -> np.ndarray:
    """검증된 로딩 경로(externals/Endo-FM, 클론 확인 2026-08-23):

    - 모델: models.get_vit_base_patch16_224(cfg, no_head=True) — yacs 스타일 cfg 필요
    - 가중치: torch.load 후 "teacher" → "backbone." 접두사 제거(rename) —
      eval_finetune.py L92-99 의 원 로딩 블록과 동일 절차
    - 프로토콜: 체크포인트는 divST 사전학습(시간 모듈 키 97개 포함 247키)이나
      space_only 빌드는 시간 모듈을 생성하지 않음 — 공간 150키 전량 적재,
      시간 키는 strict=False 로 미사용(#22 양방향 게이트로 확증)
    - 임베딩: VisionTransformer.forward 의 CLS 토큰(x[:,0], 768차원) → L2 정규화
    - 체크포인트(Drive): 1H7B91Ewm4QkZRsnUk1Bn0IQch5P8C7Xl (README 183행)
    - 캐싱: 2.2GB 모델을 track마다 재로드하지 않는다(프로세스 단위 캐시 —
      s03 가 track별로 반복 호출. (externals 루트, ckpt 경로) 가 같으면 재사용).
    """
    import cv2
    import torch
    import torch.nn.functional as F

    model = _cached_model(cfg)

    # 배치 — 프레임 단위 forward(구현 초기값 1)는 ViT-B/16 에서 GPU를 거의
    # 쓰지 않는다(#46 다중 GPU 정비). embedding.endofm.batch 로 상향.
    batch = max(1, int((cfg.get("embedding") or {}).get("endofm", {}).get("batch", 32)))
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda()
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
    embs = []
    with torch.no_grad():
        for lo in range(0, len(frame_paths), batch):
            imgs = []
            for p in frame_paths[lo:lo + batch]:
                img = cv2.imread(str(p))
                if img is None:
                    # cv2 는 실패 시 None 반환 — resize assertion 보다 경로를 명시한다
                    raise FileNotFoundError(f"Endo-FM 프레임 읽기 실패 — 경로 확인: {p}")
                img = cv2.resize(img, (224, 224))
                imgs.append(torch.from_numpy(img[:, :, ::-1].copy())
                            .permute(2, 0, 1).float() / 255.0)
            x = (torch.stack(imgs).cuda() - mean) / std
            # 상류 PatchEmbed 는 5D (B,C,T,H,W) 를 요구 — T=1 단일 프레임 feed.
            # space_only readout 은 프레임별 CLS 의 시간 평균이므로 T=1 → 그 프레임 CLS.
            embs.append(model(x.unsqueeze(2)).cpu())
    emb = F.normalize(torch.cat(embs), dim=1).numpy()
    return emb


_MODEL_CACHE: dict[tuple, object] = {}


def _cached_model(cfg: dict):
    """(externals 루트, ckpt 절대경로) 키 프로세스 단위 모델 캐시."""
    from types import SimpleNamespace
    import sys as _sys

    import torch

    root = Path(cfg["paths"]["externals_root"]) / "Endo-FM"
    ckpt_path = Path(cfg.get("embedding", {}).get("endofm", {}).get("ckpt",
                                                                   "weights/endofm/endofm.pth"))
    key = (str(root), str(ckpt_path))
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    if str(root) not in _sys.path:
        _sys.path.insert(0, str(root))
    from models import get_vit_base_patch16_224

    ts = SimpleNamespace(ATTENTION_TYPE="space_only", PRETRAINED_MODEL="")
    ns = SimpleNamespace(
        DATA=SimpleNamespace(TRAIN_CROP_SIZE=224, NUM_FRAMES=8),
        MODEL=SimpleNamespace(NUM_CLASSES=0),
        TIMESFORMER=ts,
    )
    model = get_vit_base_patch16_224(ns, no_head=True)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if "teacher" in ckpt:
        ckpt = ckpt["teacher"]
    renamed = {k[len("backbone."):]: v for k, v in ckpt.items() if k.startswith("backbone.")}
    model.load_state_dict(renamed, strict=False)
    model.eval().cuda()
    _MODEL_CACHE[key] = model
    return model


def mock_embed(frame_paths: list[str], cfg: dict, seed_key: str, dim: int = 64) -> np.ndarray:
    """시드 고정 정규화 랜덤 임베딩 — seed_key 별로 결정론적.

    계약: [N, D], L2 정규화. 동일 seed_key → 동일 벡터(재현성 검증용).
    """
    seed = int.from_bytes(hashlib.sha256(seed_key.encode()).digest()[:4], "little")
    rng = np.random.default_rng(seed)
    emb = rng.normal(size=(len(frame_paths), dim))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
    return emb


def embed(frame_paths: list[str], cfg: dict, seed_key: str = "video") -> np.ndarray:
    if cfg.get("embedding", {}).get("backend") == "mock":
        return mock_embed(frame_paths, cfg, seed_key)
    return run_real(frame_paths, cfg)
