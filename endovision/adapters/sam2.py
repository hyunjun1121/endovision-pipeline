"""SAM 2 어댑터 — 병변 masklet (video predictor, 박스 프롬프트).

프롬프트 소스(구현계획 §4): REAL-Colon 프레임 박스(gt_boxes) 또는
운영자 박스(operator_box — C3VD/C3VDv2, 기록됨). GT 마스크는 박스로 변환.

실제 경로는 externals/sam2 를 sys.path 에 넣고 공식 API 사용:
  build_sam2_video_predictor → init_state → add_new_points_or_box → propagate_in_video

관찰-세그먼트 윈도우 전파(#35): 프롬프트의 "object" 키(없으면 단일 묶음)별로
객체를 나누고, 각 객체는 [첫 프롬프트, 마지막 프롬프트+extend_frames] 윈도우로
init_state 한다. 전체 검사(4.5만 프레임)를 한 텐서로 올리지 않고(≈142GB),
track이 관찰 단위가 되도록 분리한다 — 같은 병변의 재관찰 세그먼트 통합은
s04 정체성 기여가 담당. 첫 프롬프트 이전 프레임은 원래 전파되지 않으므로
윈도우 시작 = 첫 프롬프트는 전체 영상 전파와 결과가 동일하다.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

import cv2
import numpy as np

from . import Availability, repo_available, repo_path

SAM2_CONFIGS = {
    "tiny": "configs/sam2.1/sam2.1_hiera_t.yaml",
    "small": "configs/sam2.1/sam2.1_hiera_s.yaml",
    "base_plus": "configs/sam2.1/sam2.1_b+.yaml",
    "large": "configs/sam2.1/sam2.1_hiera_l.yaml",
}


def available(cfg: dict) -> Availability:
    reasons = []
    ok, msg = repo_available(cfg, "sam2")
    if not ok:
        reasons.append(msg)
    try:
        import torch  # noqa: F401
    except ImportError:
        reasons.append("torch 미설치")
    les = cfg.get("lesion", {}).get("sam2", {})
    ckpt = Path(les.get("ckpt", "weights/sam2/sam2.1_hiera_large.pt"))
    if not ckpt.exists():
        reasons.append(f"체크포인트 없음: {ckpt}")
    return Availability(ok=not reasons, reasons=reasons)


def _natural_key(p: Path) -> tuple:
    return tuple(int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name))


SAM2_JPEG_EXT = {".jpg", ".jpeg", ".JPG", ".JPEG"}


def _build_jpeg_cache(frame_paths: list[Path], cache: Path, cfg: dict) -> Path:
    """SAM 2 비디오 입력 계약 정규화 — 윈도우 프레임의 JPEG 캐시 구성.

    상류 load_video_frames 의 디렉터리 계약: ① .jpg/.jpeg 확장만 수집(PNG 은
    조용히 제외돼 "no images found" 로 직결) ② 파일명 스템을 int() 로 정렬.
    리스트 순서(= registry idx)대로 0..N-1 숫자명 캐시를 만든다.
    JPEG 입력은 하드링크(불가 시 복사)로 무재인코딩 — REAL-Colon 4.5만 프레임
    재인코딩(≈30분·≈30GiB) 회피, 비트 동일하여 추적 결과도 동일.
    PNG/기타는 jpeg_quality 로 재인코딩. 멱등: 파일 수가 같으면 재사용.
    """
    frames = [Path(f) for f in frame_paths]
    if not frames:
        raise RuntimeError("SAM 2 입력 프레임 없음(빈 윈도우)")
    cache.mkdir(parents=True, exist_ok=True)
    done = list(cache.glob("*.jpg"))
    if len(done) == len(frames):
        return cache
    q = int(cfg.get("frames", {}).get("jpeg_quality", 95))
    for i, f in enumerate(frames):
        dst = cache / f"{i:06d}.jpg"
        if dst.exists():
            continue
        if f.suffix.lower() in {".jpg", ".jpeg"}:
            try:
                os.link(f, dst)
                continue
            except OSError:  # 크로스디바이스 등 — 비트 동일 복사로 폴백
                shutil.copy2(f, dst)
        else:
            img = cv2.imread(str(f))
            if img is None:
                raise RuntimeError(f"프레임 읽기 실패: {f}")
            cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cache


def propagate(frame_paths: list, prompts: list[dict], out_dir: str | Path, cfg: dict) -> list[dict]:
    """실제 SAM 2 전파 — 관찰-세그먼트 윈도우별 init/propagate.

    frame_paths: 전개된 프레임 경로(순서 = registry idx).
    prompts: [{frame_idx, box:[x1,y1,x2,y2] 픽셀좌표, object?(추적 객체 키),
               gt_lesion?(평가용 GT id)}] — object 없는 프롬프트는 전부 한 객체.
    반환: [{track_id, idx, mask_path, object?, gt_lesion?}] (마스크 PNG 저장).
    """
    import torch
    _root = repo_path(cfg, "sam2")
    if str(_root) not in sys_path():
        sys_path().insert(0, str(_root))
    from sam2.build_sam import build_sam2_video_predictor

    les_cfg = cfg.get("lesion", {}).get("sam2", {})
    variant = les_cfg.get("variant", "large")
    extend = int(les_cfg.get("extend_frames", 90))
    n = len(frame_paths)
    if n == 0:
        raise RuntimeError("SAM 2 입력 프레임 없음(빈 프레임 레지스트리)")

    # 객체 그룹화 — 첫 프롬프트 순서대로 obj_id 부여(결정론)
    groups: dict[str, list[dict]] = {}
    for pr in sorted(prompts, key=lambda p: p["frame_idx"]):
        groups.setdefault(pr.get("object", ""), []).append(pr)
    obj_ids: dict[str, int] = {k: i + 1 for i, k in enumerate(groups)}

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    predictor = build_sam2_video_predictor(SAM2_CONFIGS[variant], les_cfg["ckpt"], device="cuda")
    track_frames: list[dict] = []
    try:
        for key, prs in groups.items():
            lo = prs[0]["frame_idx"]
            hi = min(prs[-1]["frame_idx"] + extend, n - 1)
            if hi < lo:
                continue
            # 423F급 윈도우도 프레임 텐서는 ~5GB(1024²) — CPU 오프로드로 GPU 여유 확보
            cache = _build_jpeg_cache(frame_paths[lo:hi + 1], out / "_jpeg_in" / f"w{lo:06d}", cfg)
            state = predictor.init_state(video_path=str(cache), offload_video_to_cpu=True)
            try:
                for pr in prs:
                    box = np.array(pr["box"], dtype=np.float32)
                    predictor.add_new_points_or_box(state, pr["frame_idx"] - lo,
                                                    obj_ids[key], box=box)
                for local_idx, object_ids, masks in predictor.propagate_in_video(state):
                    for oi, mask in zip(object_ids, masks):
                        arr = mask.cpu().numpy()
                        if arr.ndim == 3:  # 상류는 개체별 [1,H,W] 로짓을 반환하기도 함
                            arr = arr[0]
                        m = (arr > 0).astype(np.uint8) * 255
                        g_idx = local_idx + lo
                        d = out / f"track_{oi:04d}"
                        d.mkdir(parents=True, exist_ok=True)
                        fpath = d / f"{g_idx:06d}.png"
                        cv2.imwrite(str(fpath), m)
                        row = {"track_id": f"track_{oi:04d}", "idx": g_idx,
                               "mask_path": str(fpath)}
                        if key:
                            row["object"] = key
                        if prs[0].get("gt_lesion"):
                            row["gt_lesion"] = prs[0]["gt_lesion"]
                        track_frames.append(row)
            finally:
                predictor.reset_state(state)
                del state
                torch.cuda.empty_cache()
    finally:
        del predictor
        torch.cuda.empty_cache()
    return track_frames


def sys_path() -> list:
    import sys
    return sys.path


# ── 목(mock) 백엔드: 박스 보간 퇴화 트래커 ─────────────────────

def _frame_list(frames) -> list[Path]:
    """mock 입력 정규화 — 경로 리스트 또는 디렉터리(하위 호환) → 자연정렬 리스트."""
    if isinstance(frames, (str, Path)) and Path(frames).is_dir():
        src = Path(frames)
        return sorted((f for f in src.iterdir()
                       if f.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}),
                      key=_natural_key)
    return [Path(f) for f in frames]


def mock_propagate(frames, prompts: list[dict], out_dir: str | Path, track_gap: int = 15) -> list[dict]:
    """프롬프트 박스를 프레임 간 선형 보간해 사각 마스크를 그리는 퇴화 트래커.

    추적 단절 모사: 연속 프롬프트 사이 간격이 track_gap 초과면 track 분리.
    실경로와 동일하게 "object" 키별로 먼저 분리한 뒤 간격 분할한다.
    각 track은 첫 프롬프트에서 마지막 프롬프트 + linger(track_gap//2)까지 지속.
    계약 검증 전용 — 마스크 품질 주장 없음.
    """
    frame_paths = _frame_list(frames)
    if not frame_paths or not prompts:
        return []
    prompts = sorted(prompts, key=lambda p: p["frame_idx"])
    sample = cv2.imread(str(frame_paths[0]))
    fh, fw = sample.shape[:2]

    def to_px(box):
        x1, y1, x2, y2 = box
        return [int(x1 * fw), int(y1 * fh), int(x2 * fw), int(y2 * fh)]

    # 객체 키 → 그룹(첫 프롬프트 순서) → track_gap 기준 track 분할
    keyed: dict[str, list[dict]] = {}
    for p in prompts:
        keyed.setdefault(p.get("object", ""), []).append(p)
    all_groups: list[tuple[str, list[dict]]] = []
    for key, prs in keyed.items():
        segs = [[prs[0]]]
        for prev, cur in zip(prs, prs[1:]):
            if cur["frame_idx"] - prev["frame_idx"] > track_gap:
                segs.append([])
            segs[-1].append(cur)
        all_groups.extend((key, seg) for seg in segs)
    linger = max(track_gap // 2, 1)

    out = Path(out_dir)
    tracks: list[dict] = []
    for ti, (key, group) in enumerate(all_groups, start=1):
        track_id = f"track_{ti:04d}"
        start = group[0]["frame_idx"]
        end = min(group[-1]["frame_idx"] + linger, len(frame_paths) - 1)
        d = out / track_id
        tframes = []
        for idx in range(start, end + 1):
            if idx >= len(frame_paths):
                break
            # 소속 프롬프트 쌍 사이 선형 보간
            b0, b1, s0, s1 = group[0], group[-1], group[0]["frame_idx"], group[-1]["frame_idx"]
            for p in group:
                if p["frame_idx"] <= idx:
                    b0 = p
                if p["frame_idx"] >= idx:
                    b1 = p
                    break
            s0, s1 = b0["frame_idx"], b1["frame_idx"]
            alpha = 0.0 if s1 == s0 else (idx - s0) / (s1 - s0)
            box = [int(round(a + (b - a) * alpha)) for a, b in zip(to_px(b0["box"]), to_px(b1["box"]))]
            mask = np.zeros((fh, fw), np.uint8)
            x1, y1, x2, y2 = box
            mask[max(y1, 0):min(y2, fh), max(x1, 0):min(x2, fw)] = 255
            d.mkdir(parents=True, exist_ok=True)
            fpath = d / f"{idx:06d}.png"
            cv2.imwrite(str(fpath), mask)
            tframes.append({"idx": idx, "mask_path": str(fpath)})
        row = {"track_id": track_id, "frames": tframes,
               "prompt_frames": [p["frame_idx"] for p in group]}
        if key:
            row["object"] = key
        if group[0].get("gt_lesion"):
            row["gt_lesion"] = group[0]["gt_lesion"]
        tracks.append(row)
    return tracks
