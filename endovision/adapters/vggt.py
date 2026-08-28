"""VGGT 어댑터 — 엔진 대조군(B2 ablation). 인터페이스는 endo3r 와 동일.

VGGT 는 N뷰 일괄 feed-forward(keyframe 배치에 강함) — 온라인 엔진(Endo3R)과의
비교가 B2 실험의 핵심. 공식 라이브러리 API(externals/vggt, 클론 a288dd0)로
in-process 추론한다. B2 는 깊이 정량 비교가 본론이므로 local.ply 는 생성하지
않는다(ply 변환기는 Endo3R 결과 계약, #15).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from . import Availability, repo_path
from . import endo3r


def available(cfg: dict) -> Availability:
    ckpt = Path(cfg.get("geometry", {}).get("vggt", {}).get("ckpt", "weights/vggt/model.pt"))
    a = endo3r._common_available(cfg, "vggt", ckpt)
    a.warnings = ["라이브러리 API 구현(in-process, 공식 demo.py 전처리 동일) — 서버 검증 #17"]
    return a


def _to_depth_maps(arr, n_frames: int, res: int):
    """VGGT depth 텐서(배치 차원 제거됨) → (N, res, res) 프레임별 맵.

    상위 레이아웃은 커밋마다 다르다. 클론 a288dd0 실측(#17 판독): pred["depth"]
    = (B,S,H,W,1) 채널-라스트. 채널-퍼스트 (S,1,H,W) 관행도 수용한다.
    (#17 무효 런 교훈 — (S,H,W,1)에 [:,0]을 적용해 (S,448,1) 단일 열이 저장됐고
    평가가 448px만으로 통과했다. 그 외 모양은 계약 위반으로 즉시 실패시킨다.)
    """
    import numpy as np

    if arr.ndim == 4 and arr.shape[-1] == 1:
        arr = arr[..., 0]      # (S,H,W,1) 채널-라스트 — a288dd0 실측
    elif arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0]        # (S,1,H,W) 채널-퍼스트 관행
    if arr.shape != (n_frames, res, res):
        raise RuntimeError(
            f"depth 모양 계약 위반: {arr.shape} != ({n_frames}, {res}, {res})")
    return np.ascontiguousarray(arr)


def _dump_pose_intrinsic(pred: dict, out: Path, frame_paths: list[str],
                         name: str) -> None:
    """VGGT pred 의 extrinsic·intrinsics 를 s07 평가용 npz 로 반출(보호된 시도).

    extrinsic (B,S,3,4) 를 (S,4,4) cam2world 로 변환 — VGGT 출력 규약은
    버전별 미검증(#42 dev 에서 Chamfer 로 검증)이므로, 키·모양이 기대와 다르면
    조용히 넘어가고 s07 은 엔진 K 부재 프레임을 스킵·기록한다.
    stems 는 입력 순서(배치 빌드 순서)로 기록한다.
    """
    try:
        import numpy as np

        ext = pred.get("extrinsic", pred.get("extrinsic_matric"))
        intr = pred.get("intrinsics", pred.get("intrinsic"))
        if ext is None or intr is None:
            return
        ext = np.asarray(ext.detach().cpu().float().numpy()
                         if hasattr(ext, "detach") else ext, dtype=np.float64)
        intr = np.asarray(intr.detach().cpu().float().numpy()
                          if hasattr(intr, "detach") else intr, dtype=np.float64)
        while ext.ndim > 3:
            ext = ext[0]
        while intr.ndim > 3:
            intr = intr[0]
        if ext.ndim != 3 or ext.shape[1:] != (3, 4) or len(ext) != len(frame_paths):
            return
        poses = np.tile(np.eye(4), (len(ext), 1, 1))
        poses[:, :3, :4] = ext
        stems = [Path(p).stem for p in frame_paths]
        np.savez(out / name, poses=poses, intrinsic=intr, stems=np.array(stems))
    except Exception:  # noqa: BLE001 — 규약 밖 출력은 npz 없이 진행(s07 이 기록)
        return


def run_real(frame_paths: list[str], out_dir: str | Path, cfg: dict) -> dict:
    """공식 라이브러리 API — VGGT() + model.pt(#04 확보, 4.7GB) in-process 추론.

    프로토콜(공식 demo.py 추론부와 동일):
      입력: 프레임 → resolution(기본 448=14×32, DINOv2 패치 정합) 제곱 리사이즈
            + ImageNet 정규화 → (1, N, 3, H, W) 단일 배치 feed-forward.
            VGGT 는 N뷰 배치 설계 — 우리가 선별한 32프레임을 한 번에 예측.
      출력: pred["depth"][0](a288dd0: (S,H,W,1) 채널-라스트) → 프레임별
            (res,res) npy 를 <out>/_vggt_out/depth/ 에 기록하고
            stats["depth_dir"] 로 보고(s06 평가 경로 계약).
    주의: torch.load 는 weights_only 미지정(2.4 FutureWarning 무시 — 로컬 확보
    가중치). 라이선스: 코드 VGG License, 가중치 CC BY-NC(연구 OK·상업 별도).
    """
    import cv2
    import numpy as np
    import torch

    gcfg = cfg.get("geometry", {}).get("vggt", {})
    res = int(gcfg.get("resolution", 448))
    chunk = int(gcfg.get("chunk", 0))
    ckpt = Path(gcfg.get("ckpt", "weights/vggt/model.pt"))
    out = Path(out_dir)  # 청크 루프 안 _dump_pose_intrinsic 보다 먼저(#44 b2 실패)

    repo = str(repo_path(cfg, "vggt"))
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from vggt.models.vggt import VGGT

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    imgs = []
    for p in frame_paths:
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"프레임 로드 실패: {p}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[:2] != (res, res):
            rgb = cv2.resize(rgb, (res, res), interpolation=cv2.INTER_AREA)
        t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
        imgs.append((t - mean) / std)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = VGGT()
    model.load_state_dict(torch.load(str(ckpt), map_location="cpu"))
    model = model.to(device).eval()
    with torch.inference_mode():
        # chunk > 0 이면 (1, ≤chunk, 3, H, W) 로 분할 feed-forward(B0 전체
        # 프레임의 VRAM 방지). 프레임별 depth 는 청크와 무관하게 전부 산출.
        parts = []
        spans = ([imgs[i:i + chunk] for i in range(0, len(imgs), chunk)]
                 if chunk > 0 and len(imgs) > chunk else [imgs])
        off = 0
        for ci, span in enumerate(spans):
            batch = torch.stack(span).unsqueeze(0)  # (1, N, 3, H, W)
            pred = model(batch.to(device))
            parts.append(_to_depth_maps(pred["depth"][0].float().cpu().numpy(),
                                        len(span), res))
            _dump_pose_intrinsic(
                pred, out, frame_paths[off:off + len(span)],
                f"engine_pose_intrinsic{'_c%d' % ci if len(spans) > 1 else ''}.npz")
            off += len(span)
    depth = (np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0])

    depth_dir = out / "_vggt_out" / "depth"
    depth_dir.mkdir(parents=True, exist_ok=True)
    for f, d in zip(frame_paths, depth):
        np.save(depth_dir / (Path(f).stem + ".npy"), d.astype(np.float32))

    stats = {
        "engine": "vggt", "mock": False, "n_frames": len(frame_paths),
        "n_depth_maps": int(len(depth)), "depth_dir": str(depth_dir),
        "resolution": res, "ckpt": str(ckpt), "device": str(device),
        "depth_shape": [int(x) for x in depth.shape],
        "chunked": chunk > 0 and len(frame_paths) > chunk,
        "chunk_size": chunk or None,
        "pred_keys": sorted(pred.keys()),
        "ply": None,  # B2 깊이 정량 범위 밖 — ply 변환기는 Endo3R 계약(#15)
    }
    (out / "engine_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    return stats


def reconstruct(frame_paths: list[str], out_dir: str | Path, cfg: dict, seed: int = 0) -> dict:
    if cfg.get("geometry", {}).get("backend") == "mock":
        stats = endo3r.mock_reconstruct(frame_paths, out_dir, cfg, seed)
        stats["engine"] = "vggt-mock"
        # mock_reconstruct 이 쓴 파일의 engine("mock")과 반환값을 일치시킨다.
        (Path(out_dir) / "engine_stats.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        return stats
    return run_real(frame_paths, out_dir, cfg)
