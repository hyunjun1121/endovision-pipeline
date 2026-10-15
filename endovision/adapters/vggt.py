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
                         name: str, res: int | None = None) -> bool:
    """VGGT pred 의 카메라·intrinsic 을 s07 평가용 npz 로 반출.

    #50 실측: pred 에는 extrinsic 키가 없고 pose_enc(9차원 카메라 인코딩)만
    있다(b2 pred_keys 실측 — 4fbd57a). 공식 디코더 pose_encoding_to_extri_
    intri(pose_enc, image_size_hw) 로 복원한다 — 상류 규약(소스 실측):
    extrinsic 은 world-to-camera(OpenCV) → s07 적용 계약(cam2world)에 맞춰
    역변환해 저장하고, intrinsic 은 픽셀 단위로 그대로 저장한다(프레임별
    (S,3,3) — 로더가 스텝별 K 로 매핑). 이전 버전 extrinsic/intrinsics 키
    경로는 하위 호환으로 유지. 키·모양이 기대와 다르거나 디코더 예외면
    기록 없이 False — 대신 첫 실패 원인을 <out>/<name>.npzerr 로 남긴다
    (#50 실측 — 조용한 False 는 서버에서 원인 추적이 불가능했다). s07 은
    엔진 K 부재 프레임을 스킵·기록한다. stems 는 입력 순서.
    """
    try:
        import numpy as np

        ext = pred.get("extrinsic", pred.get("extrinsic_matric"))
        intr = pred.get("intrinsics", pred.get("intrinsic"))
        enc = pred.get("pose_enc")
        if enc is not None:
            import torch
            from vggt.utils.pose_enc import pose_encoding_to_extri_intri

            # 디코더 계약(51 CPU 프로브 실측): 입력 (B,S,9) → 출력
            # (B,S,3,4)·(B,S,3,3). 배치 차원을 벗기면 (S,9) 2차원이
            # (B,S,9) 로 오독되어 broadcast RuntimeError(51 npzerr 실측).
            e = enc if enc.dim() == 3 else enc.unsqueeze(0)
            ext_t, intr_t = pose_encoding_to_extri_intri(
                e, image_size_hw=(int(res or 448),) * 2)
            # 상류 규약(소스 실측 — main·a288dd0 동일): extrinsic 은
            # world-to-camera(OpenCV), intrinsic 은 픽셀 단위. 아래
            # ndim>3 박리 루프가 배치 차원을 제거해 (S,3,4)·(S,3,3) 이 된다.
            ext = ext_t.detach().cpu().float().numpy()      # (B,S,3,4) w2c
            intr = intr_t.detach().cpu().float().numpy()    # (B,S,3,3) 픽셀
        if ext is None or intr is None:
            raise ValueError(f"npz 키 부재 — ext={ext is not None} "
                             f"intr={intr is not None} enc={enc is not None}")
        ext = np.asarray(ext.detach().cpu().float().numpy()
                         if hasattr(ext, "detach") else ext, dtype=np.float64)
        intr = np.asarray(intr.detach().cpu().float().numpy()
                          if hasattr(intr, "detach") else intr, dtype=np.float64)
        while ext.ndim > 3:
            ext = ext[0]
        while intr.ndim > 3:
            intr = intr[0]
        if ext.ndim != 3 or ext.shape[1:] not in ((3, 4), (4, 4)) \
                or len(ext) != len(frame_paths):
            raise ValueError(f"extrinsic 모양 계약 위반: {ext.shape} vs "
                             f"프레임 {len(frame_paths)}개")
        poses = np.tile(np.eye(4), (len(ext), 1, 1))
        poses[:, :3, :4] = ext[:, :3, :4]
        if ext.shape[1:] == (3, 4):
            poses = np.linalg.inv(poses)          # w2c → cam2world(s07 계약)
        stems = [Path(p).stem for p in frame_paths]
        np.savez(out / name, poses=poses, intrinsic=intr, stems=np.array(stems))
        return True
    except Exception as e:  # noqa: BLE001 — 규약 밖 출력은 npz 없이 진행
        try:  # 진단 채널 — npz 부재 시 서버 게이트가 npzerr 로 원인을 보고
            base = name[:-4] if name.endswith(".npz") else name
            (out / (base + ".npzerr")).write_text(
                f"{type(e).__name__}: {e}", encoding="utf-8")
        except Exception:
            pass
        return False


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
    for old in out.glob("engine_pose_intrinsic*.npzerr"):
        old.unlink()  # 이전 실행 진단 잔여 — 재실행 멱등성(#50 교훈)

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
        npz_ok = 0
        spans = ([imgs[i:i + chunk] for i in range(0, len(imgs), chunk)]
                 if chunk > 0 and len(imgs) > chunk else [imgs])
        off = 0
        for ci, span in enumerate(spans):
            batch = torch.stack(span).unsqueeze(0)  # (1, N, 3, H, W)
            pred = model(batch.to(device))
            parts.append(_to_depth_maps(pred["depth"][0].float().cpu().numpy(),
                                        len(span), res))
            npz_ok += int(_dump_pose_intrinsic(
                pred, out, frame_paths[off:off + len(span)],
                f"engine_pose_intrinsic{'_c%d' % ci if len(spans) > 1 else ''}.npz",
                res=res))
            off += len(span)
    depth = (np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0])

    depth_dir = out / "_vggt_out" / "depth"
    depth_dir.mkdir(parents=True, exist_ok=True)
    for f, d in zip(frame_paths, depth):
        np.save(depth_dir / (Path(f).stem + ".npy"), d.astype(np.float32))

    npz_err_f = out / "engine_pose_intrinsic.npzerr"
    stats = {
        "engine": "vggt", "mock": False, "n_frames": len(frame_paths),
        "n_depth_maps": int(len(depth)), "depth_dir": str(depth_dir),
        "resolution": res, "ckpt": str(ckpt), "device": str(device),
        "depth_shape": [int(x) for x in depth.shape],
        "chunked": chunk > 0 and len(frame_paths) > chunk,
        "chunk_size": chunk or None,
        "pred_keys": sorted(pred.keys()),
        "npz_chunks_written": npz_ok,
        "npz_err": (npz_err_f.read_text(encoding="utf-8").strip()
                    if npz_err_f.exists() else None),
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
