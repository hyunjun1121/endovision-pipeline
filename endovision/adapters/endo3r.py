"""Endo3R / VGGT 어댑터 — 국소 기하 엔진 (인터페이스 공통, 교체 = B2 ablation).

엔진 인터페이스(구현계획 §3):
  reconstruct(frame_paths, out_dir, cfg) -> stats
    출력: local.ply(점군), engine_stats.json(신뢰도 포함 통계)

실제 진입점은 위크1 스모크(최종검토 조치 1)에서 확정한다 — 가중치 확보 후
레포의 추론 스크립트/출력 형식을 확인하고 run_real 을 채운다.
그 전까지 available() 은 entrypoint_unverified 를 보고한다.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import Availability, repo_available, repo_path


def _common_available(cfg: dict, repo: str, ckpt: Path) -> Availability:
    reasons, warnings = [], []
    ok, msg = repo_available(cfg, repo)
    if not ok:
        reasons.append(msg)
    try:
        import torch  # noqa: F401
    except ImportError:
        reasons.append("torch 미설치")
    if not ckpt.exists():
        reasons.append(f"가중치 없음: {ckpt}")
    warnings.append("진입점 검증됨(demo.py 클론 확인) — result.npy→ply 변환은 위크1 스모크 후")
    return Availability(ok=not reasons, reasons=reasons, warnings=warnings)


def available(cfg: dict) -> Availability:
    ckpt = Path(cfg.get("geometry", {}).get("endo3r", {}).get("ckpt", "weights/endo3r/endo3r.pth"))
    return _common_available(cfg, "Endo3R", ckpt)


def _write_local_ply(ply_path: Path, pts_all: np.ndarray, max_points: int = 200_000) -> dict:
    """result.npy pts_all(N,H,W,3) → local.ply(ascii, 시드 고정 샘플링).

    스모크 5차 검증 로직과 동일 계약: 200k 상한, seed 0 복원추출 금지.
    """
    keep = min(max_points, len(pts_all))
    pts = pts_all[np.random.default_rng(0).choice(len(pts_all), keep, replace=False)]
    ply_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ply_path, "w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\nend_header\n")
        for p in pts:
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\n")
    return {"ply": str(ply_path), "ply_points": int(len(pts)),
            "ply_source_points": int(len(pts_all))}


def run_real(frame_paths: list[str], out_dir: str | Path, cfg: dict) -> dict:
    """검증된 진입점(externals/Endo3R/demo.py, 클론 확인 2026-08-23):

      python demo.py --demo_path <시퀀스폴더> --kf_every 1 \\
          --save_path <out> --ckpt_path <endo3r.pth> --save_result

    출력 계약(demo.py 소스 확인): save_path/<seq>/depth/*.npy(프레임별 깊이),
    depth_color/*, result.npy(--save_result). .ply 직접 출력은 없음 —
    result.npy 구조 확인(위크1 스모크) 후 local.ply 변환기를 붙인다.
    체크포인트: endo3r.pth(Drive id 11hbBHEqBWes4oK2e8OeNi2RM-QtzhKE0)
    + DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth(README 지시).

    geometry.endo3r.chunk > 0 이고 프레임 수가 초과하면 청크 실행(B0 대응).
    """
    ecfg = cfg.get("geometry", {}).get("endo3r", {})
    chunk = int(ecfg.get("chunk", 0))
    if chunk > 0 and len(frame_paths) > chunk:
        return _run_chunked(frame_paths, out_dir, cfg, ecfg, chunk)
    repo = repo_path(cfg, "Endo3R")
    py = ecfg.get("python") or sys.executable
    # 서브프로세스 cwd 는 외부 레포 루트 — 상대 out_dir 이 거기서 깨진다
    # (2026-08-25 라이브 #26 실측: --run 상대경로 실행에서 demo.py listdir
    # FileNotFoundError. init_run(--exp-id) 은 절대 runs_root 라 지금까지
    # 드러나지 않았음). 경계에서 절대화해 호출 방식과 무관하게 방어.
    out = Path(out_dir).resolve()
    staging = out / "_input"
    staging.mkdir(parents=True, exist_ok=True)
    for p in frame_paths:
        shutil.copy2(p, staging / Path(p).name)

    save_root = out / "_endo3r_out"
    save_root.mkdir(parents=True, exist_ok=True)
    # 진입점은 demo.py 직접가 아닌 런타임 심 — 상류 버그(forward() 내부 생성되는
    # SpatialTempralMemory.sf_model 가 CPU 에 잔류, 2026-08-24 스모크 4차 실측)를
    # 외부 레포 무수정으로 우회한다. 인자는 demo.py 와 동일.
    shim = Path(__file__).with_name("endo3r_shim.py")
    cmd = [
        py, str(shim), str(repo / "demo.py"),
        "--demo_path", staging.as_posix(),
        "--kf_every", "1",  # keyframe은 우리가 이미 선별 — 엔진 내부 샘플링 없음
        "--save_path", save_root.as_posix(),
        "--ckpt_path", str(ecfg.get("ckpt", "checkpoints/endo3r.pth")),
        "--resolution", str(ecfg.get("resolution", 224)),
        "--save_result",
    ]
    proc = subprocess.run(cmd, cwd=str(repo), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"Endo3R demo.py 실패:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")

    demo_out = save_root / staging.name
    depths = sorted((demo_out / "depth").glob("*.npy")) if (demo_out / "depth").exists() else []
    result_npy = demo_out / "result.npy"
    # result.npy 구조는 스모크 5차(2026-08-24) 실측 확정:
    # dict{images_all, pts_all(N,H,W,3), conf_all, poses_all, intrinsic, depths_all}
    ply_stats: dict = {"ply": None}
    if result_npy.exists():
        obj = np.load(result_npy, allow_pickle=True)
        item = obj.item() if obj.shape == () else obj
        pts_all = (np.asarray(item["pts_all"], dtype=np.float64).reshape(-1, 3)
                   if isinstance(item, dict) and item.get("pts_all") is not None else None)
        if pts_all is not None and len(pts_all):
            ply_stats = _write_local_ply(out / "local.ply", pts_all)
        _dump_pose_intrinsic(item, out, frame_paths)
    stats = {
        "engine": "endo3r", "mock": False, "n_frames": len(frame_paths),
        "n_depth_maps": len(depths), "result_npy": str(result_npy) if result_npy.exists() else None,
        # 청크 경로와 동일 계약 — s07 이 폴백 추정 대신 명시 경로를 쓴다(#44)
        "depth_dir": str(demo_out / "depth") if depths else None,
        "depth_names": [p.name for p in depths[:3]],
        **ply_stats,
        "returncode": proc.returncode,
    }
    (out / "engine_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    return stats


def _dump_pose_intrinsic(item, out: Path, frame_paths: list[str],
                         name: str = "engine_pose_intrinsic.npz") -> None:
    """result.npy 의 poses_all·intrinsic 을 s07 평가용 npz 로 반출.

    poses_all 행 순서 = demo.py 의 정렬(파일명 사전순) — 프레임 스템 목록을
    같은 순서로 stems 로 기록해 스템 매칭이 가능하게 한다(사전순≠숫자순인
    v1 unpadded 파일명 방어). intrinsic 은 (3,3) 단일 또는 (N,3,3) 프레임별.
    """
    if not isinstance(item, dict):
        return
    poses = item.get("poses_all")
    intr = item.get("intrinsic")
    if poses is None or intr is None:
        return
    poses = np.asarray(poses, dtype=np.float64)
    intr = np.asarray(intr, dtype=np.float64)
    stems = [Path(p).stem for p in sorted(frame_paths, key=lambda p: Path(p).name)]
    if poses.ndim == 2 and poses.shape[1:] == (4, 4) and len(stems) == len(poses):
        np.savez(out / name, poses=poses, intrinsic=intr, stems=np.array(stems))

    # 다른 모양(배치 차원 포함 등)은 계약 외 — s07 이 스킵하도록 기록만 남긴다.


def _run_chunked(frame_paths: list[str], out_dir: str | Path, cfg: dict,
                 ecfg: dict, chunk: int) -> dict:
    """B0(전체 프레임)용 청크 실행 — 문맥 한계·공유 GPU OOM 방지.

    청크는 연속 슬라이스(불겹침) → 프레임별 depth 는 전부 정확히 한 번 산출된다.
    병합: 각 청크 depth npy 를 <out>/_endo3r_out/_input/depth/ 로 모은다
    (s06 depth_dir·레거시 경로 계약과 동일 위치). 점군은 청크별 pts_all 을
    연접해 단일 local.ply — 청크 간 좌표계가 다르므로 이는 다중 국소지도의
    합집합이며, B0 베이스라인의 구조적 한계로 engine_stats 에 명시한다.
    """
    repo = repo_path(cfg, "Endo3R")
    py = ecfg.get("python") or sys.executable
    out = Path(out_dir).resolve()
    save_root = out / "_endo3r_out"
    save_root.mkdir(parents=True, exist_ok=True)
    merged_depth = save_root / "_input" / "depth"
    merged_depth.mkdir(parents=True, exist_ok=True)
    shim = Path(__file__).with_name("endo3r_shim.py")

    chunks = [frame_paths[i:i + chunk] for i in range(0, len(frame_paths), chunk)]
    pts_parts: list[np.ndarray] = []
    n_depth = 0
    for k, part in enumerate(chunks):
        staging = save_root / f"_input_c{k}"
        staging.mkdir(parents=True, exist_ok=True)
        for p in part:
            shutil.copy2(p, staging / Path(p).name)
        cmd = [
            py, str(shim), str(repo / "demo.py"),
            "--demo_path", staging.as_posix(),
            "--kf_every", "1",
            "--save_path", save_root.as_posix(),
            "--ckpt_path", str(ecfg.get("ckpt", "checkpoints/endo3r.pth")),
            "--resolution", str(ecfg.get("resolution", 224)),
            "--save_result",
        ]
        proc = subprocess.run(cmd, cwd=str(repo), capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(
                f"Endo3R chunk {k + 1}/{len(chunks)} 실패:\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")
        demo_out = save_root / staging.name
        depth_dir = demo_out / "depth"
        for npy in (sorted(depth_dir.glob("*.npy")) if depth_dir.exists() else []):
            shutil.copy2(npy, merged_depth / npy.name)
            n_depth += 1
        result_npy = demo_out / "result.npy"
        if result_npy.exists():
            obj = np.load(result_npy, allow_pickle=True)
            item = obj.item() if obj.shape == () else obj
            if isinstance(item, dict) and item.get("pts_all") is not None:
                pts_parts.append(np.asarray(item["pts_all"], dtype=np.float64).reshape(-1, 3))
            _dump_pose_intrinsic(item, out, part, name=f"engine_pose_intrinsic_c{k}.npz")

    ply_stats: dict = {"ply": None}
    if pts_parts and sum(len(p) for p in pts_parts):
        ply_stats = _write_local_ply(out / "local.ply", np.concatenate(pts_parts, axis=0))
    stats = {
        "engine": "endo3r", "mock": False, "n_frames": len(frame_paths),
        "n_depth_maps": n_depth, "chunked": True, "chunk_size": chunk,
        "n_chunks": len(chunks), "depth_dir": str(merged_depth),
        "note": "청크별 국소 좌표계 — local.ply 는 청크 점군의 합집합(B0 한계 명시)",
        **ply_stats,
    }
    (out / "engine_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    return stats


def mock_reconstruct(frame_paths: list[str], out_dir: str | Path, cfg: dict, seed: int = 0) -> dict:
    """시드 고정 랜덤 점군(.ply) + 명시적 mock 통계. 계약 검증 전용."""
    rng = np.random.default_rng(seed)
    n = max(len(frame_paths) * 64, 256)
    pts = rng.normal(size=(n, 3)) * np.array([0.5, 0.5, 1.0])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ply = out / "local.ply"
    with open(ply, "w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\nproperty float y\nproperty float z\nend_header\n")
        for p in pts:
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\n")
    stats = {
        "engine": "mock", "mock": True, "n_frames": len(frame_paths),
        "n_points": n, "seed": seed, "scale_consistency": None,
    }
    (out / "engine_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    return stats


def reconstruct(frame_paths: list[str], out_dir: str | Path, cfg: dict, seed: int = 0) -> dict:
    backend = cfg.get("geometry", {}).get("backend", "endo3r")
    if backend == "mock":
        return mock_reconstruct(frame_paths, out_dir, cfg, seed)
    return run_real(frame_paths, out_dir, cfg)
