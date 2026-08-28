"""T3 정성 분류(#36) — 국소 3D 사례·실패 사례(블러·세척·표류) 분류.

평가계획 §7 T3: "국소 3D 사례, 실패 사례(블러·세척·공동·표류) 분류 보고".
정성 분류의 정량 프록시를 run 산출물에서만 계산한다(GT 미사용):
  블러   ← frame_registry 선명도([0,1], 라플라시안분산/500) 하위 10%
  세척   ← frame_registry 반사광 비율([0,1]) 상위 90% — 젖은 점막 하이라이트
  표류   ← 마스크 면적 급변(연속 프레임 변화/중위면적)·빈 마스크(미가시) 비율
  공동   ← 직접 프록시 없음 — 표류·미가시 플래그로 간접 반영(보고서에 명시)
  국소3D ← local.ply 점수·최대축 폭(ascii/binary PLY 파서 내장)
출력: 03_geometry/t3_classification.json · t3_report.md — s05 가 있으면 반영.

사용: python scripts/classify_t3.py --run runs/<exp_id> [--out-dir ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from endovision import registry  # noqa: E402

# 분류 규칙 임계 — 정성 분류의 재현성을 위한 고정 상수(사전등록).
# 프록시 단위는 모두 [0,1](features.py 정규화 계승). 임계 자체는 보수적으로
# 잡아 오탐 최소화 — 연속값이 보고서에 함께 기록되므로 사후 조정 가능.
RULES = {
    "blur_p10_min": 0.15,        # 선명도 하위 10% 가 이 값 미만이면 블러 위험
    "specular_p90_max": 0.10,    # 반사광 상위 90% 가 이 값 초과면 세척·반사 위험
    "mask_zero_frac_max": 0.50,  # 빈 마스크(병소 미가시) 비율 상한
    "area_jump_max": 1.0,        # 연속 프레임 면적 변화 / 중위면적 상한(표류)
    "ply_min_points": 2000,      # 국소 3D 최소 점수
    "ply_min_extent": 1e-3,      # 최대축 폭 하한(스케일 붕괴 방어)
}


def parse_ply(path: Path) -> dict | None:
    """local.ply → {n_points, mins, maxs, extent, max_extent}. ascii/binary 지원."""
    data = path.read_bytes()
    hdr_end = -1
    for marker in (b"end_header\n", b"end_header\r\n"):  # 개행 형식 양쪽 지원
        i = data.find(marker)
        if i >= 0:
            hdr_end = i + len(marker)
            break
    if hdr_end < 0:
        return None
    header = data[:hdr_end].decode("ascii", "replace")
    lines = header.splitlines()
    fmt = next((l for l in lines if l.startswith("format ")), "")
    n_vertex = int(next(l.split()[-1] for l in lines if l.startswith("element vertex")))
    body = data[hdr_end:]
    if "ascii" in fmt:
        arr = np.array(body.split(), dtype=np.float64)
        if arr.size < n_vertex * 3:
            return None
        pts = arr[: n_vertex * 3].reshape(n_vertex, 3) if arr.size == n_vertex * 3 \
            else arr.reshape(n_vertex, -1)[:, :3]
    else:
        props = [l for l in lines if l.startswith("property ")]
        base = np.float64 if any("double" in p for p in props) else np.float32
        endian = "<" if "little" in fmt else ">"
        dt = np.dtype(base).newbyteorder(endian)
        width = dt.itemsize * max(1, len(props))
        raw = np.frombuffer(body[: n_vertex * width], dtype=dt)
        pts = raw.reshape(n_vertex, -1)[:, :3].astype(np.float64)
    mins, maxs = pts.min(axis=0), pts.max(axis=0)
    extent = maxs - mins
    return {
        "n_points": int(n_vertex),
        "mins": [round(v, 6) for v in mins.tolist()],
        "maxs": [round(v, 6) for v in maxs.tolist()],
        "extent": [round(v, 6) for v in extent.tolist()],
        "max_extent": round(float(extent.max()), 6),
    }


def mask_stats(mask_dir: Path) -> dict:
    """트랙 마스크 PNG들의 면적 계열 — 표류·미가시 프록시."""
    areas: list[float] = []
    idxs: list[int] = []
    for p in sorted(mask_dir.glob("*.png")):
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        areas.append(float(np.count_nonzero(m > 127)) / m.size)
        idxs.append(int(p.stem))
    if not areas:
        return {"n_frames": 0}
    arr = np.asarray(areas)
    pos = arr[arr > 0]
    med = float(np.median(pos)) if len(pos) else 0.0
    jumps = np.abs(np.diff(arr)) / max(med, 1e-9)
    return {
        "n_frames": len(idxs),
        "span": [min(idxs), max(idxs)],
        "median_area": round(med, 6),
        "zero_frac": round(float((arr == 0).mean()), 4),
        "max_jump_ratio": round(float(jumps.max()) if len(jumps) else 0.0, 4),
    }


def quality_stats(frame_rows: list[dict], idxs: set[int]) -> dict:
    sharp = [fr["sharpness"] for fr in frame_rows if fr["idx"] in idxs and fr.get("sharpness") is not None]
    spec = [fr["specular"] for fr in frame_rows if fr["idx"] in idxs and fr.get("specular") is not None]

    def pct(values, q):
        return round(float(np.percentile(values, q)), 4) if values else None

    return {"sharpness_p10": pct(sharp, 10), "sharpness_median": pct(sharp, 50),
            "specular_p90": pct(spec, 90), "specular_median": pct(spec, 50)}


def classify_track(quality: dict, masks: dict, ply: dict | None, rules: dict) -> list[str]:
    flags = []
    if quality.get("sharpness_p10") is not None \
            and quality["sharpness_p10"] < rules["blur_p10_min"]:
        flags.append("blur_risk")
    if quality.get("specular_p90") is not None \
            and quality["specular_p90"] > rules["specular_p90_max"]:
        flags.append("specular_risk")
    if masks.get("n_frames"):
        if masks["zero_frac"] > rules["mask_zero_frac_max"] \
                or masks["max_jump_ratio"] > rules["area_jump_max"]:
            flags.append("mask_unstable")
    if ply is None or ply["n_points"] < rules["ply_min_points"] \
            or ply["max_extent"] < rules["ply_min_extent"]:
        flags.append("sparse_geometry")
    return flags


def analyze_run(run_dir: Path) -> dict:
    tracks = registry.tracks(run_dir)
    frames_by_video: dict[str, list[dict]] = {}
    for fr in registry.frames(run_dir):
        frames_by_video.setdefault(fr["video_id"], []).append(fr)

    eff = {e["track_id"]: e for e in registry.read_jsonl(
        run_dir / "03_geometry" / "efficiency.jsonl")}

    rows = []
    for tr in tracks:
        vid = tr["video_id"]
        local = tr["track_id"].split(":")[1]
        mask_dir = run_dir / "02_lesion" / "masks" / vid / local
        masks = mask_stats(mask_dir) if mask_dir.exists() else {"n_frames": 0}
        idxs = {int(p.stem) for p in mask_dir.glob("*.png")} if mask_dir.exists() else set()
        if not idxs:  # 마스크 없으면 레지스트리 구간으로 폴백
            idxs = set(range(tr["frame_start"], tr["frame_end"] + 1))
        quality = quality_stats(frames_by_video.get(vid, []), idxs)
        ply_path = run_dir / "03_geometry" / vid / local / "local.ply"
        ply = parse_ply(ply_path) if ply_path.exists() else None
        flags = classify_track(quality, masks, ply, RULES)
        row = {
            "track_id": tr["track_id"], "video_id": vid,
            "gt_lesion": tr.get("gt_lesion"),
            "quality": quality, "mask": masks, "ply": ply,
            "n_keyframes": eff.get(tr["track_id"], {}).get("n_selected"),
            "processed_ratio": eff.get(tr["track_id"], {}).get("processed_ratio"),
            "flags": flags,
            "category": "ok" if not flags else "+".join(flags),
        }
        rows.append(row)

    flag_counts: dict[str, int] = {}
    for r in rows:
        for f in r["flags"]:
            flag_counts[f] = flag_counts.get(f, 0) + 1
    per_video = {}
    for r in rows:
        per_video.setdefault(r["video_id"], {"n_tracks": 0, "n_flagged": 0})
        per_video[r["video_id"]]["n_tracks"] += 1
        per_video[r["video_id"]]["n_flagged"] += bool(r["flags"])
    return {
        "run_id": run_dir.name,
        "rules": RULES,
        "proxy_note": "블러=선명도 p10 · 세척=반사광 p90 · 표류=마스크 면적 급변/빈 마스크 · "
                      "공동=직접 프록시 없음(표류·미가시로 간접) · 국소3D=PLY 점수·폭",
        "tracks": rows,
        "summary": {
            "n_tracks": len(rows),
            "n_ok": sum(1 for r in rows if not r["flags"]),
            "n_flagged": sum(1 for r in rows if r["flags"]),
            "flag_counts": flag_counts,
            "per_video": per_video,
        },
    }


def _fmt(v):
    return "-" if v is None else v


def _md(result: dict) -> str:
    s = result["summary"]
    lines = [f"# T3 정성 분류 — {result['run_id']}", "",
             f"- 트랙 {s['n_tracks']}개: ok {s['n_ok']} · 플래그 {s['n_flagged']} "
             f"({', '.join(f'{k} {v}' for k, v in sorted(s['flag_counts'].items())) or '없음'})",
             f"- 규칙: {json.dumps(result['rules'], ensure_ascii=False)}",
             f"- 프록시: {result['proxy_note']}",
             "", "| 트랙 | 비디오 | 분류 | 선명도 p10 | 반사 p90 | 마스크 급변 | "
             "빈마스크 | PLY 점수 | keyframe |", "|---|---|---|---|---|---|---|---|---|"]
    for r in result["tracks"]:
        lines.append(
            f"| {r['track_id'].split(':')[-1]} | {r['video_id']} | {r['category']} | "
            f"{_fmt(r['quality'].get('sharpness_p10'))} | {_fmt(r['quality'].get('specular_p90'))} | "
            f"{_fmt(r['mask'].get('max_jump_ratio'))} | {_fmt(r['mask'].get('zero_frac'))} | "
            f"{_fmt(r['ply'].get('n_points') if r['ply'] else None)} | {_fmt(r['n_keyframes'])} |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run 디렉터리 (runs/<exp_id>)")
    ap.add_argument("--out-dir", default=None, help="기본: <run>/03_geometry")
    args = ap.parse_args(argv)
    run_dir = Path(args.run)
    if not run_dir.exists():
        ap.error(f"run 디렉터리 없음: {run_dir}")

    result = analyze_run(run_dir)
    out_dir = Path(args.out_dir) if args.out_dir else run_dir / "03_geometry"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "t3_classification.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "t3_report.md").write_text(_md(result), encoding="utf-8")
    s = result["summary"]
    print(f"[T3 분류] 트랙 {s['n_tracks']} · ok {s['n_ok']} · 플래그 {s['n_flagged']} "
          f"{s['flag_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
