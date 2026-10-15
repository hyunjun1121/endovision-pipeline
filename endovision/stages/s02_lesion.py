"""스테이지 02 — 병변 masklet·track 형성 (SAM 2) → track registry.

출력: 02_lesion/masks/<video_id>/<track_id>/<idx>.png
      02_lesion/track_registry.jsonl
      02_lesion/embeddings/<video_id>/<track_id>.npy (대표프레임 EndoFM)
계약: {track_id, video_id, frame_start, frame_end, prompt_frames, nodes,
       representative_frame, representative_t, emb_path, n_frames, n_video_frames}
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .. import registry
from ..adapters import endofm, sam2
from ..parallel import detect_devices, dispatch
from . import common


def run(run, force: bool = False) -> dict:
    stage_dir = run.stage_dir("s02_lesion")
    backend = run.cfg.get("lesion", {}).get("backend", "sam2")
    fbv = common.frames_by_video(run)
    node_of = common.nodes_by_frame(run)
    manifest = _load_manifest(run)
    devices = detect_devices(run.cfg)

    # 유닛 = 비디오(SAM 2 전파는 비디오 내에서 자기회귀 — 비디오 축이 병렬 축).
    # 마스크·임베딩은 <video>/<track> 전용 경로라 워커 간 기록 충돌이 없고,
    # track rows 는 유닛 result 로 모아 부모가 레지스트리를 단독 기록한다(#46).
    entries = [e for e in manifest["entries"]
               if fbv.get(e["video_id"]) and e.get("prompts")]
    all_track_rows: list[dict] = []
    if len(devices) > 1 and backend == "sam2":
        units = [{"id": e["video_id"], "video_id": e["video_id"],
                  "weight": float(len(fbv[e["video_id"]]))} for e in entries]
        results = dispatch(run.cfg, stage_dir, run.run_dir, "s02_lesion",
                           units, "s02_lesion", force=force)
        for e in entries:
            all_track_rows.extend(results[e["video_id"]]["track_rows"])
    else:
        for e in entries:
            all_track_rows.extend(
                pool_unit(run, {"id": e["video_id"], "video_id": e["video_id"]})["track_rows"])
    track_rows = all_track_rows

    errs = registry.validate("tracks", track_rows)
    if errs:
        raise RuntimeError(f"track registry 스키마 오류: {errs[:3]}")
    registry.write_jsonl(stage_dir / "track_registry.jsonl", track_rows)

    # 가시성 프로파일(#24 외부 스캔의 s02 편입) — 빈 마스크(병소 미가시)를
    # 결함이 아닌 가시성 데이터로 기록. s03 이 track별 largest_visible_span
    # 으로 후보를 좁힌다. 다중 track 비디오를 고려해 track_id 키(레거시
    # vid 키 파일과의 호환은 s03 이 폴백 처리).
    profile = _visibility_profile(stage_dir, track_rows)
    (stage_dir / "visibility_profile.json").write_text(
        json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {"backend": backend, "mock": backend == "mock",
               "n_tracks": len(track_rows),
               "n_videos_with_tracks": len({t["video_id"] for t in track_rows}),
               "n_visibility_profile": len(profile)}
    (stage_dir / "track_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _runs(idx_list: list[int]) -> list[list[int]]:
    """오름차순 정수 목록을 연속 구간 [start, end] 목록으로 병합(#24 와 동일)."""
    out: list[list[int]] = []
    for i in idx_list:
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out


def _visibility_profile(stage_dir: Path, track_rows: list[dict]) -> dict:
    profile = {}
    for r in track_rows:
        mdir = stage_dir / "masks" / r["video_id"] / r["track_id"].split(":")[1]
        idxs, empt = [], []
        for idx in range(r["frame_start"], r["frame_end"] + 1):
            m = common.read_mask(mdir / f"{idx:06d}.png")
            if m is None:
                continue  # 파일 결실은 가시성 데이터가 아님(레지스트리 검증 영역)
            idxs.append(idx)
            if not m.any():
                empt.append(idx)
        if not idxs:
            continue
        vis = sorted(set(idxs) - set(empt))
        spans = _runs(vis)
        profile[r["track_id"]] = {
            "video_id": r["video_id"],
            "frame_start": r["frame_start"], "frame_end": r["frame_end"],
            "n_frames": r["n_frames"], "scanned": len(idxs),
            "nonempty": len(vis), "coverage": round(len(vis) / len(idxs), 4),
            "empty_spans": _runs(sorted(empt)),
            "largest_visible_span": (max(spans, key=lambda s: s[1] - s[0])
                                     if spans else None),
            "representative_t": r["representative_t"],
        }
    return profile


def _load_manifest(run) -> dict:
    p = run.stage_dir("s00_frames") / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8"))


def pool_unit(run, unit: dict) -> dict:
    """비디오 1개의 SAM 2 전파 → track rows(임베딩 포함) — 풀 워커·순차 공용.

    masks/<video>/<track>·embeddings/<video>/<track>.npy 는 이 비디오 전용
    경로라 병렬 워커 간 충돌이 없다.
    """
    vid = unit["video_id"]
    backend = run.cfg.get("lesion", {}).get("backend", "sam2")
    stage_dir = run.stage_dir("s02_lesion")
    fbv = common.frames_by_video(run)
    node_of = common.nodes_by_frame(run)
    manifest = _load_manifest(run)
    entry = next(e for e in manifest["entries"] if e["video_id"] == vid)
    frame_rows = fbv[vid]

    prompts = _map_prompts_to_rows(entry["prompts"], frame_rows)
    masks_root = stage_dir / "masks" / vid
    if backend == "mock":
        frame_paths = [Path(fr["path"]) for fr in frame_rows]
        tracks = sam2.mock_propagate(frame_paths, prompts, masks_root, track_gap=15)
    else:
        avail = sam2.available(run.cfg)
        if not avail.ok:
            raise RuntimeError(f"SAM 2 사용 불가: {avail.reasons}")
        px_prompts = _prompts_to_pixels(prompts, frame_rows)
        tracks = _sam2_tracks_px(px_prompts, frame_rows, masks_root, run.cfg)

    track_rows = _track_rows(vid, tracks, frame_rows, node_of, run, stage_dir, backend)
    return {"track_rows": track_rows}


def _map_prompts_to_rows(prompts: list[dict], frame_rows: list[dict]) -> list[dict]:
    """원본 frame_idx → 스트라이드 보정 프롬프트(가장 가까운 전개 프레임).

    프롬프트 frame_idx 는 src(원본 순번) 좌표계 — 최근접 폴백도 src 좌표계
    에서 비교한다(deployed idx 와 혼합 비교하면 stride>1에서 엉뚱한 프레임
    으로 매핑된다 — #35 수정). object/gt_lesion 키는 그대로 전달.
    """
    src_map = {fr["src_idx"]: fr["idx"] for fr in frame_rows}
    out = []
    for p in prompts:
        idx = src_map.get(p["frame_idx"])
        if idx is None:
            nearest_src = min(src_map, key=lambda s: abs(s - p["frame_idx"]))
            idx = src_map[nearest_src]
        q = {"frame_idx": idx, "box": p["box"], "source": p.get("source", "")}
        for k in ("object", "gt_lesion"):
            if p.get(k) is not None:
                q[k] = p[k]
        out.append(q)
    return sorted(out, key=lambda p: p["frame_idx"])


def _prompts_to_pixels(prompts: list[dict], frame_rows: list[dict]) -> list[dict]:
    w, h = frame_rows[0]["width"], frame_rows[0]["height"]
    out = []
    for p in prompts:
        q = {"frame_idx": p["frame_idx"],
             "box": [p["box"][0] * w, p["box"][1] * h, p["box"][2] * w, p["box"][3] * h]}
        for k in ("object", "gt_lesion"):
            if p.get(k) is not None:
                q[k] = p[k]
        out.append(q)
    return out


def _sam2_tracks_px(px_prompts, frame_rows, masks_root, cfg):
    """실제 SAM 2 — 전개 프레임 경로 전달 후 track 단위로 재그룹화."""
    frame_paths = [fr["path"] for fr in frame_rows]
    flat = sam2.propagate(frame_paths, px_prompts, masks_root, cfg)
    grouped: dict[str, list[dict]] = {}
    meta: dict[str, dict] = {}
    for item in flat:
        grouped.setdefault(item["track_id"], []).append({"idx": item["idx"],
                                                         "mask_path": item["mask_path"]})
        meta.setdefault(item["track_id"], {k: item[k] for k in ("object", "gt_lesion")
                                           if item.get(k) is not None})
    return [{"track_id": tid, "frames": sorted(fs, key=lambda x: x["idx"]), **meta.get(tid, {})}
            for tid, fs in grouped.items()]


def _track_rows(vid, tracks, frame_rows, node_of, run, stage_dir, backend) -> list[dict]:
    emb_backend = run.cfg.get("embedding", {}).get("backend", "endofm")
    row_by_idx = {fr["idx"]: fr for fr in frame_rows}
    rows = []
    for tr in tracks:
        frames = tr["frames"]
        idxs = [f["idx"] for f in frames]
        nodes = sorted({node_of.get(f"{vid}:{i:06d}", {}).get("node_id")
                        for i in idxs} - {None})
        # 대표프레임: 품질(선명도) × 마스크 면적이 최대
        rep_idx, rep_score = idxs[0], -1.0
        for f in frames:
            fr = row_by_idx.get(f["idx"])
            mask = common.read_mask(f["mask_path"])
            area = float(np.count_nonzero(mask)) / (fr["height"] * fr["width"]) if mask is not None and fr else 0.0
            score = (fr.get("sharpness", 0.0) if fr else 0.0) * min(area / 0.01, 1.0)
            if score > rep_score:
                rep_idx, rep_score = f["idx"], score

        rep_frame = row_by_idx[rep_idx]
        rep_node = node_of.get(rep_frame["frame_id"], {}).get("node_id")
        # track_id 는 "video:track_xxxx" — 콜론은 경로에 쓸 수 없으므로 파일명은 지역부만
        emb_path = stage_dir / "embeddings" / vid / f"{tr['track_id'].split(':')[-1]}.npy"
        emb_path.parent.mkdir(parents=True, exist_ok=True)
        if emb_backend == "mock":
            # 목 임베딩 시드 = 대표프레임의 위상 노드 — 외관↔위상 상관 모사.
            # 같은 노드에서 관찰된 track은 같은 임베딩 → 재관찰 통합 경로 exercised.
            seed_key = f"{vid}:{rep_node if rep_node is not None else f'cell{rep_idx // 40}'}"
            emb = endofm.mock_embed([rep_frame["path"]], run.cfg, seed_key=seed_key)[0]
        else:
            emb = endofm.embed([rep_frame["path"]], run.cfg, seed_key=vid)[0]
        np.save(emb_path, emb)

        row = {
            "track_id": f"{vid}:{tr['track_id']}",
            "video_id": vid,
            "frame_start": min(idxs), "frame_end": max(idxs),
            "prompt_frames": tr.get("prompt_frames", []),
            "nodes": nodes,
            "representative_frame": rep_frame["frame_id"],
            "representative_t": rep_idx,
            "emb_path": str(emb_path),
            "n_frames": len(idxs),
            "n_video_frames": len(frame_rows),
            "mock": backend == "mock" or emb_backend == "mock",
        }
        # GT 병변 id(REAL-Colon unique_id) — s04 통합 점수에는 사용하지 않고
        # track↔GT 대응 평가(정체성 기여 정확도)용으로만 기록된다.
        if tr.get("gt_lesion"):
            row["gt_lesion"] = tr["gt_lesion"]
        rows.append(row)
    return rows


main = common.stage_cli(run, "s02_lesion")

if __name__ == "__main__":
    raise SystemExit(main())
