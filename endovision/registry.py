"""JSONL 레지스트리 읽기·쓰기·스키마 검증.

레지스트리는 파이프라인의 유일한 상호계약이다(외부 레포 무수정 원칙의 핵심).
스테이지 간 통신은 전부 이 파일 기반 레지스트리로만 이루어진다.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

# 종류별 필수 키 (확장은 자유, 필수 키는 하위호환 보장 대상)
SCHEMAS: dict[str, set[str]] = {
    "frames": {"frame_id", "video_id", "idx", "path"},
    "nodes": {"frame_id", "video_id", "node_id"},
    "tracks": {"track_id", "video_id", "frame_start", "frame_end"},
    "lesions": {"lesion_id"},
    "merge_candidates": {"track_a", "track_b", "score"},
    "keyframes": {"track_id", "frame_ids"},
}


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    rows: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: str | Path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def validate(kind: str, rows: list[dict]) -> list[str]:
    """필수 키 누락 행을 '[i] 누락: ...' 메시지 목록으로 반환(빈 목록 = 통과)."""
    if kind not in SCHEMAS:
        return [f"알 수 없는 레지스트리 종류: {kind}"]
    required = SCHEMAS[kind]
    errors = []
    for i, row in enumerate(rows):
        missing = required - set(row)
        if missing:
            errors.append(f"[{i}] 누락: {sorted(missing)}")
    return errors


# ── run 편의 로더 ─────────────────────────────────────────────

def frames(run_dir: str | Path, video_id: str | None = None) -> list[dict]:
    rows = read_jsonl(Path(run_dir) / "00_frames" / "frame_registry.jsonl")
    return [r for r in rows if video_id is None or r["video_id"] == video_id]


def nodes(run_dir: str | Path, video_id: str | None = None) -> list[dict]:
    rows = read_jsonl(Path(run_dir) / "01_topology" / "node_registry.jsonl")
    return [r for r in rows if video_id is None or r["video_id"] == video_id]


def tracks(run_dir: str | Path, video_id: str | None = None) -> list[dict]:
    rows = read_jsonl(Path(run_dir) / "02_lesion" / "track_registry.jsonl")
    return [r for r in rows if video_id is None or r["video_id"] == video_id]


def merge_candidates(run_dir: str | Path) -> list[dict]:
    return read_jsonl(Path(run_dir) / "04_lesion_db" / "merge_candidates.jsonl")


def lesions(run_dir: str | Path) -> list[dict]:
    return read_jsonl(Path(run_dir) / "04_lesion_db" / "lesion_db.jsonl")


def as_bool(v: Any) -> bool:
    return bool(v)
