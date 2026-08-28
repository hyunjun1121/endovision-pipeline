"""스테이지 04 — [기여: 정체성] track–node 연결·통합 → 지속 병변 객체.

score = wa·cos(EndoFM) + wb·node 호환도 + wc·시간적 개연성(삽입/회수 위상)
(구현계획 §6 1순위). 상단 자동 통합 / 중간 의료진 확인 대기열 / 신뢰도 보고.

출력: 04_lesion_db/merge_candidates.jsonl, lesion_db.jsonl, review_queue.csv
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .. import registry
from ..identity import build_lesion_db
from . import common


def run(run, force: bool = False) -> dict:
    stage_dir = run.stage_dir("s04_lesion_db")
    tracks = registry.tracks(run.run_dir)
    records = []
    for tr in tracks:
        emb = np.load(tr["emb_path"]) if tr.get("emb_path") and Path(tr["emb_path"]).exists() else None
        records.append({
            "track_id": tr["track_id"],
            "video_id": tr["video_id"],
            "emb": emb,
            "nodes": tr.get("nodes", []),
            "representative_t": tr["representative_t"],
            "frame_start": tr["frame_start"],
            "frame_end": tr["frame_end"],
            "n_frames": tr.get("n_video_frames", tr["frame_end"] + 1),
        })

    result = build_lesion_db(records, run.cfg.get("identity", {}))

    registry.write_jsonl(stage_dir / "merge_candidates.jsonl", result["candidates"])
    registry.write_jsonl(stage_dir / "lesion_db.jsonl", result["lesions"])
    _write_review_queue(stage_dir / "review_queue.csv", result["review_queue"])

    summary = {
        "n_tracks": len(records),
        "n_auto_pairs": sum(1 for c in result["candidates"] if c["decision"] == "auto"),
        "n_queue": len(result["review_queue"]),
        "n_reject": sum(1 for c in result["candidates"] if c["decision"] == "reject"),
        "n_lesions": len(result["lesions"]),
        "n_merged_lesions": sum(1 for l in result["lesions"] if l["n_tracks"] > 1),
    }
    (stage_dir / "identity_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _write_review_queue(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["track_a", "track_b", "score", "appearance", "node", "temporal",
                    "확인결과", "확인자"])  # 의료진 확인용 빈 열
        for r in rows:
            c = r["components"]
            w.writerow([r["track_a"], r["track_b"], round(r["score"], 4),
                        round(c["appearance"], 4), round(c["node"], 4),
                        round(c["temporal"], 4), "", ""])


main = common.stage_cli(run, "s04_lesion_db")

if __name__ == "__main__":
    raise SystemExit(main())
