"""[기여 1] 위상 인지 병변 정체성 — track 연결·통합 (구현계획 §6 1순위).

score = wa·cos(EndoFM 외관) + wb·node 호환도 + wc·시간적 개연성(삽입/회수 위상)
상단 자동 통합 / 중간 의료진 확인 대기열 / 하단 기각, 신뢰도 보고.

검사 내(intra-procedure) 통합만 수행한다. 검사 간(localization_vg) 통합은
SCI 단계의 확장 영역 — 인터페이스만 남겨둔다.
순수 함수(torch 불필요).
"""

from __future__ import annotations

import numpy as np


def appearance_score(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """EndoFM 임베딩 코사인 → [0,1] ((cos+1)/2)."""
    a, b = np.asarray(emb_a, float), np.asarray(emb_b, float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.clip((np.dot(a, b) / (na * nb) + 1.0) / 2.0, 0.0, 1.0))


def node_compatibility(nodes_a, nodes_b) -> float:
    """node 집합 Jaccard → [0,1]. 같은 node에서 관찰된 track일수록 높게."""
    sa, sb = set(nodes_a or []), set(nodes_b or [])
    union = sa | sb
    if not union:
        return 0.0
    return len(sa & sb) / len(union)


def temporal_plausibility(
    t_a: float, t_b: float, n_frames: int, min_phase_sep: float = 0.25
) -> float:
    """삽입/회수 위상 기반 시간적 개연성 → [0,1].

    대장내시경의 재관찰은 주로 회수(withdrawal) 구간의 역주행 재방문에서
    발생한다. 같은 병변의 재관찰 쌍은 (f_a + f_b ≈ 1) 대칭 위상에서
    나타나는 경향을 이용한다:
      mirror  = 위상 대칭성 (|f_a+f_b−1| → 0 이면 1)
      sep_ok  = 위상 거리가 min_phase_sep 이상 (인접 연속 관찰과 구분)
    인접 시간(같은 구간 연속 관찰)은 낮은 값 → 재식별 후보에서 배제.
    """
    if n_frames <= 1:
        return 0.0
    fa, fb = t_a / n_frames, t_b / n_frames
    mirror = 1.0 - min(abs(fa + fb - 1.0) / 0.5, 1.0)
    dist = abs(fa - fb)
    sep_ok = min(max((dist - min_phase_sep) / max(min_phase_sep, 1e-6), 0.0), 1.0)
    return 0.5 * (mirror + sep_ok)


def merge_score(
    emb_a, emb_b, nodes_a, nodes_b, t_a, t_b, n_frames, weights: dict
) -> tuple[float, dict]:
    """가중 통합 점수와 성분별 값(해석 가능성·의료진 확인 UI 근거)."""
    comp = {
        "appearance": appearance_score(emb_a, emb_b),
        "node": node_compatibility(nodes_a, nodes_b),
        "temporal": temporal_plausibility(
            t_a, t_b, n_frames, weights.get("_min_phase_sep", 0.25)
        ),
    }
    score = (
        weights.get("appearance", 0.5) * comp["appearance"]
        + weights.get("node", 0.3) * comp["node"]
        + weights.get("temporal", 0.2) * comp["temporal"]
    )
    return float(score), comp


def decide(score: float, thresholds: dict) -> str:
    """auto(자동 통합) / queue(의료진 확인 대기열) / reject."""
    if score >= thresholds.get("auto_merge", 0.75):
        return "auto"
    if score >= thresholds.get("reject", 0.35):
        return "queue"
    return "reject"


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def build_lesion_db(tracks: list[dict], cfg_identity: dict) -> dict:
    """track 목록에서 쌍 점수 → 자동 통합 클러스터 → 지속 병변 객체.

    tracks: [{track_id, video_id, emb, nodes, frame_start, frame_end, n_frames?}]
    반환: {candidates: [...], lesions: [...], review_queue: [...]}
    """
    weights = dict(cfg_identity.get("weights", {}))
    thresholds = cfg_identity.get("thresholds", {})
    weights["_min_phase_sep"] = cfg_identity.get("revisit_phase_separation", 0.25)

    candidates, auto_pairs = [], []
    for i in range(len(tracks)):
        for j in range(i + 1, len(tracks)):
            a, b = tracks[i], tracks[j]
            if a["video_id"] != b["video_id"]:
                continue  # 검사 내 통합만 (검사 간은 SCI 확장)
            span = max(a.get("n_frames", 0), b.get("n_frames", 0), a["frame_end"], b["frame_end"])
            score, comp = merge_score(
                a.get("emb"), b.get("emb"), a.get("nodes", []), b.get("nodes", []),
                a["representative_t"], b["representative_t"], span + 1, weights,
            )
            decision = decide(score, thresholds)
            row = {"track_a": a["track_id"], "track_b": b["track_id"], "score": score,
                   "components": comp, "decision": decision}
            candidates.append(row)
            if decision == "auto":
                auto_pairs.append((i, j))

    uf = UnionFind(len(tracks))
    for i, j in auto_pairs:
        uf.union(i, j)

    clusters: dict[int, list[int]] = {}
    for i in range(len(tracks)):
        clusters.setdefault(uf.find(i), []).append(i)

    lesions, review_queue = [], []
    cluster_of = {i: root for root, members in clusters.items() for i in members}
    for row in candidates:
        if row["decision"] != "queue":
            continue
        # 큐 항목은 자동 통합으로 이미 같은 병변이 된 쌍은 제외
        ia = next(i for i, t in enumerate(tracks) if t["track_id"] == row["track_a"])
        ib = next(i for i, t in enumerate(tracks) if t["track_id"] == row["track_b"])
        if cluster_of[ia] != cluster_of[ib]:
            review_queue.append(row)

    for k, (root, members) in enumerate(sorted(clusters.items())):
        member_ids = [tracks[i]["track_id"] for i in members]
        intra = [r["score"] for r in candidates
                 if r["track_a"] in member_ids and r["track_b"] in member_ids]
        confidence = float(np.mean(intra)) if intra else 1.0
        lesions.append({
            "lesion_id": f"L{k:03d}",
            "video_id": tracks[members[0]]["video_id"],
            "member_tracks": member_ids,
            "n_tracks": len(member_ids),
            "confidence": round(confidence, 4),
            "source": "auto" if len(member_ids) > 1 else "single",
        })
    return {"candidates": candidates, "lesions": lesions, "review_queue": review_queue}
