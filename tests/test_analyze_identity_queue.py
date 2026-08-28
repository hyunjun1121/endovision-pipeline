"""analyze_identity_queue 계약 테스트(#36) — 라벨링·임계 시뮬레이션·권고.

scripts/ 모듈은 importlib 로 적재(test_pipeline_mock 패턴 계승).
"""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(
        name, CODE_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


aiq = _load_script("analyze_identity_queue")


def _tracks():
    return [
        {"track_id": "v:A1", "video_id": "v", "gt_lesion": "X"},
        {"track_id": "v:A2", "video_id": "v", "gt_lesion": "X"},
        {"track_id": "v:A3", "video_id": "v", "gt_lesion": "X"},
        {"track_id": "v:B1", "video_id": "v", "gt_lesion": "Y"},
        {"track_id": "v:B2", "video_id": "v", "gt_lesion": "Y"},
        {"track_id": "v:U1", "video_id": "v"},  # gt 미기록(t1류)
    ]


def _cands():
    def c(a, b, score):
        return {"track_a": f"v:{a}", "track_b": f"v:{b}", "score": score,
                "components": {"appearance": score * 0.8, "node": 0.1, "temporal": 0.2},
                "decision": "queue"}
    return [c("A1", "A2", 0.62), c("A2", "A3", 0.58), c("B1", "B2", 0.50),
            c("A1", "B1", 0.45), c("A1", "U1", 0.55)]


class TestLabelPairs(unittest.TestCase):
    def test_labels(self):
        labels, gt_of = aiq.label_pairs(_cands(), _tracks())
        self.assertEqual(labels, ["same_gt", "same_gt", "same_gt", "diff_gt", "unknown"])
        self.assertEqual(gt_of["v:A1"], "X")
        self.assertIsNone(gt_of["v:U1"])


class TestSimulate(unittest.TestCase):
    def setUp(self):
        self.tracks = _tracks()
        self.cands = _cands()
        self.labels, self.gt_of = aiq.label_pairs(self.cands, self.tracks)

    def test_default_no_autos(self):
        r = aiq.simulate(self.cands, self.labels, self.tracks, self.gt_of, 0.75, 0.35)
        self.assertEqual(r["n_auto"], 0)
        self.assertEqual(r["mixed_clusters"], 0)
        self.assertEqual(r["same_gt_recall"], 0.0)
        # 전부 단일 클러스터 → 파편화 = 트랙 수
        frag = r["fragmentation_per_uid"]
        self.assertEqual((frag["X"], frag["Y"]), (3, 2))

    def test_lower_threshold_pure_recall(self):
        r = aiq.simulate(self.cands, self.labels, self.tracks, self.gt_of, 0.50, 0.35)
        self.assertEqual(r["n_auto"], 4)  # A1A2·A2A3·B1B2·A1U1(unknown 포함)
        # unknown 은 정밀도 분모에서 제외 — same/diff 만으로 판정.
        self.assertEqual(r["pairwise_precision"], 1.0)
        self.assertEqual(r["same_gt_recall"], 1.0)
        self.assertEqual(r["fragmentation_per_uid"], {"X": 1, "Y": 1})

    def test_impure_threshold(self):
        r = aiq.simulate(self.cands, self.labels, self.tracks, self.gt_of, 0.45, 0.35)
        self.assertEqual(r["pairwise_precision"], 3 / 4)  # diff_gt 쌍 포함
        self.assertEqual(r["mixed_clusters"], 1)


class TestRecommend(unittest.TestCase):
    def _rows(self, cands):
        tracks = _tracks()
        labels, gt_of = aiq.label_pairs(cands, tracks)
        grid = sorted({*aiq.GRID, 0.75}, reverse=True)
        rows = [aiq.simulate(cands, labels, tracks, gt_of, t, 0.35) for t in grid]
        default = next(r for r in rows if r["auto_merge"] == 0.75)
        return rows, default

    def test_adopts_max_recall_pure_threshold(self):
        rows, default = self._rows(_cands())
        rec = aiq.recommend(rows, default)
        self.assertTrue(rec["adopt"])
        self.assertEqual(rec["auto_merge"], 0.50)
        self.assertEqual(rec["same_gt_recall"], 1.0)

    def test_rejects_when_no_pure_option(self):
        def c(a, b, score):
            return {"track_a": f"v:{a}", "track_b": f"v:{b}", "score": score,
                    "components": {"appearance": 0, "node": 0, "temporal": 0},
                    "decision": "queue"}
        # same_gt 최고 0.44 < diff_gt 0.50 → 순수 하향 불가능
        cands = [c("A1", "A2", 0.44), c("A1", "B1", 0.50), c("B1", "B2", 0.40)]
        rows, default = self._rows(cands)
        rec = aiq.recommend(rows, default)
        self.assertFalse(rec["adopt"])


class TestMainEndToEnd(unittest.TestCase):
    def test_run_dir_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "run-x"
            (run / "02_lesion").mkdir(parents=True)
            (run / "04_lesion_db").mkdir(parents=True)
            (run / "02_lesion" / "track_registry.jsonl").write_text(
                "\n".join(json.dumps(t, ensure_ascii=False) for t in _tracks()) + "\n",
                encoding="utf-8")
            (run / "04_lesion_db" / "merge_candidates.jsonl").write_text(
                "\n".join(json.dumps(c, ensure_ascii=False) for c in _cands()) + "\n",
                encoding="utf-8")
            rc = aiq.main(["--run", str(run)])
            self.assertEqual(rc, 0)
            result = json.loads(
                (run / "04_lesion_db" / "identity_queue_analysis.json")
                .read_text(encoding="utf-8"))
            self.assertEqual(result["n_pairs"], 5)
            self.assertEqual(result["labels"], {"same_gt": 3, "diff_gt": 1, "unknown": 1})
            self.assertIn("recommendation", result)
            md = (run / "04_lesion_db" / "identity_queue_analysis.md").read_text(encoding="utf-8")
            self.assertIn("임계 시뮬레이션", md)

    def test_labels_dict_keeps_zero_count_keys(self):
        # unknown 쌍 0 이어도 세 키 고정(#36 서버 검증 dict 비교 실패 회귀 방지)
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "run-y"
            (run / "02_lesion").mkdir(parents=True)
            (run / "04_lesion_db").mkdir(parents=True)
            tracks = [t for t in _tracks() if t["track_id"] != "v:U1"]
            cands = [c for c in _cands()
                     if "U1" not in c["track_a"] + c["track_b"]]
            (run / "02_lesion" / "track_registry.jsonl").write_text(
                "\n".join(json.dumps(t, ensure_ascii=False) for t in tracks) + "\n",
                encoding="utf-8")
            (run / "04_lesion_db" / "merge_candidates.jsonl").write_text(
                "\n".join(json.dumps(c, ensure_ascii=False) for c in cands) + "\n",
                encoding="utf-8")
            self.assertEqual(aiq.main(["--run", str(run)]), 0)
            result = json.loads(
                (run / "04_lesion_db" / "identity_queue_analysis.json")
                .read_text(encoding="utf-8"))
            self.assertEqual(result["labels"], {"same_gt": 3, "diff_gt": 1, "unknown": 0})


if __name__ == "__main__":
    unittest.main()
