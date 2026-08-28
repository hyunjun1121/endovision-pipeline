"""REAL-Colon VOC XML 파서(scan_realcolon_boxes)·s02 프롬프트 좌표 매핑 — #35.

실물 배포 형식(어노테이션 tarball 전수 판독) 기반 계약:
  annotations/<스템>.xml · <size> 검사별 상이 · <object> 는 unique_id+bndbox.
세그먼트 분리(gt_gap_tolerance)·재프롬프트 주기(prompt_interval)·정규화[0,1].
"""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from endovision.datasets.manifest import (
    build_video_entry, scan_frames_dir, scan_realcolon_boxes,
)


def _xml(stem: str, uid: str, box: tuple[int, int, int, int], w: int = 40, h: int = 30) -> str:
    xmin, ymin, xmax, ymax = box
    return f"""<annotation>
  <folder>frames</folder>
  <filename>{stem}.jpg</filename>
  <size><width>{w}</width><height>{h}</height><depth>3</depth></size>
  <object>
    <name>lesion</name>
    <unique_id>{uid}</unique_id>
    <box_id>0</box_id>
    <bndbox><xmin>{xmin}</xmin><xmax>{xmax}</xmax><ymin>{ymin}</ymin><ymax>{ymax}</ymax></bndbox>
  </object>
</annotation>"""


def _empty_xml(stem: str, w: int = 40, h: int = 30) -> str:
    """미주석 프레임 XML — 실물과 동일하게 filename·size 만 존재(<object> 없음)."""
    return (f"<annotation><filename>{stem}.jpg</filename>"
            f"<size><width>{w}</width><height>{h}</height><depth>3</depth></size>"
            f"</annotation>")


def _layout(td, n_frames: int = 20, annotated: dict[str, list[int]] | None = None) -> Path:
    """data/realcolon/<vid>/*.jpg + annotations/*.xml 가짜 배치(미주석 프레임은 빈 XML)."""
    vid_dir = Path(td) / "realcolon" / "001-004"
    ann = vid_dir / "annotations"
    ann.mkdir(parents=True)
    for i in range(n_frames):
        stem = f"001-004_{i}"
        (vid_dir / f"{stem}.jpg").write_bytes(b"jpeg-bytes")
        uid = next((u for u, idxs in (annotated or {}).items() if i in idxs), None)
        text = _xml(stem, uid, (4, 6, 20, 15)) if uid else _empty_xml(stem)
        (ann / f"{stem}.xml").write_text(text, encoding="utf-8")
    return vid_dir


CFG = {"lesion": {"prompt_interval": 5, "gt_gap_tolerance": 3},
       "paths": {"data_root": "/tmp"}}


class TestScanRealcolonBoxes(unittest.TestCase):
    def test_normalization_and_cadence(self):
        """bndbox 픽셀 → 정규화[0,1] XYXY(xml size 기준)·세그먼트 첫+interval 주기."""
        with TemporaryDirectory() as td:
            # lesion 1: 0-8 연속(갭≤3) → 단일 세그먼트, interval 5 → 프롬프트 0,5(8은 <5 간격)
            vid = _layout(td, annotated={"001-004_1": list(range(0, 9)),
                                         "001-004_2": [12]})
            frames = scan_frames_dir(vid, "realcolon")
            prompts = scan_realcolon_boxes(vid, CFG, frames)
            p1 = [p for p in prompts if p["gt_lesion"] == "001-004_1"]
            self.assertEqual([p["frame_idx"] for p in p1], [0, 5])
            self.assertEqual(prompts[-1]["gt_lesion"], "001-004_2")
            box = p1[0]["box"]
            self.assertEqual(box, [4 / 40, 6 / 30, 20 / 40, 15 / 30])
            for p in prompts:
                self.assertEqual(p["source"], "gt_boxes")
                self.assertRegex(p["object"], r"^001-004_\d+#\d+$")

    def test_segment_split_on_gap(self):
        """공백 > gap_tol 이면 같은 병변도 별도 세그먼트(#0/#1) — 재관찰 후보."""
        with TemporaryDirectory() as td:
            vid = _layout(td, annotated={"001-004_1": [2, 3, 4, 10, 11]})
            prompts = scan_realcolon_boxes(vid, CFG, scan_frames_dir(vid, "realcolon"))
            objs = {p["object"] for p in prompts}
            self.assertEqual(objs, {"001-004_1#0", "001-004_1#1"})
            # 세그먼트별 첫 프레임 재앵커 — 갭 후에도 프롬프트 보장
            self.assertEqual(sorted(p["frame_idx"] for p in prompts), [2, 10])

    def test_missing_annotations_raises(self):
        with TemporaryDirectory() as td:
            vid = Path(td) / "realcolon" / "x"
            vid.mkdir(parents=True)
            with self.assertRaises(ValueError):
                scan_realcolon_boxes(vid, CFG, ["a.jpg"])

    def test_xml_referencing_unknown_frame_raises(self):
        with TemporaryDirectory() as td:
            vid = _layout(td, annotated={"001-004_1": [0]})
            (vid / "annotations" / "001-004_999.xml").write_text(
                _xml("001-004_999", "001-004_1", (1, 1, 2, 2)), encoding="utf-8")
            with self.assertRaises(ValueError):
                scan_realcolon_boxes(vid, CFG, sorted(p.name for p in vid.glob("*.jpg")))


class TestBuildVideoEntryRealcolon(unittest.TestCase):
    def test_entry_contract_with_stride(self):
        with TemporaryDirectory() as td:
            vid = _layout(td, annotated={"001-004_1": [0, 1, 2]})
            cfg = dict(CFG)
            cfg["paths"]["data_root"] = str(Path(td) / "realcolon")
            video = {"video_id": "rc-test", "dataset": "realcolon", "role": "t2",
                     "path": str(vid), "prompt_source": "gt_boxes", "stride": 2}
            entry = build_video_entry(cfg, video)
            self.assertEqual(entry["n_frames"], 20)
            self.assertEqual(entry["stride"], 2)
            self.assertEqual(len(entry["prompts"]), 1)  # 세그먼트 1개·interval 내 1프롬프트
            self.assertIn("CC BY-NC-SA", entry["license"])

    def test_stride_absent_omits_key(self):
        with TemporaryDirectory() as td:
            vid = _layout(td, annotated={"001-004_1": [0]})
            cfg = dict(CFG)
            video = {"video_id": "rc-test", "dataset": "realcolon", "role": "t2",
                     "path": str(vid), "prompt_source": "gt_boxes"}
            entry = build_video_entry(cfg, video)
            self.assertNotIn("stride", entry)


if __name__ == "__main__":
    unittest.main()
