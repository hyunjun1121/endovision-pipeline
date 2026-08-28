"""s02 프롬프트 좌표 매핑 — src↔deployed(stride) 좌표계 분리·객체 키 전달(#35)."""

from __future__ import annotations

import unittest

from endovision.stages.s02_lesion import _map_prompts_to_rows, _prompts_to_pixels


def _rows(stride: int = 2, n_src: int = 20):
    return [{"frame_id": f"v:{i:06d}", "video_id": "v", "idx": i,
             "src_idx": i * stride, "width": 100, "height": 50}
            for i in range((n_src + stride - 1) // stride)]


class TestMapPromptsToRows(unittest.TestCase):
    def test_exact_src_match(self):
        out = _map_prompts_to_rows([{"frame_idx": 8, "box": [0, 0, 1, 1]}], _rows())
        self.assertEqual([p["frame_idx"] for p in out], [4])

    def test_odd_src_nearest_in_src_coordinates(self):
        """홀수 src(7) → src 좌표계 최근접(6→idx 3). deployed idx 직접 비교 버그 방어."""
        out = _map_prompts_to_rows([{"frame_idx": 7, "box": [0, 0, 1, 1]}], _rows())
        self.assertEqual(out[0]["frame_idx"], 3)

    def test_object_and_gt_lesion_passthrough(self):
        p = {"frame_idx": 4, "box": [0.1, 0.1, 0.2, 0.2], "source": "gt_boxes",
             "object": "001-004_1#0", "gt_lesion": "001-004_1"}
        out = _map_prompts_to_rows([p], _rows())
        self.assertEqual(out[0]["object"], "001-004_1#0")
        self.assertEqual(out[0]["gt_lesion"], "001-004_1")
        px = _prompts_to_pixels(out, _rows())
        self.assertEqual(px[0]["box"], [10.0, 5.0, 20.0, 10.0])
        self.assertEqual(px[0]["object"], "001-004_1#0")


if __name__ == "__main__":
    unittest.main()
