"""Pure checks for the non-MLLM page score. No OCR or DINO weights."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from webvibe_rl.metric_visual import Block, block_score, levenshtein_similarity, page_score


class MetricVisualTest(unittest.TestCase):
    def test_identical_text_and_empty_text(self) -> None:
        self.assertEqual(levenshtein_similarity("Details", "details"), 1.0)
        self.assertEqual(levenshtein_similarity("", "Details"), 0.0)

    def test_matching_block_scores_higher_than_a_missing_block(self) -> None:
        image = Image.new("RGB", (100, 80), (20, 40, 60))
        block = Block("Overview", 0.1, 0.1, 0.4, 0.3)
        matched = block_score([block], [block], image, image)
        missing = block_score([block], [], image, image)
        self.assertGreater(matched, 0.9)
        self.assertEqual(missing, 0.0)

    def test_page_score_is_the_iwr_low_level_average(self) -> None:
        page = page_score(ocr_text=1.0, dino=1.0)
        self.assertEqual(page["score"], 1.0)
        halved = page_score(ocr_text=0.0, dino=1.0)
        self.assertEqual(halved["score"], 0.5)
        self.assertEqual(halved["lvs"], 0.5)
        clamped = page_score(ocr_text=1.0, dino=-0.2)
        self.assertEqual(clamped["dino"], 0.0)
        self.assertEqual(clamped["score"], 0.5)

    def test_reference_feature_cache_follows_file_identity(self) -> None:
        from webvibe_rl.metric_worker import cache_get, cache_put

        with tempfile.TemporaryDirectory() as tmp:
            os.environ["WVRL_METRIC_CACHE"] = tmp
            image = Path(tmp) / "ref.jpg"
            image.write_bytes(b"same-bytes-v1")
            self.assertIsNone(cache_get(str(image)))
            cache_put(str(image), "Hello", [0.25, 0.75])
            text, vector = cache_get(str(image))
            self.assertEqual(text, "Hello")
            self.assertEqual(vector, [0.25, 0.75])
            image.write_bytes(b"same-bytes-v1-changed")
            self.assertIsNone(cache_get(str(image)))


if __name__ == "__main__":
    unittest.main()
