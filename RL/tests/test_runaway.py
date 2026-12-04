from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

from webvibe_rl.runaway import detect, extract_document, iter_generation_results, parse_allowed_assets


def page(records: int, *, close: bool = True, maps: int = 0, sections: int = 1) -> str:
    items = "\n".join(
        f'{{ slug: "item-{index}", name: "Item {index}" }},'
        for index in range(records)
    )
    mapped = "items.map((item) => item.name)" if maps else ""
    body = "<section>content</section>" * sections
    ending = "</body></html>" if close else ""
    return (
        "<!DOCTYPE html><html><body>"
        f"<main>{body}</main><script>const items=[{items}];"
        f"const rendered={mapped};</script>{ending}"
    )


class Detection(unittest.TestCase):
    def test_extract_document_keeps_the_longest_fence(self):
        response = "```html\n<!DOCTYPE html><html><body>ok</body></html>\n```"
        self.assertTrue(extract_document(response).startswith("<!DOCTYPE html>"))

    def test_allowed_assets_are_exact_paths(self):
        prompt = (
            "Images, in resources/images/: img_1.jpg, icon_1.svg\n"
            "Fonts, in resources/fonts/: Inter.woff2"
        )
        self.assertEqual(
            parse_allowed_assets(prompt),
            {
                "resources/images/img_1.jpg",
                "resources/images/icon_1.svg",
                "resources/fonts/Inter.woff2",
            },
        )

    def test_generation_iterator_yields_project_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project = root / "task"
            project.mkdir()
            (project / "generation.json").write_text(json.dumps({"ok": True}))
            _, directory, _ = next(iter_generation_results(root))
            self.assertEqual(directory, project)

    def test_truncated_runaway_array(self):
        result = detect(
            page(120, close=False),
            prompt="Images, in resources/images/: img_1.jpg",
            finish_reason="length",
            completion_tokens=65_536,
        )
        self.assertTrue(result.pathological)
        self.assertEqual(result.category, "truncated_runaway_array")
        self.assertIn("finish_reason_length", result.reasons)
        self.assertIn("incomplete_html", result.reasons)
        self.assertIn("record_limit_exceeded", result.reasons)
        self.assertEqual(result.features["record_count"], 120)

    def test_complete_but_late_large_array(self):
        result = detect(
            page(120, close=True, maps=1, sections=1),
            prompt="Images, in resources/images/: img_1.jpg",
            finish_reason="stop",
            completion_tokens=61_000,
        )
        self.assertEqual(result.category, "complete_runaway_array")
        self.assertIn("late_closure_with_large_array", result.reasons)

    def test_normal_page_is_ok(self):
        document = page(3, close=True, maps=1, sections=2)
        result = detect(
            document,
            prompt="Images, in resources/images/: img_1.jpg",
            finish_reason="stop",
            completion_tokens=12_000,
        )
        self.assertFalse(result.pathological)
        self.assertEqual(result.category, "ok")

    def test_invalid_asset_is_flagged(self):
        document = page(3, close=True, maps=1, sections=1).replace(
            "<body>", '<body><img src="resources/images/img_2.jpg">'
        )
        result = detect(
            document,
            prompt="Images, in resources/images/: img_1.jpg",
            finish_reason="stop",
            completion_tokens=12_000,
        )
        self.assertEqual(result.category, "invalid_asset")
        self.assertIn("invalid_asset_refs", result.reasons)
        self.assertEqual(result.features["invalid_asset_count"], 1)

    def test_blank_evidence(self):
        result = detect(
            page(3, close=True, maps=1, sections=1),
            prompt="Images, in resources/images/: img_1.jpg",
            finish_reason="stop",
            completion_tokens=12_000,
            blank_evidence=True,
        )
        self.assertEqual(result.category, "blank_runtime")
        self.assertIn("blank_runtime", result.reasons)


class PairBuilder(unittest.TestCase):
    @staticmethod
    def _module():
        script = Path(__file__).resolve().parents[1] / "scripts" / "build_runaway_dpo_pairs.py"
        spec = importlib.util.spec_from_file_location("build_runaway_dpo_pairs", script)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        return module

    def test_candidate_manifest_is_compatible_with_rollout_py(self):
        module = self._module()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "candidates.jsonl"
            module._write_candidates(output, [{
                "id": "webvibe_v3_site_test",
                "problem": "Build the site.",
                "images": ["/tmp/not-checked.jpg"],
                "metadata": {"template": "test"},
                "chosen": "```html\n...</html>\n```",
            }])
            row = json.loads(output.read_text())
            self.assertEqual(row["site_id"], row["id"])
            self.assertEqual(row["prompt"], row["problem"])
            self.assertIn("images", row)

    def test_rollout_py_multi_response_files_are_indexed(self):
        module = self._module()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            site = "webvibe_v3_site_test"
            (root / f"{site}.json").write_text(json.dumps({
                "site_id": site,
                "responses": [
                    {"text": "```html\none", "finish": "length"},
                    {"text": "```html\n</html>\n```", "finish": "stop"},
                ],
            }))
            index = module._rollout_index(root)
            self.assertEqual(len(index[site]), 2)
            self.assertEqual(index[site][0]["finish_reason"], "length")

    def test_sft_gold_and_runaway_rollout_become_one_pair(self):
        module = self._module()

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sft = root / "sft.jsonl"
            sft.write_text(json.dumps({
                "id": "webvibe_v3_site_test",
                "messages": [
                    {"role": "user", "content": "Build the site. Items such as Alpha and Beta."},
                    {"role": "assistant", "content": "```html\n" + page(3, maps=1) + "\n```\n"},
                ],
                "images": ["/tmp/not-checked.jpg"],
                "metadata": {
                    "site_id": "site_test",
                    "tokens": {"answer": 25_000},
                    "fitted": {"template_task": "test"},
                },
            }) + "\n")
            rollout = root / "rollouts" / "webvibe_v3_site_test"
            rollout.mkdir(parents=True)
            (rollout / "generation.json").write_text(json.dumps({
                "id": "webvibe_v3_site_test",
                "finish_reason": "length",
                "usage": {"completion_tokens": 65_536},
            }))
            (rollout / ".direct_raw_response.txt").write_text(
                "```html\n" + page(120, close=False) + "\n"
            )
            output = root / "pairs.jsonl"
            with contextlib.redirect_stdout(io.StringIO()):
                module.main([
                    "--sft-data", str(sft),
                    "--rollouts", str(root / "rollouts"),
                    "--out", str(output),
                    "--limit", "1",
                    "--min-gold-maps", "1",
                    "--min-gold-sections", "1",
                    "--min-gold-records", "1",
                ])
            row = json.loads(output.read_text())
            self.assertEqual(row["metadata"]["negative"]["category"], "truncated_runaway_array")
            self.assertIn("</html>", row["messages"][1]["content"])
            self.assertNotIn("</html>", row["rejected_response"])


if __name__ == "__main__":
    unittest.main()
