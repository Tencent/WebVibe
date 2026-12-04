"""Judge replica routing, model aliases, and failover without a model service."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from webvibe_rl import judge as judge_module
from webvibe_rl.judge import Judge, JudgeUnavailable
from webvibe_rl.verl_reward import _raise_if_judge_unavailable


class _ModelsResponse:
    def __init__(self, model: str) -> None:
        self.model = model

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {"data": [{"id": self.model}]}


class JudgeRouting(unittest.TestCase):
    def test_resolves_model_alias_per_replica(self):
        client = Judge(base_url="http://judge/v1", model="DeepSeek-V4.1-Flash-1017")
        with patch.dict("os.environ", {"WVRL_JUDGE_RESOLVE_MODEL": "1"}):
            client.resolve_model = True
            with patch.object(
                judge_module.httpx,
                "get",
                return_value=_ModelsResponse("deepseek-ai/DeepSeek-V4.1-Flash-1017"),
            ) as get:
                self.assertEqual(
                    client._model_for("http://judge/v1"),
                    "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                )
                self.assertEqual(
                    client._model_for("http://judge/v1"),
                    "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                )
        self.assertEqual(get.call_count, 1)

    def test_next_url_skips_marked_replica(self):
        client = Judge(
            base_url="http://dead/v1,http://live-a/v1,http://live-b/v1",
            model="judge",
        )
        with patch.object(judge_module, "_down_until", return_value={"http://dead/v1": 9999999999.0}):
            seen = set()
            for _ in range(12):
                url = client._next_url()
                seen.add(url)
                client._release_url(url)
        self.assertEqual(seen, {"http://live-a/v1", "http://live-b/v1"})

    def test_next_url_uses_least_in_flight_then_round_robin(self):
        client = Judge(
            base_url="http://busy/v1,http://idle-a/v1,http://idle-b/v1",
            model="judge",
        )
        client._inflight["http://busy/v1"] = 3
        with patch.object(judge_module, "_down_until", return_value={}):
            first = client._next_url()
            second = client._next_url()
        self.assertEqual({first, second}, {"http://idle-a/v1", "http://idle-b/v1"})
        self.assertEqual(client._inflight["http://idle-a/v1"], 1)
        self.assertEqual(client._inflight["http://idle-b/v1"], 1)

    def test_429_marks_replica_down(self):
        request = httpx.Request("POST", "http://judge/v1/chat/completions")
        response = httpx.Response(429, request=request)
        self.assertTrue(judge_module._replica_down(httpx.HTTPStatusError(
            "rate limited", request=request, response=response
        )))

    def test_page_fails_over_to_live_replica(self):
        with tempfile.TemporaryDirectory() as tmp:
            reference = Path(tmp) / "reference.jpg"
            generated = Path(tmp) / "generated.jpg"
            reference.write_bytes(b"reference")
            generated.write_bytes(b"generated")
            client = Judge(base_url="http://dead/v1,http://live/v1", model="judge")
            client.style = "vision2web"
            calls = []

            def complete(_content, base_url=None):
                calls.append(base_url)
                if base_url == "http://dead/v1":
                    raise httpx.ConnectError("connection refused")
                return '[{"name": "header", "score": 1.0, "reason": "same"}]'

            with patch.object(client, "_complete", side_effect=complete), \
                    patch.object(judge_module, "_mark_down") as mark_down, \
                    patch.object(judge_module.time, "sleep"):
                result = client.judge_page(reference, generated)

        self.assertEqual(calls, ["http://dead/v1", "http://live/v1"])
        self.assertEqual(result["score"], 1.0)
        mark_down.assert_called_once_with("http://dead/v1")

    def test_all_replicas_down_is_fatal(self):
        with tempfile.TemporaryDirectory() as tmp:
            reference = Path(tmp) / "reference.jpg"
            generated = Path(tmp) / "generated.jpg"
            reference.write_bytes(b"reference")
            generated.write_bytes(b"generated")
            client = Judge(base_url="http://dead-a/v1,http://dead-b/v1", model="judge", retries=2)
            client.style = "vision2web"
            down = {"http://dead-a/v1": 9999999999.0, "http://dead-b/v1": 9999999999.0}
            with patch.object(client, "_complete", side_effect=httpx.ConnectError("down")), \
                    patch.object(judge_module, "_down_until", return_value=down), \
                    patch.object(judge_module, "_mark_down"), \
                    patch.object(judge_module.time, "sleep"):
                with self.assertRaises(JudgeUnavailable):
                    client.judge_page(reference, generated)

    def test_reward_propagates_all_replicas_down(self):
        with self.assertRaises(JudgeUnavailable):
            _raise_if_judge_unavailable([
                {"error": "webvibe_rl.judge.JudgeUnavailable: all replicas are unavailable"}
            ])


if __name__ == "__main__":
    unittest.main()
