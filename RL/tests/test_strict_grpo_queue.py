"""Exercise the GRPO handoff without a cluster or a model service."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path


RL_ROOT = Path(__file__).resolve().parents[1]
QUEUE = RL_ROOT / "scripts/queue_strict_2k_grpo_after_current.sh"
CURRENT_TAG = "grpo_v3_2k_sftall31542_dpsk_gw_20261026"
NEXT_TAG = "grpo_v3_strict_2k_sftall31542_dpsk_gw_20261027"


class StrictGrpoQueue(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.ws = Path(self.temporary.name)
        self.work = self.ws / "WebVibe/RL/work"
        self.work.mkdir(parents=True)
        self.bin = self.ws / "bin"
        self.bin.mkdir()
        self.calls = self.ws / "calls.jsonl"
        self.env = {
            **os.environ,
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "QUEUE_WS": str(self.ws),
            "QUEUE_PYTHON": sys.executable,
            "QUEUE_PARSER": str(RL_ROOT / "scripts/parse_grpo_log_metrics.py"),
            "QUEUE_LOCK": str(self.ws / "queue.lock"),
            "FAKE_CALLS": str(self.calls),
            "FAKE_CURRENT_RUNNING": "0",
            "FAKE_NEXT_RUNNING": "0",
            "FAKE_POD_PRESENT": "1",
        }
        kubectl = self.bin / "kubectl"
        kubectl.write_text(
            f"#!{sys.executable}\n" + textwrap.dedent("""\
                import json
                import os
                import sys
                args = sys.argv[1:]
                with open(os.environ["FAKE_CALLS"], "a") as handle:
                    handle.write(json.dumps(args) + "\\n")
                if args[0] == "get":
                    if os.environ["FAKE_POD_PRESENT"] == "1":
                        print("pod/ryanhzheng-dev-codeagent-pods-test")
                    raise SystemExit(0)
                remote = args[args.index("--") + 1:]
                if remote[0] == "df":
                    print("mock storage is available")
                    raise SystemExit(0)
                if remote[0] == "nvidia-smi":
                    print("\\n".join(["0"] * 8))
                    raise SystemExit(0)
                if remote[0] == "env":
                    if os.environ.get("FAKE_LAUNCH_FAILURE") == "1":
                        raise SystemExit(1)
                    print("54321")
                    raise SystemExit(0)
                if remote[0] == "bash":
                    if "for env_file" in remote[2]:
                        raise SystemExit(1)
                    tag = remote[-1]
                    active = "FAKE_NEXT_RUNNING" if "strict_2k" in tag else "FAKE_CURRENT_RUNNING"
                    raise SystemExit(0 if os.environ[active] == "1" else 1)
                raise SystemExit(1)
                """),
            encoding="utf-8",
        )
        kubectl.chmod(0o755)
        scripts = self.ws / "WebVibe/RL/scripts"
        scripts.mkdir()
        (scripts / "watch_full_sft_grpo.sh").write_text(
            '#!/bin/bash\nprintf "%s\\n%s\\n" "$GRPO_RUN_SCRIPT" "$GRPO_SAVE_LIMIT" >"$GRPO_WS/guard_started"\n',
            encoding="utf-8",
        )

    def complete_current(
        self, exit_code=0, latest_step=250, final_checkpoint=True, final_model="unsharded"
    ):
        (self.work / f"{CURRENT_TAG}.status").write_text(
            f"[2026-10-27 00:00:00] start {CURRENT_TAG} rows=2000 steps=250\n"
            f"[2026-10-27 01:00:00] end {CURRENT_TAG} exit={exit_code}\n",
            encoding="utf-8",
        )
        (self.work / f"{CURRENT_TAG}.log").write_text(
            f"(Runner pid=1) Step {latest_step}\n  timing/step: 644.0\n",
            encoding="utf-8",
        )
        if final_checkpoint:
            actor = self.work / "ckpts" / CURRENT_TAG / "global_step_250/actor/huggingface"
            actor.mkdir(parents=True)
            if final_model == "unsharded":
                (actor / "model.safetensors").write_text("weights", encoding="utf-8")
            elif final_model == "sharded":
                shard = "model-00001-of-00001.safetensors"
                (actor / shard).write_text("weights", encoding="utf-8")
                (actor / "model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": {"weight": shard}}),
                    encoding="utf-8",
                )
        model = self.ws / (
            "WebVibe/SFT/outputs/swift_run_20261022_9b_v3_scaling/"
            "full_bs32_sftall_86k_sp2/v0-20261024-001234/checkpoint-986"
        )
        model.mkdir(parents=True)
        (model / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
        strict = self.work / "v3_rl_strict_20261023"
        strict.mkdir()
        (strict / "rl.jsonl").write_text("{}\n" * 2000, encoding="utf-8")

    def run_queue(self):
        result = subprocess.run(
            ["bash", str(QUEUE), "--once"],
            env=self.env, text=True, capture_output=True, timeout=20,
        )
        state = json.loads(
            (self.work / "strict_2k_grpo_after_current_20261027/queue_state.json")
            .read_text(encoding="utf-8")
        )
        calls = [
            json.loads(line) for line in self.calls.read_text(encoding="utf-8").splitlines()
        ]
        return result, state, calls

    def test_current_process_blocks_handoff(self):
        self.env["FAKE_CURRENT_RUNNING"] = "1"
        (self.work / f"{CURRENT_TAG}.pid").write_text("12345\n", encoding="utf-8")
        result, state, calls = self.run_queue()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(state["state"], "waiting_for_grpo")
        self.assertFalse(any("env" in call for call in calls))

    def test_missing_pod_waits(self):
        self.env["FAKE_POD_PRESENT"] = "0"
        result, state, _ = self.run_queue()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(state["state"], "waiting_for_pod")

    def test_failed_current_does_not_start_next(self):
        self.complete_current(exit_code=1)
        result, state, calls = self.run_queue()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(state["state"], "waiting_for_grpo_success")
        self.assertFalse(any("env" in call for call in calls))

    def test_final_metrics_must_reach_250(self):
        self.complete_current(latest_step=249)
        result, state, calls = self.run_queue()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(state["state"], "waiting_for_grpo_success")
        self.assertFalse(any("env" in call for call in calls))

    def test_missing_final_model_blocks_handoff(self):
        self.complete_current(final_checkpoint=False)
        result, state, calls = self.run_queue()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(state["state"], "waiting_for_grpo_success")
        self.assertFalse(any("env" in call for call in calls))

    def test_success_starts_strict_from_sft_not_previous_grpo(self):
        self.complete_current()
        self.env["FAKE_NEXT_RUNNING"] = "1"
        result, state, calls = self.run_queue()
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(state["state"], "grpo_running")
        launch = next(call for call in calls if "env" in call)
        self.assertIn(f"TAG={NEXT_TAG}", launch)
        self.assertIn(f"V3_RL_WORK={self.work}/v3_rl_strict_20261023", launch)
        model = next(item for item in launch if item.startswith("MODEL="))
        self.assertTrue(model.endswith("/checkpoint-986"), model)
        self.assertNotIn(CURRENT_TAG, model)
        self.assertIn("WVRL_RESUME=0", launch)
        self.assertIn("WVRL_SAVE_LIMIT=-1", launch)
        self.assertNotIn("SFT_NUM_EPOCHS=2", launch)
        for _ in range(20):
            if (self.ws / "guard_started").is_file():
                break
            time.sleep(0.05)
        self.assertTrue((self.ws / "guard_started").is_file())
        guard_args = (self.ws / "guard_started").read_text(encoding="utf-8").splitlines()
        self.assertEqual(
            guard_args,
            [str(self.ws / "WebVibe/RL/scripts/run_grpo_v3_strict_2k_sftall.sh"), "-1"],
        )

    def test_sharded_final_model_is_still_accepted(self):
        self.complete_current(final_model="sharded")
        self.env["FAKE_NEXT_RUNNING"] = "1"
        result, state, _ = self.run_queue()
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(state["state"], "grpo_running")

    def test_index_without_shards_is_not_accepted(self):
        self.complete_current()
        actor = self.work / "ckpts" / CURRENT_TAG / "global_step_250/actor/huggingface"
        (actor / "model.safetensors").unlink()
        (actor / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"weight": "model-00001-of-00001.safetensors"}}),
            encoding="utf-8",
        )
        result, state, calls = self.run_queue()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(state["state"], "waiting_for_grpo_success")
        self.assertFalse(any("env" in call for call in calls))

    def test_existing_next_checkpoint_is_not_overwritten(self):
        self.complete_current()
        (self.work / "ckpts" / NEXT_TAG / "global_step_25").mkdir(parents=True)
        result, state, calls = self.run_queue()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(state["state"], "existing_checkpoint")
        self.assertFalse(any("env" in call for call in calls))

    def test_launch_failure_is_nonzero(self):
        self.complete_current()
        self.env["FAKE_LAUNCH_FAILURE"] = "1"
        result, state, _ = self.run_queue()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(state["state"], "grpo_launch_failed")

    def test_cancelled_sft_entrypoint_fails_closed(self):
        result = subprocess.run(
            ["bash", str(RL_ROOT.parent / "SFT/scripts/queue_sft_all_2epoch_after_grpo.sh")],
            text=True, capture_output=True, timeout=5,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("cancelled", result.stderr)


if __name__ == "__main__":
    unittest.main()
