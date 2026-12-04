"""Mode switch, repair selection and token credit. No browser and no GPU."""
from __future__ import annotations

import inspect
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from webvibe_rl import blame, credit, region, reward, sdpo, select
from webvibe_rl.hooks import after_reward_sdpo
from webvibe_rl.modes import MODES, ModeError, environment, get


class Modes(unittest.TestCase):
    def test_e1_clears_hooks(self):
        env = environment(get("e1"))
        self.assertEqual(env["WVRL_POST_REWARD_HOOK"], "none")
        self.assertEqual(env["WVRL_DETACHED_ORACLE"], "false")
        self.assertEqual(env["WVRL_CREDIT"], "none")

    def test_repair_modes_share_the_oracle_hook(self):
        for name in ("e2", "e3", "e4", "e6", "e7"):
            env = environment(get(name))
            self.assertEqual(env["WVRL_POST_REWARD_HOOK"], "webvibe_rl.hooks:after_reward")
            self.assertEqual(env["WVRL_DETACHED_ORACLE"], "true")
            self.assertEqual(env["WVRL_RETURN_FEEDBACK"], "1")
        self.assertEqual(environment(get("e2"))["WVRL_CREDIT"], "none")
        self.assertEqual(environment(get("e3"))["WVRL_CREDIT"], "diff")
        self.assertEqual(environment(get("e4"))["WVRL_CREDIT"], "hunk")

    def test_scale_switches(self):
        for name in ("e1", "e2", "e3", "e4"):
            env = environment(get(name))
            self.assertEqual(env["WVRL_SCALE_REWARDS"], "true")
            self.assertEqual(env["WVRL_DIRECTIONAL_GAIN"], "false")
            self.assertEqual(env["WVRL_ORACLE_SIGMA_NORM"], "false")
        e6 = environment(get("e6"))
        self.assertEqual(e6["WVRL_SCALE_REWARDS"], "true")
        self.assertEqual(e6["WVRL_ORACLE_SIGMA_NORM"], "true")
        self.assertEqual(e6["WVRL_CREDIT"], "none")
        e7 = environment(get("e7"))
        self.assertEqual(e7["WVRL_SCALE_REWARDS"], "false")
        self.assertEqual(e7["WVRL_DIRECTIONAL_GAIN"], "true")
        self.assertEqual(e7["WVRL_ORACLE_SIGMA_NORM"], "false")

    def test_e5_is_refused(self):
        with self.assertRaises(ModeError):
            environment(get("e5"))

    def test_unknown_mode(self):
        with self.assertRaises(ModeError):
            get("e9")

    def test_every_mode_is_listed(self):
        self.assertEqual(set(MODES), {"e1", "e1-1", "e1-2", "e1-3", "e1-4", "e2", "e3", "e4", "e5", "e6", "e7",
                                      "negrl", "negrl-neg"})

    def test_negrl_modes(self):
        paired = environment(get("negrl"))
        self.assertEqual(paired["WVRL_POST_REWARD_HOOK"], "webvibe_rl.hooks:after_reward_negrl")
        self.assertEqual(paired["WVRL_POST_ADVANTAGE_HOOK"], "webvibe_rl.hooks:after_advantage_negrl")
        self.assertEqual(paired["WVRL_DETACHED_ORACLE"], "false")
        self.assertEqual(paired["WVRL_SCALE_REWARDS"], "true")
        self.assertEqual(paired["WVRL_NEGRL_PAIRED"], "1")
        self.assertEqual(paired["WVRL_SDPO"], "0")
        self.assertEqual(environment(get("negrl-neg"))["WVRL_NEGRL_PAIRED"], "0")
        self.assertNotIn("WVRL_NEGRL_PAIRED", environment(get("e1")))

    def test_region_modes(self):
        self.assertEqual(environment(get("e1"))["WVRL_VISUAL_REGION"], "0")
        e11 = environment(get("e1-1"))
        self.assertEqual(e11["WVRL_VISUAL_REGION"], "1")
        self.assertEqual(e11["WVRL_BLAME"], "0")
        self.assertEqual(e11["WVRL_POST_REWARD_HOOK"], "none")
        self.assertEqual(e11["WVRL_DETACHED_ORACLE"], "false")
        e12 = environment(get("e1-2"))
        self.assertEqual(e12["WVRL_VISUAL_REGION"], "1")
        self.assertEqual(e12["WVRL_BLAME"], "1")
        self.assertEqual(e12["WVRL_CREDIT_NORMALIZE"], "0")
        self.assertEqual(e12["WVRL_POST_REWARD_HOOK"], "webvibe_rl.hooks:after_reward_blame")
        self.assertEqual(e12["WVRL_POST_ADVANTAGE_HOOK"], "webvibe_rl.hooks:after_advantage")
        self.assertEqual(e12["WVRL_DETACHED_ORACLE"], "false")
        self.assertEqual(environment(get("e3"))["WVRL_CREDIT_NORMALIZE"], "1")
        self.assertEqual(environment(get("e1"))["WVRL_SDPO"], "0")
        e13 = environment(get("e1-3"))
        self.assertEqual(e13["WVRL_SDPO"], "1")
        self.assertEqual(e13["WVRL_BLAME"], "1")
        self.assertEqual(e13["WVRL_VISUAL_REGION"], "0")
        self.assertEqual(e13["WVRL_POST_REWARD_HOOK"], "webvibe_rl.hooks:after_reward_sdpo")
        self.assertEqual(e13["WVRL_POST_ADVANTAGE_HOOK"], "none")
        self.assertEqual(e13["WVRL_DETACHED_ORACLE"], "false")
        self.assertEqual(e13["WVRL_CREDIT_NORMALIZE"], "1")
        self.assertEqual(e13["WVRL_SDPO_SYNC_COLLECTIVES"], "1")
        self.assertNotIn("WVRL_SDPO_COEF", e13)
        self.assertNotIn("WVRL_SDPO_IMAGES", e13)
        e14 = environment(get("e1-4"))
        self.assertEqual(e14["WVRL_SDPO"], "1")
        self.assertEqual(e14["WVRL_POST_REWARD_HOOK"], "webvibe_rl.hooks:after_reward_sdpo")
        self.assertEqual(e14["WVRL_POST_ADVANTAGE_HOOK"], "none")
        self.assertNotIn("WVRL_SDPO_COEF", e14)
        self.assertEqual(e14["WVRL_SDPO_MAX_TOKENS"], "0")
        self.assertNotIn("WVRL_SDPO_FAIL_ONLY", e14)
        self.assertNotIn("WVRL_SDPO_FOCUS", e14)
        self.assertEqual(e14["WVRL_SDPO_TRACE"], "1")
        self.assertEqual(e14["WVRL_SDPO_IMAGES"], "0")
        self.assertEqual(e14["WVRL_SDPO_SHOTS"], "1")
        self.assertEqual(e14["WVRL_SDPO_RHO"], "0.5")
        self.assertEqual(e14["WVRL_SDPO_IS_CLIP"], "2")
        self.assertEqual(e14["WVRL_SDPO_MAX_LEN"], "65536")
        self.assertEqual(e14["WVRL_SDPO_CHARS"], "0")
        self.assertEqual(e14["WVRL_BLAME_IOU"], "1")
        self.assertNotIn("WVRL_SDPO_CHARS", e13)
        self.assertNotIn("WVRL_SDPO_SHOTS", e13)

    def test_e1_score_ignores_the_region_env(self):
        # A shell that exported the e1-1 flag must not change a direct e1 score.
        self.assertIs(inspect.signature(reward.score).parameters["regions"].default, False)
        self.assertIs(inspect.signature(reward.score).parameters["trace"].default, False)
        os.environ["WVRL_VISUAL_REGION"] = "1"
        os.environ["WVRL_BLAME"] = "1"
        try:
            with patch("webvibe_rl.replay.run", return_value={
                "gate": False, "gate_reasons": ["blank"], "steps": [], "console_errors": [],
            }) as run:
                out = reward.score("<html></html>", {"steps": []}, Path("."), Path("."))
        finally:
            os.environ.pop("WVRL_VISUAL_REGION", None)
            os.environ.pop("WVRL_BLAME", None)
        self.assertFalse(run.call_args.kwargs["regions"])
        self.assertFalse(run.call_args.kwargs["trace"])
        self.assertNotIn("V_page", out)
        self.assertNotIn("regions", out)

    def test_page_visual_is_unchanged_when_regions_are_off(self):
        contract = {
            "s0": {"hash": "#/", "shot": "teacher/s0.jpg"},
            "steps": [_step("s1", [{"kind": "count", "titles": ["One"]}], "#/")],
        }
        res = {
            "s0": {"shot": "/tmp/s0.jpg"},
            "steps": [{"id": "s1", "passed": True, "shot": "/tmp/s1.jpg", "region": [0, 0, 100, 100]}],
        }
        page = {"score": 0.42, "lvs": 0.42, "ocr": 0.4, "dino": 0.44}
        with patch("webvibe_rl.metric_visual.score_pairs", return_value=[page]) as scored:
            out = reward._reached_pages(contract, Path("/tmp/contract"), res, with_regions=False)
        pairs = scored.call_args.args[0]
        self.assertEqual(pairs, [("/tmp/contract/teacher/s0.jpg", "/tmp/s0.jpg")])
        self.assertEqual(out["V"], 0.42)
        self.assertNotIn("regions", out)


class Selection(unittest.TestCase):
    def _rows(self):
        # Two groups. The second is already solved and must not be repaired.
        # Group mean of a is 0.3625, so 0.2 and 0.3 qualify; the scorer
        # failure is lower but must be skipped. Group b is tied, so neither
        # row is below the mean.
        return [
            select.Row(0, "a", 0.2),
            select.Row(1, "a", 0.3),
            select.Row(2, "a", 0.9),
            select.Row(3, "a", 0.05, scorer_error=True),
            select.Row(4, "b", 0.8),
            select.Row(5, "b", 0.8),
        ]

    def test_targets_are_the_lowest_measured_rows(self):
        picked = select.repair_targets(self._rows(), max_per_group=2)
        self.assertEqual([row.index for row in picked], [0, 1])

    def test_acceptance_needs_both_thresholds(self):
        mean = 0.4
        self.assertTrue(select.accepted(0.2, 0.4, mean, 0.1))
        self.assertFalse(select.accepted(0.2, 0.29, mean, 0.1))
        self.assertFalse(select.accepted(0.2, 0.35, mean, 0.1))

    def test_one_oracle_and_it_is_the_best_repair(self):
        trials = [
            select.Trial("a", 0, 0.2, 0.5, 0.4, "mid"),
            select.Trial("a", 1, 0.4, 0.95, 0.4, "best"),
            select.Trial("a", 2, 0.1, 0.15, 0.4, "still-bad"),
            select.Trial("b", 4, 0.2, 0.9, 0.5, "other"),
        ]
        chosen = select.choose_oracles(trials, delta=0.1)
        self.assertEqual(set(chosen), {"a", "b"})
        self.assertEqual(chosen["a"].text, "best")
        self.assertEqual(chosen["b"].source, 4)


class Credit(unittest.TestCase):
    def test_diff_marks_only_the_edited_line(self):
        source = "alpha\nbeta\ngamma"
        repaired = "alpha\nBETA\ngamma"
        self.assertEqual(credit.diff_responsibility(source, repaired), {1: 1.0})

    def test_insertion_owns_the_line_above(self):
        pieces = credit.hunks("alpha\ngamma", "alpha\nbeta\ngamma")
        self.assertEqual(pieces[0][0], {0})
        self.assertIn("beta", pieces[0][1])
        self.assertIn("gamma", pieces[0][1])

    def test_hunk_gain_scales_and_ignores_a_useless_edit(self):
        owned = credit.hunk_responsibility([({1}, 0.2), ({3, 4}, 0.4), ({8}, -0.1)])
        self.assertEqual(owned[1], 0.5)
        self.assertEqual(owned[3], 1.0)
        self.assertNotIn(8, owned)
        self.assertEqual(credit.hunk_responsibility([({1}, -0.2)]), {})

    def test_weights_keep_mean_one(self):
        weights = credit.normalize_weights([0, 1, 0, 1], alpha=5)
        self.assertAlmostEqual(sum(weights) / len(weights), 1.0)
        self.assertGreater(weights[1], weights[0])

    def test_roundtrip_spec(self):
        spec = credit.encode_responsibility({2: 1.0, 0: 0.5})
        self.assertEqual(credit.decode_responsibility(spec)[0], 0.5)
        self.assertEqual(credit.decode_responsibility(""), {})

    def test_raw_weights_are_not_renormalized(self):
        self.assertEqual(credit.raw_weights([0, 1, 0.5], alpha=3), [1.0, 3.0, 2.0])


def _step(sid, expect, hash_="#/"):
    return {"id": sid, "expect": expect, "state": {"hash": hash_, "heading": ""}, "shot": f"teacher/{sid}.jpg"}


class Region(unittest.TestCase):
    def test_only_in_page_steps_get_a_region(self):
        fp = {"text": "Add", "x": 0.5, "vy": 0.5, "w": 10, "h": 10}
        contract = {"s0": {"hash": "#/"}, "steps": [
            _step("s1", [{"kind": "page", "hash": "#/a"}, {"kind": "visible", "target": fp}], "#/a"),
            _step("s2", [{"kind": "count", "titles": ["One", "Two"]}], "#/a"),
            _step("s3", [{"kind": "value", "target": fp, "value": "x"}], "#/a"),
            _step("s4", [{"kind": "page", "hash": "#/"}, {"kind": "visible", "target": fp}], "#/"),
            _step("s5", [{"kind": "count", "titles": []}], "#/"),
            _step("s6", [{"kind": "text_visible", "text": "Saved"}], "#/b"),
        ]}
        # s1 and s6 are first visits of a page, s4 is a route step back home,
        # s5 has nothing to point at.
        self.assertEqual(region.region_states(contract), [2, 3])

    def test_union_clips_to_the_viewport(self):
        self.assertEqual(region.union([[10, 10, 100, 60], [50, 40, 200, 90]]), [10, 10, 200, 90])
        self.assertIsNone(region.union([[0, 2000, 100, 2100]]))
        self.assertIsNone(region.union([[0, 0, 10, 10]]))
        self.assertEqual(region.union([[1900, 1000, 2100, 1200]], 1920, 1080), None)

    def test_finalize_grows_small_boxes_and_stays_inside(self):
        box = region.finalize([1900, 1060, 1910, 1075])
        self.assertEqual(box[2], 1920)
        self.assertEqual(box[3], 1080)
        self.assertEqual(box[2] - box[0], region.MIN_SIDE)
        self.assertEqual(box[3] - box[1], region.MIN_SIDE)
        big = region.finalize([100, 100, 900, 700])
        self.assertEqual(big, [84, 84, 916, 716])


HTML = """<!doctype html><html><body><script type="text/babel">
function ProductCard({ item, onAdd }) {
  return (
    <div className="card">
      <h3>{item.name}</h3>
      <button onClick={() => onAdd(item.id)}>Add</button>
    </div>
  );
}
const addToCart = (id) => {
  setCart((prev) => [...prev, id]);
};
function App() {
  const [tab, setTab] = React.useState('all');
  return (
    <main>
      <button onClick={() => setTab('sale')}>Sale</button>
      <button onClick={() => setTab('new')}>New</button>
      <ProductCard item={x} onAdd={addToCart} />
    </main>
  );
}
</script></body></html>"""


class Blame(unittest.TestCase):
    def test_declarations_cover_their_body(self):
        source = blame.Source(HTML)
        lines = HTML.splitlines()
        card = source.block("ProductCard")
        self.assertIn("function ProductCard", lines[card[0]])
        self.assertIn("}", lines[card[-1]])
        add = source.block("addToCart")
        self.assertEqual(len(add), 3)

    def test_anonymous_handler_picks_the_matching_attribute(self):
        source = blame.Source(HTML)
        got = source.attribute("onClick", "() => setTab('new')")
        self.assertEqual(len(got), 1)
        self.assertIn("'new'", HTML.splitlines()[got[0]])

    def test_failed_step_blames_handler_callee_and_owner(self):
        response = "Here is the page.\n```html\n" + HTML + "\n```"
        result = {"gate": 1, "regions": [], "steps": [
            {"id": "s1", "passed": True, "trace": {}},
            {"id": "s2", "passed": False, "trace": {
                "handler": {"event": "onClick", "name": "", "src": "() => onAdd(item.id)", "owners": ["ProductCard"]},
                "owners": [],
            }},
        ]}
        owned = blame.responsibility(response, HTML, result)
        lines = response.splitlines()
        handler_lines = [i for i, v in owned.items() if v == blame.HANDLER]
        self.assertTrue(any("onAdd(item.id)" in lines[i] for i in handler_lines))
        self.assertTrue(any("function ProductCard" in lines[i] for i in owned))
        self.assertFalse(any("setTab('sale')" in lines[i] for i in owned))

    def test_named_handler_pulls_its_declaration(self):
        result = {"gate": 1, "regions": [{"id": "s1", "reached": True, "score": 0.3}], "steps": [
            {"id": "s1", "passed": True, "trace": {
                "handler": {"event": "onClick", "name": "addToCart", "src": "", "owners": []}, "owners": []}},
        ]}
        owned = blame.responsibility(HTML, HTML, result)
        lines = HTML.splitlines()
        self.assertTrue(any("setCart" in lines[i] for i in owned))

    def test_nothing_without_a_gate(self):
        self.assertEqual(blame.responsibility(HTML, HTML, {"gate": 0, "steps": []}), {})


class Distill(unittest.TestCase):
    def test_turn_is_inserted_before_the_assistant_header(self):
        prompt = [1, 2, 8, 9, 9]
        built = sdpo.build_prefix(prompt, [9, 9], [7, 7])
        self.assertEqual(built, ([1, 2, 8, 7, 7, 9, 9], 3))
        self.assertIsNone(sdpo.build_prefix(prompt, [4, 5], [7]))
        self.assertEqual(sdpo.rfind_suffix([9, 9, 1, 9, 9], [9, 9]), 3)

    def test_report_shows_expected_and_observed_changes(self):
        contract = {
            "s0": {"text": "Home\nHello"},
            "steps": [{"id": "s1", "intent": "Add one", "state": {"text": "Home\nHello\nQty 2"}}],
        }
        result = {
            "gate": True,
            "steps": [{
                "id": "s1", "intent": "Add one", "passed": False,
                "failures": ["shows 1, expected 2"],
                "state": {"text": "Home\nHello\nQty 1"},
            }],
            "s0": {"text": "Home\nHello"},
        }
        text = sdpo.render(contract, result, [{"id": "s1", "reached": False, "skip": "no teacher regions"}])
        self.assertIn("Qty 2", text)
        self.assertIn("Qty 1", text)
        self.assertIn("shows 1, expected 2", text)
        self.assertIn("no teacher regions", text)

    def test_trace_clip_is_optional(self):
        steps, teacher_steps = [], []
        for index in range(40):
            steps.append({
                "id": f"s{index}", "intent": "x" * 200, "passed": False,
                "failures": ["f" * 200, "g" * 200],
                "runtime_errors": ["e" * 200],
                "state": {"text": f"line {index}"},
            })
            teacher_steps.append({"id": f"s{index}", "state": {"text": f"ref {index}"}})
        contract = {"s0": {"text": "Home"}, "steps": teacher_steps}
        result = {"gate": True, "steps": steps, "s0": {"text": "Home"}}
        os.environ["WVRL_SDPO_CHARS"] = "0"
        try:
            full = sdpo.render(contract, result, [])
        finally:
            os.environ.pop("WVRL_SDPO_CHARS", None)
        clipped = sdpo.render(contract, result, [])
        self.assertGreater(len(full), 8000)
        self.assertIn("Step 40", full)
        self.assertEqual(len(clipped), 8000 + len("\n…"))
        self.assertNotIn("Step 40", clipped)

    def test_score_keeps_the_page_reward(self):
        contract = {
            "s0": {"hash": "#/", "heading": "Home", "shot": "teacher/s0.jpg", "text": "Home"},
            "steps": [{
                "id": "s1", "intent": "Add one", "shot": "teacher/s1.jpg",
                "state": {"hash": "#/", "heading": "Home", "text": "Home\nQty 2"},
                "expect": [{"kind": "number", "target": {"text": "2"}}],
            }],
        }
        replayed = {
            "gate": True, "gate_reasons": [], "console_errors": [], "seconds": 0.1,
            "s0": {"shot": "/tmp/s0.jpg", "text": "Home"},
            "steps": [{
                "id": "s1", "passed": False, "intent": "Add one", "failures": ["expected 2"],
                "shot": "/tmp/s1.jpg", "state": {"text": "Home\nQty 1"}, "trace": {},
            }],
        }
        page = {"score": 0.42, "lvs": 0.42, "ocr": 0.4, "dino": 0.44}
        with patch("webvibe_rl.replay.run", return_value=replayed) as run, \
                patch("webvibe_rl.reward.state_similarity", return_value={"sim": 0.2, "image": 0.2, "text": 0.2}), \
                patch("webvibe_rl.metric_visual.score_pairs", return_value=[page]):
            out = reward.score("<html></html>", contract, Path("/tmp/contract"), Path("."), sdpo=True)
        self.assertTrue(run.call_args.kwargs["regions"])
        self.assertTrue(run.call_args.kwargs["trace"])
        self.assertEqual(out["V"], 0.42)
        self.assertNotIn("V_page", out)
        self.assertIn("Qty 2", out["sdpo"]["report"])
        self.assertIn("Qty 1", out["sdpo"]["report"])
        self.assertEqual(out["sdpo"]["images"], [])

    def test_hook_keeps_the_trace_on_the_batch(self):
        import json

        class Batch:
            def __len__(self):
                return 1

        batch = Batch()
        batch.non_tensor_batch = {}
        payload = json.dumps({"report": "step failed", "images": ["/tmp/one.jpg"]})
        returned, reward_tensor, metrics = after_reward_sdpo(
            None, batch, "reward", {"sdpo": [payload], "credit": ["4:1.0000"]},
        )
        self.assertIs(returned, batch)
        self.assertEqual(reward_tensor, "reward")
        self.assertEqual(batch.non_tensor_batch["wv_sdpo"][0], "step failed")
        self.assertIn("/tmp/one.jpg", batch.non_tensor_batch["wv_sdpo_images"][0])
        self.assertEqual(batch.non_tensor_batch["wv_credit"][0], "4:1.0000")
        self.assertEqual(metrics["wv/sdpo_rows"], 1.0)

    def test_chunked_kl_matches_the_full_distribution(self):
        try:
            import torch
            from torch import nn
        except ImportError:
            self.skipTest("torch is not installed")
        torch.manual_seed(0)
        layer = nn.Linear(8, 11)
        student = torch.randn(1, 5, 8, requires_grad=True)
        teacher = torch.randn(5, 8)
        mask = torch.tensor([[1, 1, 1, 1, 0]])
        resp = torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0]])

        def linear(hidden):
            return layer(hidden)

        loss, metrics = sdpo.chunked_kl(linear, student, [teacher[:4]], resp, mask, 1.0, 2, 3.0)
        with torch.no_grad():
            full_teacher = torch.log_softmax(layer(teacher[:4]), dim=-1)
        full_student = torch.log_softmax(layer(student[0, :4]), dim=-1)
        kl = (full_student.exp() * (full_student - full_teacher)).sum(-1)
        weight = torch.tensor([1.0, 3.0, 1.0, 3.0])
        expected = (weight * kl).sum() / weight.sum()
        self.assertAlmostEqual(float(loss.detach()), float(expected.detach()), places=4)
        self.assertGreater(metrics["kl_blamed"], 0.0)
        loss.backward()
        self.assertIsNotNone(student.grad)
        self.assertGreater(float(student.grad.abs().sum()), 0.0)

    def test_chunked_log_probs_pads_collective_calls(self):
        try:
            import torch
            from torch import nn
        except ImportError:
            self.skipTest("torch is not installed")
        torch.manual_seed(1)
        layer = nn.Linear(8, 11)
        hidden = torch.randn(1, 4, 8, requires_grad=True)
        labels = torch.tensor([[1, 2, 0, 0]])
        mask = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
        calls = []

        def linear(values):
            calls.append(values.shape[0])
            return layer(values)

        def label_chunk(linear_fn, values, token_ids, _temperature):
            return torch.log_softmax(linear_fn(values), dim=-1).gather(
                -1, token_ids.long().view(-1, 1),
            )[:, 0]

        with (
            patch.object(sdpo, "_sync_call_budget", return_value=3),
            patch.object(sdpo, "_label_chunk", label_chunk),
        ):
            log_probs = sdpo.chunked_log_probs(linear, hidden, labels, 1.0, 2, mask)
        log_probs.sum().backward()

        # One real chunk plus two zero-weight chunks. Checkpoint recomputes
        # every LM-head call during backward.
        self.assertEqual(calls, [2, 2, 2, 2, 2, 2])
        self.assertIsNotNone(hidden.grad)

    def test_chunked_kl_pads_a_rank_without_teachers(self):
        try:
            import torch
            from torch import nn
        except ImportError:
            self.skipTest("torch is not installed")
        torch.manual_seed(2)
        layer = nn.Linear(8, 11)
        student = torch.randn(1, 3, 8, requires_grad=True)
        mask = torch.tensor([[1.0, 1.0, 0.0]])
        resp = torch.zeros_like(mask)
        calls = []

        def linear(values):
            calls.append(values.shape[0])
            return layer(values)

        with patch.object(sdpo, "_sync_call_budget", return_value=2):
            loss, metrics = sdpo.chunked_kl(
                linear, student, [None], resp, mask, 1.0, 2, 3.0,
            )
        self.assertIsNotNone(loss)
        self.assertEqual(float(loss.detach()), 0.0)
        self.assertEqual(metrics["rows"], 0.0)
        loss.backward()

        # Each padded KL chunk invokes LM head once for the student and once
        # for the detached teacher. Backward recomputes both chunks.
        self.assertEqual(calls, [2, 2, 2, 2, 2, 2, 2, 2])

    def test_failed_steps_drops_passed_blocks(self):
        report = "\n\n".join([
            "Privileged interaction trace. The student did not see this.\nFor each step.",
            "Step 1: Open (passed)\nexpected added: A",
            "Step 2: Buy (failed)\nfailure: nope",
            "Transition images follow, one per step.\nImage: Buy",
        ])
        kept = sdpo.failed_steps(report)
        self.assertIn("Step 2: Buy (failed)", kept)
        self.assertNotIn("Step 1", kept)
        self.assertIn("Transition images follow", kept)
        self.assertEqual(sdpo.failed_steps("The student's page did not render.\n- blank"),
                         "The student's page did not render.\n- blank")
        passed_only = "Privileged interaction trace.\n\nStep 1: Open (passed)\nok"
        self.assertEqual(sdpo.failed_steps(passed_only), "")

    def test_focus_responsibility_keeps_a_window(self):
        values = sdpo.focus_responsibility([0, 0, 1, 1, 2, 3], {1: 1.0}, 1)
        self.assertEqual(values, [1e-3, 1e-3, 1.0, 1.0, 1e-3, 0.0])

    def test_runtime_blame_uses_the_quoted_source_line(self):
        text = "\n".join(["padding"] * 10 + ['    <Card className="p-5 ring-1 "+a.ring}>'])
        report = "\n".join([
            "The student's page did not render.",
            "- the page renders blank or almost empty (0 visible characters)",
            "- first runtime error: /Inline Babel script: Unexpected token (103:33)",
            "",
            "  101 |   const a=ACCENT[k.accent];",
            '> 103 |     <Card className="p-5 ring-1 "+a.ring}>',
            "      |                                  ^",
        ])
        self.assertEqual(sdpo.runtime_blame(text, report), {10: 1.0})

    def test_runtime_blame_credits_the_named_component(self):
        text = "function Stat(k) {\n  return k.bg;\n}\nfunction Other(){return 1}\n"
        report = "\n".join([
            "The student's page did not render.",
            "- first runtime error: TypeError: Cannot read properties of undefined (reading 'bg')",
            "    at Stat (<anonymous>:305:18)",
            "    at of (http://127.0.0.1:1/resources/vendor/react-dom.production.min.js:109:301)",
        ])
        owned = sdpo.runtime_blame(text, report)
        self.assertIn(0, owned)
        self.assertNotIn(3, owned)
        self.assertLessEqual(len(owned), 3)

    def test_runtime_blame_skips_traces_blanks_and_ambiguous_snippets(self):
        text = "function Stat(){return 1}\nSAME LINE\nSAME LINE\n"
        self.assertEqual(sdpo.runtime_blame(text, "Privileged interaction trace.\n\nStep 1: Open (failed)"), {})
        self.assertEqual(sdpo.runtime_blame(text, "The student's page did not render.\n- blank"), {})
        self.assertEqual(sdpo.runtime_blame(text, "> 4 | SAME LINE"), {})

    def test_focused_distill_skips_a_gate_failure_with_no_line(self):
        report = "The student's page did not render.\n- the page renders blank or almost empty (0 visible characters)"
        self.assertFalse(sdpo.row_is_distilled(report, "function App(){return null}", "", fail_only=True, focus=True))
        self.assertTrue(sdpo.row_is_distilled(report, "function App(){return null}", "", fail_only=True, focus=False))
        traced = "Privileged interaction trace.\n\nStep 1: Open (passed)"
        self.assertFalse(sdpo.row_is_distilled(traced, "code", "", fail_only=True, focus=True))
        self.assertTrue(sdpo.row_is_distilled(
            "Privileged interaction trace.\n\nStep 1: Open (failed)\nfailure: nope",
            "code", "3:1.0000", fail_only=True, focus=True,
        ))

    def test_chunked_kl_focus_ignores_unblamed_tokens(self):
        try:
            import torch
            from torch import nn
        except ImportError:
            self.skipTest("torch is not installed")
        torch.manual_seed(0)
        layer = nn.Linear(8, 11)
        student = torch.randn(1, 5, 8, requires_grad=True)
        teacher = torch.randn(5, 8)
        mask = torch.tensor([[1, 1, 1, 1, 0]])
        resp = torch.tensor([[0.0, 1.0, 1e-3, 1.0, 0.0]])

        def linear(hidden):
            return layer(hidden)

        loss, metrics = sdpo.chunked_kl(
            linear, student, [teacher[:4]], resp, mask, 1.0, 2, 3.0, focus=True,
        )
        with torch.no_grad():
            full_teacher = torch.log_softmax(layer(teacher[:4]), dim=-1)
        full_student = torch.log_softmax(layer(student[0, :4]), dim=-1)
        kl = (full_student.exp() * (full_student - full_teacher)).sum(-1)
        weight = torch.tensor([3.0, 1.0 + 2.0 * 1e-3, 3.0])
        expected = (weight * kl[[1, 2, 3]]).sum() / weight.sum()
        self.assertAlmostEqual(float(loss.detach()), float(expected.detach()), places=4)
        self.assertAlmostEqual(metrics["kept"], 0.75, places=4)
        self.assertIsNotNone(metrics["row_kl"][0])
        loss.backward()
        self.assertEqual(float(student.grad[0, 0].abs().sum()), 0.0)
        self.assertGreater(float(student.grad[0, 1].abs().sum()), 0.0)

    def test_src_plugin_and_iou(self):
        from webvibe_rl import srcmap

        html = '<script src="resources/vendor/babel.min.js"></script>\n<script type="text/babel">\n</script>'
        out = srcmap.inject(html)
        self.assertIn('babel.min.js"></script>\n<script>Babel.registerPlugin(\'wvrl-src\'', out)
        self.assertIn('data-plugins="wvrl-src" type="text/babel"', out)
        self.assertEqual(srcmap.inject(out), out)
        self.assertEqual(srcmap.iou([0, 0, 2, 2], [0, 0, 2, 2]), 1.0)
        self.assertEqual(srcmap.iou([0, 0, 1, 1], [2, 2, 3, 3]), 0.0)
        owned = srcmap.responsibility({
            "regions": [{"id": "s1", "reached": True, "score": 0.2}],
            "steps": [{
                "id": "s1", "passed": True, "region": [0, 0, 10, 10],
                "src": [{"src": "4-4", "x0": 0, "y0": 0, "x1": 10, "y1": 10}],
            }],
        })
        self.assertEqual(owned, {3: 1.0})

    def test_aligned_shots_follow_reference_order(self):
        pages = sdpo.reference_pages(Path("/tmp/site_028228"))
        self.assertEqual(pages[0], "home")
        self.assertNotIn("contact", pages)
        os.environ["WVRL_SDPO_SHOTS"] = "1"
        try:
            failed = sdpo.payload({}, Path("/tmp/site_028228"), {"gate": False, "gate_reasons": ["blank"], "steps": []})
        finally:
            os.environ.pop("WVRL_SDPO_SHOTS", None)
        self.assertEqual(failed["images"], [])
        self.assertIn("did not render", failed["report"])
        self.assertNotIn("Transition images", failed["report"])

    def test_rho_gives_named_tokens_half_the_row(self):
        try:
            import torch
            from torch import nn
        except ImportError:
            self.skipTest("torch is not installed")
        torch.manual_seed(0)
        layer = nn.Linear(4, 3)
        student = torch.randn(1, 4, 4, requires_grad=True)
        teacher = torch.randn(4, 4)
        mask = torch.ones(1, 4)
        resp = torch.tensor([[1.0, 0.0, 0.0, 0.0]])

        def linear(hidden):
            return layer(hidden)

        os.environ["WVRL_SDPO_RHO"] = "0.5"
        try:
            loss, _metrics = sdpo.chunked_kl(linear, student, [teacher], resp, mask, 1.0, 8, 3.0)
        finally:
            os.environ.pop("WVRL_SDPO_RHO", None)
        with torch.no_grad():
            full_teacher = torch.log_softmax(layer(teacher), dim=-1)
        full_student = torch.log_softmax(layer(student[0]), dim=-1)
        kl = (full_student.exp() * (full_student - full_teacher)).sum(-1)
        expected = 0.5 * kl[0] + 0.5 * kl.mean()
        self.assertAlmostEqual(float(loss.detach()), float(expected.detach()), places=4)


if __name__ == "__main__":
    unittest.main()
