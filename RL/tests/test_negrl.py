"""NegRL loop detection, synthesis, token weights and the two hooks. No GPU."""
from __future__ import annotations

import json
import os
import random
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from webvibe_rl import negrl

TOKEN = re.compile(r"\n|[ \t]+|\w+|[^\w\s]")


def tokenize(text: str):
    """Word-level stand-in for the HF tokenizer: ids are stable per piece."""
    ids, offsets = [], []
    for match in TOKEN.finditer(text):
        ids.append(_VOCAB.setdefault(match.group(), len(_VOCAB) + 10))
        offsets.append((match.start(), match.end()))
    return ids, offsets


_VOCAB: dict[str, int] = {}


def _decode(ids):
    reverse = {value: key for key, value in _VOCAB.items()}
    return "".join(reverse[i] for i in ids)


GOLD = """<!DOCTYPE html>
<html lang="en">
<head>
<style>
  :root{
    --paper:#f4eee1;
  }
  .lift{transition:transform .35s ease;}
  .lift:hover{transform:translateY(-4px);}
  .stagger.is-in>*:nth-child(1){transition-delay:.04s}
  .stagger.is-in>*:nth-child(2){transition-delay:.10s}
  .stagger.is-in>*:nth-child(3){transition-delay:.16s}
  .photo-frame{position:relative;overflow:hidden;}
</style>
</head>
<body>
<script type="text/babel">
const ITEMS = [
  { id: 1, title: "Atlas", tag: "maps" },
  { id: 2, title: "Bridge", tag: "civil" },
];
const [tab, setTab] = React.useState("all");
const [open, setOpen] = React.useState(false);
const [count, setCount] = React.useState(0);
const [page1, setPage1] = React.useState(1);
function App() {
  return <main>{tab}</main>;
}
</script>
</body>
</html>"""


class Detector(unittest.TestCase):
    def test_skeleton_masks_numbers_and_strings(self):
        self.assertEqual(negrl.skeleton('  { id: 7, title: "Foo" },'), '{ id: #, title: "" },')

    def test_period_two_verbatim_loop(self):
        head = "<style>\n  body{margin:0}\n"
        loop = "  .imgwrap.plain img{filter:none}\n  .imgwrap.plain::after{display:none}\n" * 20
        found = negrl.find_loop(head + loop + "  .imgwrap.pl")
        self.assertIsNotNone(found)
        self.assertEqual(found.period, 2)
        self.assertTrue(found.verbatim)
        self.assertEqual(found.copies, 20)

    def test_counter_block_loop(self):
        block = ''.join(
            f'  const [savedErr{i},setSavedErr{i}] = useState("");\n'
            f'  const [savedQty{i},setSavedQty{i}] = useState(1);\n'
            f'  const [savedOpen{i},setSavedOpen{i}] = useState(false);\n'
            for i in range(100, 130)
        )
        found = negrl.find_loop("function App(){\n" + block)
        self.assertEqual(found.period, 3)
        self.assertFalse(found.verbatim)

    def test_real_page_is_not_a_loop(self):
        self.assertIsNone(negrl.find_loop(GOLD))

    def test_harvest_weights(self):
        text = "a{x:1}\n" + "  .b{y:2}\n" * 40
        loop = negrl.find_loop(text)
        cut, spans = negrl.harvest_spans(text, loop, keep=30)
        self.assertEqual(len(spans), 30)
        self.assertEqual([w for *_, w in spans[:2]], [0, 1])
        self.assertEqual(cut, spans[-1][1])
        counter = "".join(f"  .h-{i}{{z:{i}}}\n" for i in range(40))
        loop = negrl.find_loop(counter)
        _, spans = negrl.harvest_spans(counter, loop, keep=30)
        weights = [w for *_, w in spans]
        self.assertEqual(weights.index(1), negrl.COUNTER_LIMIT - 1)

    def test_assemble_harvest_marks_the_junction(self):
        text = "```html\n<style>\n  body{margin:0}\n" + "  .b{y:2}\n" * 40 + "  .b{"
        row, loop = negrl.assemble_harvest(tokenize, text, keep=10)
        self.assertTrue(loop.verbatim)
        self.assertEqual(row.weight[row.junction], negrl.JUNCTION)
        self.assertTrue(all(w == 0 for w in row.weight[:row.junction]))
        self.assertNotIn("  .b{y:2}\n" * 11, _decode(row.response_ids))


class Synthesis(unittest.TestCase):
    def test_units_and_series(self):
        found = negrl.units(GOLD)
        regions = {u.region for u in found}
        self.assertEqual(regions, {"style", "script"})
        lines = GOLD.split("\n")
        runs = negrl.series(lines, found)
        stagger = [r for r in runs if "nth-child" in lines[r[0]]]
        self.assertEqual(len(stagger), 1)
        self.assertEqual(stagger[0][1] - stagger[0][0], 2)

    def test_counter_steps_follow_the_moving_integers(self):
        a = "  .stagger.is-in>*:nth-child(2){transition-delay:.10s}"
        b = "  .stagger.is-in>*:nth-child(3){transition-delay:.16s}"
        steps = negrl.counter_steps(a, b)
        self.assertEqual(steps, {0: 1, 1: 6})
        self.assertEqual(negrl.bump(b, steps, 2), "  .stagger.is-in>*:nth-child(5){transition-delay:.28s}")

    def _row(self, template, contains=""):
        for seed in range(50):
            item = negrl.synthesize(GOLD, template, random.Random(seed))
            if item is None or contains not in item.loop:
                continue
            row = negrl.assemble_synthetic(tokenize, GOLD, item)
            if row is not None:
                return item, row
        self.fail(f"no {template} row")

    def test_verbatim_pair_shares_the_prefix(self):
        item, row = self._row("verbatim")
        content = f"```html\n{GOLD}\n```\n"
        gold_ids, _ = tokenize(content)
        j = row.junction
        self.assertEqual(row.response_ids[:j], gold_ids[:j])
        self.assertNotEqual(row.response_ids[j], gold_ids[j])
        self.assertEqual(row.positive_ids, gold_ids[:len(row.positive_ids)])
        self.assertTrue(all(w == 0 for w in row.weight[:j]))
        self.assertEqual(row.weight[j], negrl.JUNCTION)
        self.assertTrue(all(w == 0 for w in row.positive_weight[:j]))
        self.assertEqual(row.positive_weight[j], negrl.JUNCTION)
        self.assertLessEqual(len(row.positive_ids) - j, 48)
        text = _decode(row.response_ids)
        self.assertNotIn("</html>", text)
        self.assertNotIn("<|im_end|>", text)
        self.assertIsNotNone(negrl.find_loop(text, min_copies=5))
        window = _decode(row.positive_ids[j:])
        self.assertLessEqual(window.count("\n"), 1)

    def test_counter_starts_penalizing_at_the_limit(self):
        item, row = self._row("counter", contains="nth-child")
        self.assertFalse(item.junction)
        first = next(k for k, (_, _, w) in enumerate(item.spans) if w)
        self.assertEqual(first + 1 + 3, negrl.COUNTER_LIMIT)
        self.assertEqual(row.weight[row.junction], 0)
        self.assertIn("nth-child(13)", item.loop)

    def test_period2_and_block(self):
        for template in ("period2", "block"):
            item, row = self._row(template)
            self.assertGreater(sum(1 for w in row.weight if w), 0)
            self.assertIsNotNone(negrl.find_loop(_decode(row.response_ids), min_copies=5))

    def test_cut_sits_after_a_whole_line(self):
        item, _ = self._row("verbatim")
        content = f"```html\n{GOLD}\n```\n"
        self.assertEqual(content[item.cut - 1], "\n")


class Advantage(unittest.TestCase):
    def test_magnitude(self):
        out = negrl.magnitude([0.9, 0.9], [0.5, -0.4, -0.1])
        self.assertAlmostEqual(out["w"], 0.81)
        self.assertAlmostEqual(out["cap"], 0.48)
        self.assertAlmostEqual(out["a"], 0.48)
        low = negrl.magnitude([0.1], [0.5, -2.0])
        self.assertAlmostEqual(low["a"], 0.02)
        floor = negrl.magnitude([0.9], [0.0, 0.0])
        self.assertAlmostEqual(floor["cap"], 0.05)

    def test_gate(self):
        adv = negrl.negative_advantage([0, 1, 2, 1], [0.99, 0.2, 0.9, 0.5], 0.5, 0.3)
        self.assertEqual(adv, [0.0, 0.0, -1.0, -0.5])
        self.assertEqual(negrl.positive_advantage([0, 2, 1], 0.5), [0.0, 1.0, 0.5])


def _verl():
    try:
        import torch  # noqa: F401
        from verl.protocol import DataProto  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


@unittest.skipUnless(_verl(), "torch / verl not importable")
class Hooks(unittest.TestCase):
    P, R = 4, 16

    def _batch(self):
        import numpy as np
        import torch
        from verl.protocol import DataProto

        rows, P, R = 4, self.P, self.R
        prompts = torch.arange(1, P + 1).repeat(rows, 1)
        lengths = [10, 6, 16, 8]
        responses = torch.zeros(rows, R, dtype=torch.long)
        mask = torch.zeros(rows, R, dtype=torch.long)
        for i, n in enumerate(lengths):
            responses[i, :n] = 7
            mask[i, :n] = 1
        position = torch.arange(P + R).repeat(rows, 1)
        batch = DataProto.from_dict(
            tensors={
                "prompts": prompts, "responses": responses, "response_mask": mask,
                "input_ids": torch.cat([prompts, responses], dim=-1),
                "attention_mask": torch.cat([torch.ones(rows, P, dtype=torch.long), mask], dim=-1),
                "position_ids": position,
            },
            non_tensors={
                "uid": np.array(["g0", "g0", "g1", "g1"], dtype=object),
                "ground_truth": np.array([json.dumps({"site_id": "s0"})] * 2
                                         + [json.dumps({"site_id": "s1"})] * 2, dtype=object),
            },
        )
        reward = torch.zeros(rows, R)
        for i, (n, r) in enumerate(zip(lengths, [0.9, 0.1, 0.0, 0.6])):
            reward[i, n - 1] = r
        return batch, reward

    def _trainer(self, world=2):
        return SimpleNamespace(
            tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=99),
            config=SimpleNamespace(data=SimpleNamespace(max_response_length=self.R)),
            actor_rollout_ref_wg=SimpleNamespace(world_size=world),
            global_step=3,
        )

    def _file(self, directory):
        path = Path(directory) / "negatives.jsonl"
        records = [
            {"site_id": "s0", "source": "synthetic", "template": "verbatim", "junction": 4,
             "response_ids": [5, 5, 5, 5, 6, 6, 6, 6, 6, 6], "weight": [0, 0, 0, 0, 2, 1, 1, 1, 1, 1],
             "positive_ids": [5, 5, 5, 5, 8, 8, 8], "positive_weight": [0, 0, 0, 0, 2, 1, 1]},
            {"site_id": "s1", "source": "harvest", "template": "counter", "junction": 3,
             "response_ids": list(range(20, 32)), "weight": [0, 0, 0] + [1] * 9,
             "positive_ids": None, "positive_weight": None},
        ]
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        return path

    def _run(self, paired):
        import torch
        from verl.trainer.core_algos import compute_grpo_outcome_advantage

        from webvibe_rl import hooks

        with tempfile.TemporaryDirectory() as directory:
            os.environ["WVRL_NEGRL_PATH"] = str(self._file(directory))
            os.environ["WVRL_NEGRL_PAIRED"] = "1" if paired else "0"
            if hasattr(hooks._negrl_index, "rows"):
                del hooks._negrl_index.rows
            try:
                batch, reward = self._batch()
                plain, _ = compute_grpo_outcome_advantage(
                    reward, batch.batch["response_mask"], batch.non_tensor_batch["uid"])
                trainer = self._trainer(world=4)
                batch, reward, metrics = hooks.after_reward_negrl(trainer, batch, reward, {})
                adv, _ = compute_grpo_outcome_advantage(
                    reward, batch.batch["response_mask"], batch.non_tensor_batch["uid"],
                    is_oracle_row=batch.non_tensor_batch["is_oracle_row"], oracle_excluded_baseline=True)
                batch.batch["advantages"] = adv
                old = torch.full(batch.batch["responses"].shape, -0.05)
                old[:, 5] = -3.0
                batch.batch["old_log_probs"] = old
                out = hooks.after_advantage_negrl(trainer, batch)
            finally:
                os.environ.pop("WVRL_NEGRL_PATH", None)
                os.environ.pop("WVRL_NEGRL_PAIRED", None)
                if hasattr(hooks._negrl_index, "rows"):
                    del hooks._negrl_index.rows
        return plain, batch, metrics, out

    def test_paired_rows(self):
        import torch

        plain, batch, metrics, out = self._run(paired=True)
        kinds = list(batch.non_tensor_batch["wv_negrl"])
        self.assertEqual(kinds[:4], ["", "", "", ""])
        self.assertEqual(sorted(kinds[4:7]), ["neg", "neg", "pos"])
        self.assertEqual(len(batch) % 4, 0)
        self.assertEqual(metrics["wv/negrl_groups"], 2.0)
        self.assertEqual(metrics["wv/negrl_positive_rows"], 1.0)
        self.assertAlmostEqual(metrics["wv/onpolicy_clip_ratio"], 0.25)
        adv = batch.batch["advantages"]
        mask = batch.batch["response_mask"]
        self.assertTrue(torch.allclose(adv[:4], plain))
        neg = kinds.index("neg")
        sid = json.loads(batch.non_tensor_batch["ground_truth"][neg])["site_id"]
        weight = list(batch.non_tensor_batch["wv_negrl_weight"][neg])
        row = adv[neg]
        for t in range(self.R):
            active = t < len(weight) and weight[t] > 0 and t != 5
            self.assertEqual(bool(row[t] != 0), active, (sid, t))
            if active:
                self.assertLess(float(row[t]), 0.0)
        self.assertTrue(torch.equal(mask[neg], (row != 0).long()))
        pos = kinds.index("pos")
        self.assertEqual([t for t in range(self.R) if adv[pos, t] != 0], [4, 5, 6])
        self.assertGreater(float(adv[pos, 4]), float(adv[pos, 5]))
        self.assertEqual(int(batch.batch["responses"][pos, 7]), 0)
        self.assertEqual(int(batch.batch["attention_mask"][pos, self.P + 7]), 0)
        for pad in range(7, len(batch)):
            self.assertEqual(int(batch.batch["response_mask"][pad].sum()), 0)
        self.assertEqual(out["wv/negrl_rows"], 2.0)
        self.assertGreater(out["wv/negrl_w"], 0.5)
        self.assertLessEqual(out["wv/negrl_a"], out["wv/negrl_cap"])

    def test_negative_only(self):
        _, batch, metrics, _ = self._run(paired=False)
        kinds = list(batch.non_tensor_batch["wv_negrl"])
        self.assertNotIn("pos", kinds)
        self.assertEqual(kinds.count("neg"), 2)
        self.assertEqual(metrics["wv/negrl_positive_rows"], 0.0)

    def test_no_eos_is_appended(self):
        _, batch, _, _ = self._run(paired=True)
        kinds = list(batch.non_tensor_batch["wv_negrl"])
        for index, kind in enumerate(kinds):
            if kind:
                self.assertNotIn(99, batch.batch["responses"][index].tolist())


if __name__ == "__main__":
    unittest.main()
