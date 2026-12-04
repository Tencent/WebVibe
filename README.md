<h1 align="center">
🌐 WebVibe: Multimodal Interactive Website Generation via Reverse Synthesis and Visual Self-Distillation <a href="https://www.alphaxiv.org/abs/2611.34292" target="_blank">Chat</a>
</h1>

<br>

<div align="center">

<a href="https://arxiv.org/abs/2611.34292"><img src="https://img.shields.io/badge/arXiv-2611.34292-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv: 2611.34292"></a>
<a href="https://huggingface.co/datasets/Eurayka/WebVibe-32K"><img src="https://img.shields.io/badge/Dataset-WebVibe--32K-ffcc4d?style=flat-square&logo=huggingface&logoColor=black" alt="Dataset: WebVibe-32K"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-1B3A6B?style=flat-square" alt="License: MIT"></a>

</div>

<div align="center">
    <a href="#highlights">✨ <b>Highlights</b></a> •
    <a href="#getting-started">🚀 <b>Getting Started</b></a> •
    <a href="#citation">📖 <b>Citation</b></a> •
    <a href="#acknowledgements">🙏 <b>Acknowledgements</b></a>
</div>

<br>

<p align="center">
  <b>WebVibe</b> reverses data synthesis around headless-browser replay and pairs GRPO with <b>Interactive-SDPO</b> visual self-distillation to train <b>InteractiveCoder</b>, a compact one-shot generator of multi-page interactive websites.
</p>

<p align="center">
  <img src="asset/teaser.png" width="96%" alt="Overview of WebVibe and InteractiveCoder"/>
</p>
<p align="center"><em><b>Figure 1.</b> (a) One-shot multimodal website generation maps text, route screenshots, and visual asset sheets to a multi-page interactive site. (b) <b>WebVibe</b> reverses synthesis (<i>Y → X</i>), verifying routes and widget transitions in a headless browser before deriving aligned multimodal inputs. (c) <b>Interactive-SDPO</b> conditions a weight-sharing self-teacher on the replay trace and a 2×2 state-transition montage for token-level RL supervision at zero inference overhead. (d) <b>InteractiveCoder</b> leads baselines on WebVibeBench and matches multi-turn coding agents on Vision2Web L2 in a single pass.</em></p>

---

<h2 id="highlights">✨ Highlights</h2>

- **Reverse synthesis (`Y → X`) with browser replay.** Instead of fixing specifications before code execution, **WebVibe** compiles planned routes and stateful widgets into executable contracts, verifies non-trivial DOM and visual state changes in headless Chromium, and derives `(Text, Visual, Asset)` strictly from replay-confirmed states.
- **WebVibe-32K.** We release **31,542** verified multi-page interactive websites across 92 domains with anonymized visual asset contact sheets for supervised fine-tuning: [Eurayka/WebVibe-32K](https://huggingface.co/datasets/Eurayka/WebVibe-32K).
- **Interactive-SDPO.** Pairing gated browser-replay GRPO with a weight-sharing self-teacher conditioned on the replay interaction trace and a `2×2` before/after state-transition montage turns failed actions into dense token-level reverse-KL supervision at **zero inference-time overhead**.
- **Strong one-shot interactive generation.** **InteractiveCoder-9B** nearly **3×** its base functional score on **Vision2Web L2** (`20.2` → **`55.2`** FS, **`48.2`** Avg) and reaches **`77.38`** (**`72.89`** for 4B) on **WebVibeBench**, outperforming frontier one-shot baselines by **+23** points.
- **Single-pass efficiency.** Grounding local photos, icons, and fonts directly from rendered contact sheets in one pass (~61K tokens), **InteractiveCoder-9B** matches the 1T-parameter Kimi-K2.5 coding agent on Vision2Web L2 with **111× fewer parameters** and **78× fewer tokens**.

---

<h2 id="getting-started">🚀 Getting Started</h2>

```bash
# Install
pip install -r requirements-sft.txt
pip install -r requirements-rl.txt
pip install -e SFT

# Unpack dataset shards from https://huggingface.co/datasets/Eurayka/WebVibe
cd /path/to/WebVibe-data/WebVibe-32K
for shard in shards/sites-*.tar; do tar -xf "$shard"; done

# SFT — full-parameter fine-tuning on WebVibe-32K (vision encoder frozen, 2 epochs)
SFT_MODEL=Qwen/Qwen3.5-9B \
SFT_DATASET=/path/to/WebVibe-data/WebVibe-32K/train.jsonl \
SFT_OUTPUT=/path/to/sft-output \
bash SFT/scripts/train.sh

# RL — Interactive-SDPO (interaction trace + page screenshots)
MODEL=/path/to/InteractiveCoder-9B-SFT \
TRAIN_DATA=/path/to/WebVibe-data/RL/rl.jsonl \
VAL_DATA=/path/to/WebVibe-data/RL/val.jsonl \
WVRL_JUDGE=on \
WVRL_JUDGE_BASE_URL=http://127.0.0.1:8000/v1 \
WVRL_JUDGE_MODEL=your-judge-model \
bash RL/scripts/train.sh --run
```

---

<h2 id="citation">📖 Citation</h2>

```
@article{jiang2026webvibe,
  title={WebVibe: Multimodal Interactive Website Generation via Reverse Synthesis and Visual Self-Distillation},
  author={Jiang, Tianxiang and Xia, Sheng and Long, Yilin and Tian, Kanghui and Wu, Linquan and Zhang, Yongheng and Liu, Daixian and Yin, Di and Wang, Yi and Qiao, Yu and others},
  journal={arXiv preprint arXiv:2611.34292},
  year={2026}
}
```

---

<h2 id="acknowledgements">🙏 Acknowledgements</h2>

We gratefully acknowledge the contributions of the open-source community, particularly:
[Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-9B), [ms-swift](https://github.com/modelscope/ms-swift), [verl](https://github.com/volcengine/verl), [Vision2Web](https://vision2web-bench.github.io/).
