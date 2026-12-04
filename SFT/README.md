# SFT

Full-parameter supervised fine-tuning with [ms-swift](https://github.com/modelscope/ms-swift). The vision encoder stays frozen.

`webvibe_sft/records.py` turns one packed `sft/` directory into a training row. `scripts/export_sft_jsonl.py` writes a JSONL from a directory of `site_*/sft` samples:

```bash
python scripts/export_sft_jsonl.py --batch /path/to/sites --output train.jsonl
```

Train for two epochs on that JSONL:

```bash
SFT_MODEL=Qwen/Qwen3.5-9B \
SFT_DATASET=train.jsonl \
SFT_VAL=val.jsonl \
SFT_OUTPUT=outputs/sft \
bash scripts/train.sh
```

`scripts/train.sh` puts `pythonpath/` on `PYTHONPATH` before Swift starts, so the length cache and full checkpoint save run inside the trainer. Set `SFT_REPORT=swanlab` to log to SwanLab. Checkpoints, datasets, and logs stay outside git.
