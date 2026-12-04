# WebVibe SFT

训练用 ms-swift，入口是 `outputs/swift_run_20260926/launch.sh`。

启动脚本把 `pythonpath/` 放进 `PYTHONPATH`。第一次开训仍会逐条算 token 长度，算完写到 `cache/token_lengths/`。下次数据集文件的大小、修改时间和模板配置都没变时，直接读这份长度，不再编码。设 `WEBVIBE_LENGTH_CACHE=0` 可以关掉。

`webvibe_sft/records.py` 把打包好的 `sft/` 目录写成一条 JSONL。`scripts/export_sft_jsonl.py` 和 `SFT_Gen/scripts/anonymize_packed_sft.py` 都调用它。
