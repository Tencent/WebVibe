"""Reuse token lengths across SFT launches when the dataset is unchanged.

Swift's length pass encodes every row. ``load_from_cache_file`` defaults to
false, so each launch repeats that pass. This cache stores the ``lengths``
column beside a fingerprint of the local dataset files and the template
settings that change those lengths.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

_VERSION = 1
_OFF = {'0', 'false', 'False', 'no', 'off'}


def enabled() -> bool:
    return os.environ.get('WEBVIBE_LENGTH_CACHE', '1') not in _OFF


def cache_root() -> Path:
    override = os.environ.get('WEBVIBE_LENGTH_CACHE_DIR')
    if override:
        return Path(override)
    return Path(__file__).resolve().parent.parent / 'cache' / 'token_lengths'


def _jsonable(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return str(value)


def _local_file(spec: str) -> Optional[dict]:
    raw = spec.split('#', 1)[0].strip()
    if not raw or '://' in raw:
        return None
    path = os.path.realpath(os.path.expanduser(raw))
    if not os.path.isfile(path):
        return None
    stat = os.stat(path)
    return {
        'spec': spec,
        'path': path,
        'size': stat.st_size,
        'mtime_ns': stat.st_mtime_ns,
    }


def _sources(args: Any, split: str) -> Optional[list]:
    if split == 'train':
        specs = list(getattr(args, 'dataset', None) or [])
    else:
        specs = list(getattr(args, 'val_dataset', None) or [])
        if not specs:
            specs = list(getattr(args, 'dataset', None) or [])
    if isinstance(specs, str):
        specs = [specs]
    files = []
    for spec in specs:
        found = _local_file(str(spec))
        if found is None:
            return None
        files.append(found)
    return files or None


def identity(args: Any, template: Any, split: str) -> Optional[dict]:
    """Fingerprint of the files plus the settings that change token length."""
    sources = _sources(args, split)
    if sources is None:
        return None
    recipe = {}
    if hasattr(args, 'get_template_kwargs'):
        recipe = _jsonable(args.get_template_kwargs())
    return {
        'version': _VERSION,
        'split': split,
        'sources': sources,
        'model': _jsonable(getattr(args, 'model', None)),
        'template_version': getattr(template, '_version', None),
        'split_dataset_ratio': getattr(args, 'split_dataset_ratio', 0),
        'data_seed': getattr(args, 'data_seed', None),
        'recipe': recipe,
    }


def _digest(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(raw).hexdigest()[:24]


def _plain_lengths(column) -> list:
    lengths = []
    for item in column:
        if isinstance(item, (list, tuple)):
            lengths.append([int(value) for value in item])
        else:
            lengths.append(int(item))
    return lengths


def try_attach(args: Any, template: Any, dataset: Any, split: str):
    """Return the dataset with a cached ``lengths`` column, or None on a miss."""
    if not enabled() or 'lengths' in getattr(dataset, 'column_names', []):
        return None
    payload = identity(args, template, split)
    if payload is None:
        return None
    directory = cache_root() / _digest(payload)
    meta_path = directory / 'meta.json'
    lengths_path = directory / 'lengths.json'
    if not meta_path.is_file() or not lengths_path.is_file():
        return None
    meta = json.loads(meta_path.read_text())
    if meta.get('identity') != payload:
        return None
    lengths = json.loads(lengths_path.read_text())
    if len(lengths) != len(dataset):
        return None
    return dataset.add_column('lengths', lengths), str(directory)


def install_on(sft_module) -> None:
    """Replace Swift's length pass so a matching dataset reuses saved lengths."""
    cls = sft_module.SwiftSft
    if getattr(cls, '_webvibe_length_hook', False):
        return
    hf_dataset = sft_module.HfDataset
    encode_preprocessor = sft_module.EncodePreprocessor
    add_length_preprocessor = sft_module.AddLengthPreprocessor
    is_master = sft_module.is_master
    logger = sft_module.logger

    def _encode_dataset(self, train_dataset, val_dataset, pre_process=True):
        template = self.template
        args = self.args
        self._save_val_dataset(val_dataset)

        predict_with_generate = getattr(args, 'predict_with_generate', False)
        datasets = [train_dataset, val_dataset]
        if not pre_process:
            return datasets

        origin_template_model = template.model
        template.model = None  # Avoid serializing the model.
        if args.truncation_strategy == 'split':
            if args.task_type != 'causal_lm' or template.mode != 'train' or args.use_chat_template:
                raise ValueError('`--truncation_strategy split` is currently only supported for pre-training.')
            assert not args.lazy_tokenize, '`--truncation_strategy split` does not support lazy_tokenize'

        for i, dataset in enumerate(datasets):
            if dataset is None:
                continue
            if i == 1 and predict_with_generate:
                continue
            if not args.lazy_tokenize and not args.streaming:
                # `split` rewrites each row into token chunks, so only the length column is cached.
                length_cache = None if args.truncation_strategy == 'split' else sys.modules[__name__]
                split = 'train' if i == 0 else 'val'
                attached = None
                if length_cache is not None and isinstance(dataset, hf_dataset):
                    try:
                        attached = length_cache.try_attach(args, template, dataset, split)
                    except Exception:
                        logger.warning('Reading the WebVibe length cache failed; encoding lengths.', exc_info=True)
                        attached = None
                if attached is not None:
                    dataset, cache_dir = attached
                    logger.info(
                        f'Token lengths loaded from {cache_dir} ({len(dataset)} rows); skipped the length pass.')
                else:
                    preprocessor_cls = (encode_preprocessor if args.truncation_strategy == 'split'
                                        else add_length_preprocessor)
                    preprocessor = preprocessor_cls(template=template)
                    batch_size = 100 if args.model_meta.is_multimodal else 1000
                    dataset = preprocessor(
                        dataset,
                        num_proc=args.dataset_num_proc,
                        load_from_cache_file=args.load_from_cache_file,
                        strict=args.strict,
                        batch_size=batch_size)
                    if (length_cache is not None and is_master() and isinstance(dataset, hf_dataset)
                            and len(dataset) > 0):
                        try:
                            cache_dir = length_cache.save(args, template, dataset, split)
                        except Exception:
                            logger.warning('Saving the WebVibe length cache failed.', exc_info=True)
                            cache_dir = None
                        if cache_dir:
                            logger.info(f'Token lengths saved to {cache_dir} ({len(dataset)} rows).')
                if len(dataset) == 0:
                    dataset = None
            datasets[i] = dataset
        template.model = origin_template_model
        return datasets

    cls._encode_dataset = _encode_dataset
    cls._webvibe_length_hook = True


def save(args: Any, template: Any, dataset: Any, split: str) -> Optional[str]:
    """Write the ``lengths`` column for this dataset. Return the cache directory."""
    if not enabled() or 'lengths' not in getattr(dataset, 'column_names', []):
        return None
    payload = identity(args, template, split)
    if payload is None:
        return None
    lengths = _plain_lengths(dataset['lengths'])
    if len(lengths) != len(dataset):
        return None
    directory = cache_root() / _digest(payload)
    temporary = directory.with_name(directory.name + '.tmp')
    if temporary.exists():
        for child in temporary.iterdir():
            child.unlink()
    else:
        temporary.mkdir(parents=True)
    (temporary / 'lengths.json').write_text(json.dumps(lengths, separators=(',', ':')))
    meta = {'identity': payload, 'rows': len(lengths)}
    (temporary / 'meta.json').write_text(json.dumps(meta, sort_keys=True))
    if directory.exists():
        for child in directory.iterdir():
            child.unlink()
        directory.rmdir()
    temporary.rename(directory)
    return str(directory)
