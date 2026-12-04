import json
import os
import subprocess
import sys
import types
from pathlib import Path

import webvibe_sft.length_cache as length_cache


class _Args:
    def __init__(self, dataset, val_dataset=None):
        self.dataset = dataset
        self.val_dataset = val_dataset or []
        self.model = 'Qwen3.5-4B'
        self.split_dataset_ratio = 0
        self.data_seed = 42

    def get_template_kwargs(self):
        return {'max_length': 35000, 'max_pixels': 921600, 'add_non_thinking_prefix': True}


class _Template:
    _version = 'v6'


class _Dataset:
    def __init__(self, rows, lengths=None):
        self._rows = rows
        self.column_names = ['messages']
        self._columns = {}
        if lengths is not None:
            self.column_names.append('lengths')
            self._columns['lengths'] = lengths

    def __len__(self):
        return self._rows

    def __getitem__(self, key):
        return self._columns[key]

    def add_column(self, name, values):
        assert len(values) == self._rows
        copied = type(self)(self._rows)
        copied.column_names = list(self.column_names) + [name]
        copied._columns = dict(self._columns)
        copied._columns[name] = values
        return copied


def _write_jsonl(directory: Path, name: str, rows: int) -> str:
    path = directory / name
    path.write_text(''.join(json.dumps({'i': i}) + '\n' for i in range(rows)))
    return str(path)


def test_round_trip_and_invalidation(tmp_path, monkeypatch):
    monkeypatch.setenv('WEBVIBE_LENGTH_CACHE_DIR', str(tmp_path / 'cache'))
    train = _write_jsonl(tmp_path, 'train.jsonl', 3)
    val = _write_jsonl(tmp_path, 'val.jsonl', 2)
    args = _Args([train], [val])
    template = _Template()
    encoded = _Dataset(3, lengths=[[10], [20, 3], 7])

    saved = length_cache.save(args, template, encoded, 'train')
    assert saved is not None
    assert (Path(saved) / 'lengths.json').is_file()

    attached, path = length_cache.try_attach(args, template, _Dataset(3), 'train')
    assert path == saved
    assert attached['lengths'] == [[10], [20, 3], 7]

    # The validation file is a different dataset, so it does not reuse train lengths.
    assert length_cache.try_attach(args, template, _Dataset(2), 'val') is None

    # A row-count mismatch is not the cached dataset.
    assert length_cache.try_attach(args, template, _Dataset(4), 'train') is None

    # Rewriting the file changes its size or mtime and invalidates the cache.
    os.utime(train, (1, 1))
    path_obj = Path(train)
    path_obj.write_text(path_obj.read_text() + '\n')
    assert length_cache.try_attach(args, template, _Dataset(3), 'train') is None


class _HfDataset:
    pass


class _Logged:
    def __init__(self):
        self.infos = []

    def info(self, message):
        self.infos.append(message)

    def warning(self, message, exc_info=False):
        self.infos.append(message)


class _Preprocessor:
    calls = 0

    def __init__(self, template):
        self.template = template

    def __call__(self, dataset, **kwargs):
        type(self).calls += 1
        return dataset.add_column('lengths', [len(dataset)] * len(dataset))


def test_hook_skips_encode_on_the_second_pass(tmp_path, monkeypatch):
    monkeypatch.setenv('WEBVIBE_LENGTH_CACHE_DIR', str(tmp_path / 'cache'))
    train = _write_jsonl(tmp_path, 'train.jsonl', 2)
    logger = _Logged()
    module = types.SimpleNamespace(
        HfDataset=_HfDataset,
        EncodePreprocessor=_Preprocessor,
        AddLengthPreprocessor=_Preprocessor,
        is_master=lambda: True,
        logger=logger,
        SwiftSft=type('SwiftSft', (), {}),
    )
    length_cache.install_on(module)

    class _Rows(_HfDataset, _Dataset):
        pass

    runner = module.SwiftSft()
    runner.template = _Template()
    runner.template.model = 'keep'
    runner.args = _Args([train])
    runner.args.truncation_strategy = 'delete'
    runner.args.lazy_tokenize = False
    runner.args.streaming = False
    runner.args.dataset_num_proc = 1
    runner.args.load_from_cache_file = False
    runner.args.strict = False
    runner.args.model_meta = types.SimpleNamespace(is_multimodal=True)
    runner._save_val_dataset = lambda val_dataset: None
    _Preprocessor.calls = 0
    first = runner._encode_dataset(_Rows(2), None)
    assert _Preprocessor.calls == 1
    assert first[0]['lengths'] == [2, 2]
    assert runner.template.model == 'keep'
    assert any('saved' in message for message in logger.infos)

    logger.infos.clear()
    second = runner._encode_dataset(_Rows(2), None)
    assert _Preprocessor.calls == 1
    assert second[0]['lengths'] == [2, 2]
    assert any('skipped the length pass' in message for message in logger.infos)


def test_sitecustomize_registers_finder():
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env['PYTHONPATH'] = f'{root / "pythonpath"}:{root}'
    env.pop('WEBVIBE_LENGTH_CACHE_DIR', None)
    script = (
        'import sys; '
        'print(any(type(finder).__name__ == "_LengthCacheFinder" for finder in sys.meta_path))'
    )
    out = subprocess.check_output([sys.executable, '-c', script], env=env, text=True)
    assert out.strip() == 'True'


def test_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv('WEBVIBE_LENGTH_CACHE_DIR', str(tmp_path / 'cache'))
    monkeypatch.setenv('WEBVIBE_LENGTH_CACHE', '0')
    train = _write_jsonl(tmp_path, 'train.jsonl', 1)
    args = _Args([train])
    assert length_cache.save(args, _Template(), _Dataset(1, lengths=[4]), 'train') is None
    assert length_cache.try_attach(args, _Template(), _Dataset(1), 'train') is None
