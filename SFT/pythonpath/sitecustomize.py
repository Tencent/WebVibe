"""Loaded when this directory is on PYTHONPATH, before Swift starts training.

Torch workers inherit the environment, so each rank patches the length pass
as soon as ``swift.pipelines.train.sft`` is imported.
"""
import importlib.abc
import importlib.util
import sys

_TARGET = 'swift.pipelines.train.sft'


class _LengthCacheFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self):
        self._origin = None
        self._loader = None

    def find_spec(self, fullname, path, target=None):
        if fullname != _TARGET:
            return None
        loaded = sys.modules.get(fullname)
        swift_sft = getattr(loaded, 'SwiftSft', None)
        if swift_sft is not None and getattr(swift_sft, '_webvibe_length_hook', False):
            return None
        try:
            sys.meta_path.remove(self)
        except ValueError:
            return None
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            if self not in sys.meta_path:
                sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        self._origin = spec.origin
        self._loader = spec.loader
        return importlib.util.spec_from_loader(fullname, self, origin=spec.origin)

    def create_module(self, spec):
        if self._loader is None:
            return None
        create = getattr(self._loader, 'create_module', None)
        return None if create is None else create(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        from webvibe_sft.checkpoint_policy import install_on as install_checkpoint_policy
        install_checkpoint_policy(module)
        from webvibe_sft.checkpoint_audit import install_on as install_checkpoint_audit
        install_checkpoint_audit(module)
        try:
            from webvibe_sft.length_cache import install_on
            install_on(module)
        except Exception:
            import traceback
            traceback.print_exc()


if not any(isinstance(finder, _LengthCacheFinder) for finder in sys.meta_path):
    sys.meta_path.insert(0, _LengthCacheFinder())
