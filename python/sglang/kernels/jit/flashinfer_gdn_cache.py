"""Disk backing for FlashInfer's GDN CuTe DSL compile cache.

FlashInfer keeps its compiled GDN prefill kernels in a process-local dict, so
every server start recompiles them (about 23 s on RTX PRO 6000). This swaps
that dict for one that also exports each compiled kernel under
``SGLANG_CUTE_AOT_CACHE_DIR`` and loads it back in later processes.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from packaging.version import Version

from sglang.kernels.jit.cute_aot_cache import (
    JITCache,
    JITPersistentCache,
    get_jit_cache,
)

logger = logging.getLogger(__name__)


def _stable_repr(value: Any) -> str | None:
    """A process-independent spelling of a compile key, or None if it has none."""
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    if isinstance(value, tuple):
        parts = [_stable_repr(item) for item in value]
        return None if None in parts else "(" + ",".join(parts) + ")"
    text = repr(value)
    return None if " at 0x" in text else text


def _uses_tvm_ffi(options_key: Any) -> bool:
    return any(
        option_type.__name__ == "EnableTVMFFI" and value is True
        for option_type, value in options_key or ()
    )


class _PersistentCompileDict(dict):
    def __init__(self, existing: dict, caches: dict[bool, JITCache]):
        super().__init__(existing)
        self._caches = caches

    def _disk(self, key) -> tuple[JITCache, tuple] | None:
        disk_key = _stable_repr(key)
        if disk_key is None:
            return None
        return self._caches[_uses_tvm_ffi(key[1])], (disk_key,)

    def get(self, key, default=None):
        fn = super().get(key)
        if fn is not None:
            return fn
        disk = self._disk(key)
        if disk is None:
            return default
        cache, disk_key = disk
        try:
            if disk_key not in cache:
                return default
            fn = cache[disk_key]
        except Exception as error:
            logger.warning("FlashInfer GDN compile cache load failed: %s", error)
            return default
        super().__setitem__(key, fn)
        return fn

    def __setitem__(self, key, fn) -> None:
        super().__setitem__(key, fn)
        disk = self._disk(key)
        if disk is None:
            return
        cache, disk_key = disk
        try:
            cache[disk_key] = fn
        except AttributeError:
            # FlashInfer TVM-FFI callables (e.g. tvm_ffi.core.Function) do not
            # expose CuTe DSL's export_to_c; keep them in the in-memory dict only.
            return
        except Exception as error:
            logger.warning("FlashInfer GDN compile cache export failed: %s", error)


def install_flashinfer_gdn_disk_cache() -> bool:
    """Back FlashInfer's GDN compile cache with disk. Returns whether it is active."""
    try:
        import flashinfer
        from flashinfer.gdn_kernels.delta_rule_dsl import custom_compile_cache
    except ImportError:
        return False
    # FlashInfer >= 0.7.5 compiles GDN kernels as tvm_ffi.core.Function (no export_to_c).
    if Version(flashinfer.__version__) >= Version("0.7.5"):
        return False
    try:
        existing = custom_compile_cache._in_mem_compile_cache
    except AttributeError:
        return False
    if isinstance(existing, _PersistentCompileDict):
        return True
    if not isinstance(existing, dict):
        return False
    root = Path(flashinfer.__file__).resolve().parent
    sources = [root / "gdn_kernels", root / "experimental" / "gdn_sm120_cute"]
    sources = [str(path) for path in sources if path.is_dir()]
    caches = {
        tvm_ffi: get_jit_cache(
            f"flashinfer_gdn_{flashinfer.__version__}",
            source_paths=sources,
            enable_tvm_ffi=tvm_ffi,
        )
        for tvm_ffi in (True, False)
    }
    if not all(isinstance(cache, JITPersistentCache) for cache in caches.values()):
        return False
    custom_compile_cache._in_mem_compile_cache = _PersistentCompileDict(
        existing, caches
    )
    return True
