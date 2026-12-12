from __future__ import annotations

import hashlib
import os
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

# Bump to invalidate every entry on disk, e.g. after changing the eval
# transform or the split definition.
CACHE_VERSION = 1

# In-process tier. Survives the fraction loop, dies with the process.
_MEMORY: Dict[str, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = {}


def clear_embedding_cache(memory: bool = True, disk_dir: Optional[str] = None) -> None:
    """Drop the in-process cache, and optionally a cache directory."""
    if memory:
        _MEMORY.clear()
    if disk_dir and os.path.isdir(disk_dir):
        for name in os.listdir(disk_dir):
            if name.endswith(".npz"):
                os.remove(os.path.join(disk_dir, name))


def _ckpt_fingerprint(ckpt_path: Optional[str]) -> str:
    """Short digest of the checkpoint's identity."""
    if ckpt_path is None:
        return "no-ckpt"
    try:
        st = os.stat(ckpt_path)
        raw = f"{os.path.abspath(ckpt_path)}|{st.st_size}|{st.st_mtime_ns}"
    except OSError:
        raw = os.path.abspath(ckpt_path)
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def cache_key(ckpt_path: Optional[str], split: str, extra: str = "") -> str:
    parts = [f"v{CACHE_VERSION}", _ckpt_fingerprint(ckpt_path), split]
    if extra:
        parts.append(str(extra))
    return "-".join(parts)



_CKPT_TREE_MARKERS = ("check_pts", "checkpoints", "checkpoint", "ckpt", "ckpts")


def default_cache_dir(ckpt_path: Optional[str]) -> Optional[str]:
    """A cache directory """
    env = os.environ.get("IFC_EMB_CACHE")
    if env:
        return env
    if ckpt_path is None:
        return None

    ckpt_dir = os.path.dirname(os.path.abspath(ckpt_path))
    parts = ckpt_dir.split(os.sep)
    for marker in _CKPT_TREE_MARKERS:
        if marker in parts:
            root = parts[:parts.index(marker)]
            return os.sep.join(root + ["_emb_cache"])

    # No recognisable marker: one level above the checkpoint's own folder,
    # which is still outside the directory that gets enumerated.
    return os.path.normpath(os.path.join(ckpt_dir, os.pardir, "_emb_cache"))


def _disk_path(cache_dir: str, key: str) -> str:
    return os.path.join(cache_dir, f"{key}.npz")


def _load_from_disk(path: str, expect_n: Optional[int]):
    """Read one entry, returning None on anything unexpected."""
    try:
        with np.load(path, allow_pickle=False) as z:
            feats = z["feats"]
            labels = z["labels"]
            experiments = z["experiments"] if bool(z["has_experiments"]) else None
    except Exception as exc:
        print(f"[emb-cache] ignoring unreadable entry {os.path.basename(path)}: {exc}")
        return None

    if feats.shape[0] != labels.shape[0]:
        print(f"[emb-cache] ignoring inconsistent entry {os.path.basename(path)}")
        return None
    if expect_n is not None and feats.shape[0] != expect_n:
        print(f"[emb-cache] entry has {feats.shape[0]} rows, dataset has "
              f"{expect_n}; recomputing")
        return None
    return feats, labels, experiments


def _save_to_disk(path: str, feats, labels, experiments) -> None:
    """Write atomically: a killed job must not leave a half-file behind."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    payload = {
        "feats": np.asarray(feats, dtype=np.float32),
        "labels": np.asarray(labels),
        "has_experiments": np.asarray(experiments is not None),
        # Fixed-width unicode, not an object array, so allow_pickle=False
        # on load is enough to read it back.
        "experiments": (np.asarray(experiments).astype("U64")
                        if experiments is not None else np.zeros(0, dtype="U1")),
    }
    try:
        with open(tmp, "wb") as fh:
            np.savez(fh, **payload)
        os.replace(tmp, path)
    except OSError as exc:
        print(f"[emb-cache] could not write {os.path.basename(path)}: {exc}")
        if os.path.exists(tmp):
            os.remove(tmp)


def get_embeddings(
        extract_fn: Callable[..., Tuple[Any, Any, Any]],
        model,
        loader,
        device,
        ckpt_path: Optional[str],
        split: str,
        extra: str = "",
        cache: bool = True,
        cache_dir: Optional[str] = None,
        verbose: bool = True,
):
    """Embeddings for `split`, from cache when available.

    Returns
    -------
    (feats, labels, experiments)
    """
    if not cache:
        return extract_fn(model, loader, device)

    key = cache_key(ckpt_path, split, extra)

    if key in _MEMORY:
        feats, labels, experiments = _MEMORY[key]
        if verbose:
            print(f"[emb-cache] memory hit: {split} {feats.shape}")
        return feats, labels, experiments

    cache_dir = cache_dir or default_cache_dir(ckpt_path)

    expect_n = None
    try:
        expect_n = len(loader.dataset)
    except (AttributeError, TypeError):
        pass

    if cache_dir:
        path = _disk_path(cache_dir, key)
        if os.path.exists(path):
            hit = _load_from_disk(path, expect_n)
            if hit is not None:
                _MEMORY[key] = hit
                if verbose:
                    print(f"[emb-cache] disk hit: {split} {hit[0].shape} "
                          f"({os.path.getsize(path) / 1e6:.0f} MB)")
                return hit

    feats, labels, experiments = extract_fn(model, loader, device)
    feats = np.asarray(feats, dtype=np.float32)
    labels = np.asarray(labels)
    _MEMORY[key] = (feats, labels, experiments)

    if cache_dir:
        path = _disk_path(cache_dir, key)
        _save_to_disk(path, feats, labels, experiments)
        if verbose and os.path.exists(path):
            print(f"[emb-cache] wrote {split} {feats.shape} -> "
                  f"{os.path.getsize(path) / 1e6:.0f} MB")

    return feats, labels, experiments