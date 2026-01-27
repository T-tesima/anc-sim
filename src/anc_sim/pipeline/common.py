from __future__ import annotations

from typing import Any, Callable
import numpy as np


def convolve_N(x: np.ndarray, h: np.ndarray, N: int) -> np.ndarray:
    """length-N convolution (full then crop)"""
    return np.convolve(x, h, mode="full")[:N]


def call_with_optional_kwargs(fn: Callable[..., Any], required_kwargs: dict, optional_kwargs: dict):
    """
    fn が受け取れる optional kwargs だけを渡して呼ぶ。
    internal API の引数名差分（x_drive 等）に強くするための互換層。
    """
    try:
        import inspect

        sig = inspect.signature(fn)
        accepted = set(sig.parameters.keys())
        call_kwargs = dict(required_kwargs)
        for k, v in optional_kwargs.items():
            if k in accepted:
                call_kwargs[k] = v
        return fn(**call_kwargs)

    except Exception:
        # fallback: try all then required only
        try:
            call_kwargs = dict(required_kwargs)
            call_kwargs.update(optional_kwargs)
            return fn(**call_kwargs)
        except TypeError:
            return fn(**required_kwargs)
