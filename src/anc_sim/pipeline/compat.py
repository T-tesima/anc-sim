from __future__ import annotations

from typing import Any, Callable, Dict


def call_with_optional_kwargs(fn: Callable[..., Any], required_kwargs: Dict[str, Any], optional_kwargs: Dict[str, Any]):
    """Call fn with required_kwargs plus any optional_kwargs that are accepted.

    This keeps runner compatible with older/newer versions of internal APIs.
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
        # Fallback: try with all kwargs, then without optional
        try:
            call_kwargs = dict(required_kwargs)
            call_kwargs.update(optional_kwargs)
            return fn(**call_kwargs)
        except TypeError:
            return fn(**required_kwargs)
