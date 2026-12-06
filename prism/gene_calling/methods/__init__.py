"""
Classification methods for gene calling.

Each method file implements a complete pipeline from intensity data to classification results.
"""

from .gmm_method import GMMMethod

__all__ = [
    'GMMMethod',
    'PostcodeMethod',
]

def __getattr__(name):
    if name != "PostcodeMethod":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        from .postcode_method import PostcodeMethod
    except ModuleNotFoundError as exc:
        if exc.name not in {"postcode", "postcode.decoding_functions", "torch", "pyro"}:
            raise
        raise ImportError(
            "PoSTcode requires the postcode extra and the HuangLab PoSTcode package. "
            "See docs/installation.md."
        ) from exc
    return PostcodeMethod
