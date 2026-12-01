"""Shared helper for loading committed MATLAB reference data.

Reference values live in ``tests/reference_data/*.json`` and are regenerated
in MATLAB by the development tooling. Tests load them by name and assert
Spintropy reproduces MATLAB Spinach to tolerance.

One file there is not a MATLAB golden and is not loaded through this helper:
``sle_operators_rank_1.npz``, a cache record written by the port's rank-2-only
code, which ``tests/kernel/cache/test_sle_operators.py`` reads as its oracle.
No tool regenerates it.
"""

from __future__ import annotations

import json
from pathlib import Path

_REF_DIR = Path(__file__).parent / 'reference_data'


def load_reference(name: str) -> dict:
    """Load ``tests/reference_data/<name>.json`` as a dict."""
    path = _REF_DIR / f'{name}.json'
    with open(path, 'r') as handle:
        return json.load(handle)
