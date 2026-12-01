"""Parity tests for etc/data_processing/lpredict.py.

Guards two things:

1. The module imports at all. SciPy has no ``scipy.signal.lpc``, so
   ``etc/data_processing/lpredict.py`` ships a native Levinson-Durbin ``_lpc``.

2. The native ``_lpc`` and the full ``lpredict`` reproduce MATLAB (Signal
   Processing Toolbox ``lpc`` + Spinach ``lpredict``) to machine precision on
   a deterministic reference signal. Reference values are committed under
   tests/reference_data/p0_reference.json, generated in MATLAB by the
   development tooling.

Coverage: SCOPE31-PARTIAL — this pins the specific behaviour described above.
It is not full coverage of src/spintropy/etc/data_processing/lpredict.py.
"""

from __future__ import annotations

import numpy as np

from _reference import load_reference


def _reference_signal(n_samples: int) -> np.ndarray:
    """Deterministic damped two-tone signal — must match the MATLAB script."""
    n = np.arange(float(n_samples))
    return np.exp(-0.05 * n) * np.cos(2 * np.pi * 0.12 * n) + 0.3 * np.exp(-0.02 * n) * np.cos(2 * np.pi * 0.27 * n)


def test_lpredict_imports():
    """The module imports, with no scipy.signal.lpc."""
    import spintropy.etc.data_processing.lpredict as lp  # noqa: F401

    assert hasattr(lp, 'lpredict')
    assert hasattr(lp, '_lpc')


def test_native_lpc_matches_matlab():
    """Native _lpc reproduces MATLAB lpc(x, p) to machine precision."""
    from spintropy.etc.data_processing.lpredict import _lpc

    ref = load_reference('p0_reference')['lpredict']
    x = _reference_signal(ref['n_samples'])
    a = _lpc(x, ref['npcoeffs'])

    assert a.shape == (ref['npcoeffs'] + 1,)
    assert a[0] == 1.0
    np.testing.assert_allclose(a, ref['lpc_a'], rtol=0, atol=1e-11)


def test_lpredict_matches_matlab():
    """Full lpredict reproduces MATLAB lpredict(x, p, m) to machine precision."""
    from spintropy import lpredict

    ref = load_reference('p0_reference')['lpredict']
    x = _reference_signal(ref['n_samples'])
    y = lpredict(x, ref['npcoeffs'], ref['npredps'])

    assert y.shape == (ref['npredps'],)
    np.testing.assert_allclose(y, ref['y'], rtol=0, atol=1e-11)
