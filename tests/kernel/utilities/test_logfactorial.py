"""Tests for kernel/utilities/logfactorial.py.

Target: src/spintropy/kernel/utilities/logfactorial.py

**What is pinned is the function's existence at `kernel/utilities/`.** The first
two tests below fail if the function is removed: one imports through the flat
namespace, the other through the deep path.

The arithmetic is checked against `math.lgamma` and against an exact factorial
for small `n`, neither of which shares an expression with the module.

Nothing here has been compared against MATLAB.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from spintropy.kernel.utilities.logfactorial import logfactorial


def test_the_function_is_reachable_from_the_flat_namespace():
    """`gen_exports` binds `logfactorial` to `kernel.utilities`, not to `experiments.pseudocon`."""

    import spintropy

    assert spintropy.logfactorial is logfactorial
    assert logfactorial.__module__ == 'spintropy.kernel.utilities.logfactorial'


def test_the_old_path_is_gone():
    """The function lives at one path only; two live definitions would break `gen_exports`."""

    with pytest.raises(ModuleNotFoundError):
        __import__('spintropy.experiments.pseudocon.logfactorial')


@pytest.mark.parametrize('n', [0, 1, 2, 5, 10])
def test_small_values_match_an_exact_factorial(n):
    """`lf=gammaln(n+1)`, against `math.factorial` for the range where it is exact."""

    assert logfactorial(n) == pytest.approx(math.log(math.factorial(n)), rel=1e-12, abs=1e-12)


def test_large_values_do_not_overflow():
    """The reason the function exists: `170!` fits a double and `171!` does not."""

    assert logfactorial(171) == pytest.approx(math.lgamma(172.0), rel=1e-12)
    assert np.isfinite(logfactorial(10000))


def test_array_arguments_are_elementwise():
    """The `.m` header says "scalar or array" and `gammaln` broadcasts."""

    n = np.array([[0, 1, 2], [3, 4, 5]])
    result = logfactorial(n)
    assert result.shape == (2, 3)
    assert np.allclose(result, [[math.lgamma(k + 1.0) for k in row] for row in n])


@pytest.mark.parametrize('bad', [-1, 2.5, np.array([1, -3])])
def test_grumble_rejects_non_integers_and_negatives(bad):
    """`(~isnumeric(n))||(~isreal(n))||any(n(:)<0)||any(mod(n(:),1)~=0)`, unchanged by the move."""

    with pytest.raises(ValueError, match='elements of n must be non-negative integers.'):
        logfactorial(bad)


@pytest.mark.parametrize('bad', [np.inf, -np.inf, np.nan, np.array([1.0, np.inf]), np.array([[2, 3], [4, np.inf]])])
def test_grumble_rejects_an_infinite_or_undefined_element(bad):
    """`mod(Inf,1)` is NaN in the `.m`, so `mod(n(:),1)~=0` rejects infinity."""

    with pytest.raises(ValueError, match='elements of n must be non-negative integers.'):
        logfactorial(bad)
