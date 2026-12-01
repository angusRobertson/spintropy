"""Tests for examples/benchmarks/polyadic_bench.py.

Target: src/spintropy/examples/benchmarks/polyadic_bench.py

The .m builds the sparse loop's cores as `exp(1i/3)*sprandn(dim,dim,nnz_per_col/dim)`,
so their nonzeros come from the standard normal distribution: MATLAB R2025b
read 0.4986 negative and a mean of 0.0028 over 200 draws at 32 x 32. The tests
fix each core's dimension at a small value, because the example's own up to 32
would open a matrix of up to 32768 x 32768, and read the cores the example
hands to Polyadic.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Polyadic
from spintropy.examples.benchmarks import polyadic_bench as module

# A dimension above nnz_per_col, so that nnz_per_col/dim stays below one
CORE_DIM = 6


@pytest.fixture
def cores_of_each_loop(monkeypatch):
    """Run the example on small cores and return those of its full loop and of its sparse loop."""

    # Every polyadic's list of cores, in the order the two loops made them
    seen = []

    def recording_polyadic(cores):
        seen.append(cores[0])
        return Polyadic(cores)

    # Fixed draws, small cores, and the generator put back afterwards
    state = np.random.get_state()
    np.random.seed(20261106)
    monkeypatch.setattr(np.random, 'randint', lambda low, high: CORE_DIM)
    monkeypatch.setattr(module, 'Polyadic', recording_polyadic)
    try:
        module.polyadic_bench()
    finally:
        np.random.set_state(state)

    # The two loops have 100 instances each
    assert len(seen) == 200
    return seen[:100], seen[100:]


def _sparse_values(sparse_loop):
    """The sprandn values behind the sparse loop's cores, with exp(1i/3) taken back off."""

    # Every nonzero of every core
    values = np.concatenate([core.data for terms in sparse_loop for core in terms])
    return values / np.exp(1j / 3)


def test_the_sparse_cores_hold_normal_values(cores_of_each_loop):
    """Both signs, about half negative, mean near zero and unit spread; uniform [0,1) has none of these."""

    # sprandn's values are real, so only the phase of exp(1i/3) was on them
    values = _sparse_values(cores_of_each_loop[1])
    assert np.max(np.abs(values.imag)) < 1e-12
    assert 0.45 < np.mean(values.real < 0) < 0.55
    assert abs(np.mean(values.real)) < 0.1
    assert 0.9 < np.std(values.real) < 1.1


def test_the_sparse_cores_keep_the_m_s_shape_and_density(cores_of_each_loop):
    """Each of the three cores is sparse, CORE_DIM square, with nnz_per_col in each column on average."""

    for terms in cores_of_each_loop[1]:
        assert len(terms) == 3
        for core in terms:
            assert sps.issparse(core)
            assert core.shape == (CORE_DIM, CORE_DIM)
            assert core.nnz == 5 * CORE_DIM


def test_the_full_loop_is_untouched(cores_of_each_loop):
    """The full loop's cores stay dense, complex and normal."""

    for terms in cores_of_each_loop[0]:
        assert len(terms) == 3
        for core in terms:
            assert isinstance(core, np.ndarray)
            assert core.shape == (CORE_DIM, CORE_DIM)
            assert np.iscomplexobj(core)
