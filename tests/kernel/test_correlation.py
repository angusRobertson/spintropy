"""Tests for kernel/correlation.py. SCOPE31-PARTIAL.

correlation.m's grumble accepts a scalar correlation order, because a MATLAB
scalar is a 1x1 vector (isvector(2) is true), and `for n=orders` then runs
once with n=2. correlation accepts a scalar too, and its body iterates the
orders as a list, in `for n in orders` (sphten-liouv) and in the list
comprehension over `orders` (zeeman-liouv and zeeman-hilb). The one in-tree
scalar caller is examples/optimal_control/features_curv.py, which transcribes
features_curv.m's `rho=correlation(spin_system,rho,2,'13C')`.

_grumble carries the .m's isvector clause, so an empty orders or a matrix of
orders is refused as MATLAB refuses it; flattening `orders` without it would
accept a matrix silently.

Ground truth. The surviving states are analytic: from Hz + 2 Cz + 3 HzCz,
order 1 keeps Hz + 2 Cz and order 2 keeps 3 HzCz, in every formalism. The
MATLAB semantics were measured on R2026a (a probe with no create() call):

    C1  isvector: 2 -> 1, [] -> 0, zeros(1,0) -> 1, [1;2] -> 1, ones(2) -> 0
    C3  for n=2 runs once with n = 2

A numeric spins is a vector of doubles in MATLAB, and _grumble accepts the
same values, so the Zeeman branches must index with the integers they hold.
correlation.m on R2025b, with [1 2] and [1;2] on a 1H-13C pair, keeps the
one-spin part in sphten-liouv, and with [1 2] in zeeman-liouv keeps
Lz(1H) + 2 Lz(13C) to 2.79e-16.

This file pins the scalar orders, the isvector clause and float spin
numbers. It does not cover the function's whole contract (stacks, Fokker-Planck
folding, sparse input), so it is PARTIAL.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

from _device_standin import DeviceArray, install_device_backend
from spintropy import correlation, state
from spintropy.tests.lib.test_spin_system import test_spin_system

_FORMALISMS = ['sphten-liouv', 'zeeman-liouv', 'zeeman-hilb']

_MESSAGE = 'correlation_orders parameter must be a vector of non-negative integers.'


def _dense(x: Any) -> np.ndarray:
    """A dense copy of a state vector or density matrix."""

    return x.toarray() if sps.issparse(x) else np.asarray(x)


def _heteronuclear(formalism: str) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """A 1H-13C pair, and its Hz, Cz and HzCz states in the given formalism."""

    sys = {'magnet': 14.1, 'isotopes': ['1H', '13C']}
    inter: dict[str, Any] = {'zeeman': {'scalar': [1.0, 2.0]}}
    inter['coupling'] = {'scalar': [[None, 10.0], [None, 0.0]]}
    bas = {'formalism': formalism, 'approximation': 'none'}
    spin_system = test_spin_system(sys, inter, bas)
    hz = _dense(state(spin_system, 'Lz', '1H'))
    cz = _dense(state(spin_system, 'Lz', '13C'))
    hzcz = _dense(state(spin_system, ['Lz', 'Lz'], [0, 1]))
    return spin_system, hz, cz, hzcz


@pytest.fixture(scope='module', params=_FORMALISMS)
def heteronuclear(request: pytest.FixtureRequest) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """The 1H-13C pair, once per formalism."""

    return _heteronuclear(request.param)


@pytest.mark.parametrize(
    'order', [1, np.int64(1), 1.0, np.float64(1.0), np.array(1)], ids=['int', 'np.int64', 'float', 'np.float64', '0d']
)
def test_a_scalar_order_keeps_the_one_spin_terms(heteronuclear, order):
    """isvector(1) is true in MATLAB, and `for n=1` runs once: order 1 keeps Hz + 2 Cz."""

    spin_system, hz, cz, hzcz = heteronuclear
    rho = hz + 2 * cz + 3 * hzcz
    np.testing.assert_allclose(correlation(spin_system, rho, order, 'all'), hz + 2 * cz, rtol=0, atol=1e-14)


def test_a_scalar_order_matches_the_one_element_list(heteronuclear):
    """An identity: the scalar and the one-element vector are the same MATLAB value."""

    spin_system, hz, cz, hzcz = heteronuclear
    rho = hz + 2 * cz + 3 * hzcz
    for order in (0, 1, 2):
        scalar = correlation(spin_system, rho, order, 'all')
        vector = correlation(spin_system, rho, [order], 'all')
        np.testing.assert_allclose(scalar, vector, rtol=0, atol=0)
    np.testing.assert_allclose(correlation(spin_system, rho, 2, 'all'), 3 * hzcz, rtol=0, atol=1e-14)


def test_the_features_curv_call_form():
    """features_curv.m: correlation(spin_system,rho,2,'13C') on a 13C pair keeps the two-spin order."""

    sys = {'magnet': 14.1, 'isotopes': ['13C', '13C']}
    inter: dict[str, Any] = {'zeeman': {'scalar': [0.0, 1.0]}}
    inter['coupling'] = {'scalar': [[None, 50.0], [None, None]]}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    spin_system = test_spin_system(sys, inter, bas)
    c1z = _dense(state(spin_system, 'Lz', 0))
    c2z = _dense(state(spin_system, 'Lz', 1))
    c1zc2z = _dense(state(spin_system, ['Lz', 'Lz'], [0, 1]))
    rho = c1z + c2z + 4 * c1zc2z
    np.testing.assert_allclose(correlation(spin_system, rho, 2, '13C'), 4 * c1zc2z, rtol=0, atol=1e-14)


@pytest.mark.parametrize(
    'orders',
    [np.array([[1], [2]]), np.array([[1, 2]]), (1, 2), np.array([1, 2])],
    ids=['column', 'row', 'tuple', '1d'],
)
def test_every_vector_shape_selects_the_same_orders(heteronuclear, orders):
    """A 1xN and an Nx1 orders both pass isvector; correlation reads both as the list of their elements."""

    spin_system, hz, cz, hzcz = heteronuclear
    rho = hz + 2 * cz + 3 * hzcz
    np.testing.assert_allclose(correlation(spin_system, rho, orders, 'all'), rho, rtol=0, atol=1e-14)


@pytest.mark.parametrize(
    'spins',
    [[0.0, 1.0], np.array([0.0, 1.0]), np.array([0.0, 1.0], dtype=np.float32), [0, 1.0]],
    ids=['float-list', 'float-array', 'float32-array', 'mixed-list'],
)
def test_float_spin_numbers_select_what_integers_select(heteronuclear, spins):
    """A MATLAB spin number is a double: correlation(...,1,[1 2]) keeps Hz + 2 Cz."""

    spin_system, hz, cz, hzcz = heteronuclear
    rho = hz + 2 * cz + 3 * hzcz
    answer = correlation(spin_system, rho, [1], spins)
    np.testing.assert_array_equal(answer, correlation(spin_system, rho, [1], [0, 1]))
    np.testing.assert_allclose(answer, hz + 2 * cz, rtol=0, atol=1e-14)


def test_one_float_spin_number_counts_order_on_that_spin_alone(heteronuclear):
    """Over 13C alone, order 1 keeps the two terms that hold Cz, and order 0 keeps the one that does not."""

    spin_system, hz, cz, hzcz = heteronuclear
    rho = hz + 2 * cz + 3 * hzcz
    np.testing.assert_allclose(correlation(spin_system, rho, [1], [1.0]), 2 * cz + 3 * hzcz, rtol=0, atol=1e-14)
    np.testing.assert_allclose(correlation(spin_system, rho, [0], [1.0]), hz, rtol=0, atol=1e-14)


def test_integer_spin_numbers_give_what_they_gave(heteronuclear):
    """A list of integers and an integer array stay one answer, the same as naming every spin."""

    spin_system, hz, cz, hzcz = heteronuclear
    rho = hz + 2 * cz + 3 * hzcz
    reference = correlation(spin_system, rho, [1], 'all')
    np.testing.assert_array_equal(correlation(spin_system, rho, [1], [0, 1]), reference)
    np.testing.assert_array_equal(correlation(spin_system, rho, [1], np.array([0, 1])), reference)


@pytest.mark.parametrize(
    'spins', [[0.5, 1.0], [0.0, 2.0], [-1.0], np.array([[0.0, 1.0]])], ids=['half', 'past-the-end', 'negative', 'row']
)
def test_grumble_still_refuses_float_spin_numbers_that_are_not_valid(heteronuclear, spins):
    """The cast comes after the check, so a fraction never reaches it and the 2-D refusal is unchanged."""

    spin_system, hz, cz, hzcz = heteronuclear
    with pytest.raises(ValueError) as caught:
        correlation(spin_system, hz + cz, [1], spins)
    assert str(caught.value) == 'spins parameter must be a vector of valid spin numbers.'


@pytest.mark.parametrize(
    'orders',
    [[], np.zeros(0, dtype=int), np.ones((2, 2), dtype=int), np.ones((1, 1, 2), dtype=int), -1, 1.5, [1, -2], True],
    ids=['empty-list', 'empty-array', 'matrix', 'three-d', 'negative', 'fractional', 'negative-in-list', 'logical'],
)
def test_grumble_refuses_what_matlab_refuses(heteronuclear, orders):
    """MATLAB C1: [] and ones(2) are not vectors; negatives, fractions and logicals fail the other clauses."""

    spin_system, hz, cz, hzcz = heteronuclear
    with pytest.raises(ValueError) as caught:
        correlation(spin_system, hz + cz, orders, 'all')
    assert str(caught.value) == _MESSAGE


def test_a_tuple_of_spin_numbers_is_refused(heteronuclear):
    """The parse branch reads a list or an array, so a tuple would otherwise select no spin and return zeros."""

    spin_system, hz, cz, hzcz = heteronuclear
    with pytest.raises(ValueError) as caught:
        correlation(spin_system, hz + cz, [1], (0, 1))
    assert str(caught.value) == "spins parameter must be 'all', an isotope label, or a list of spin numbers."


def test_the_list_of_those_spin_numbers_is_accepted(heteronuclear):
    """The same two spins as a list select the whole first order of the state."""

    spin_system, hz, cz, hzcz = heteronuclear
    np.testing.assert_allclose(correlation(spin_system, hz + cz, [1], [0, 1]), hz + cz, rtol=0, atol=1e-14)


@pytest.mark.parametrize('order', [1, 2])
def test_a_device_state_is_filtered_on_the_device(heteronuclear, monkeypatch, order):
    """`correlation.m` filters a gpuArray where it lives: the sphten-liouv mask by an indexed store, and the Zeeman
    channels' products on the GPU. correlation copies a device state on the device and moves the channels there once;
    the answer is a device array, equal to the host answer, since the stand-in computes in NumPy."""

    spin_system, hz, cz, hzcz = heteronuclear
    rho = hz + 2 * cz + 3 * hzcz
    host = correlation(spin_system, rho, order, 'all')
    install_device_backend(monkeypatch)
    device_rho = DeviceArray(rho.copy())
    answer = correlation(spin_system, device_rho, order, 'all')
    assert isinstance(answer, DeviceArray)
    np.testing.assert_array_equal(answer.array, _dense(host))
    np.testing.assert_array_equal(device_rho.array, rho)
