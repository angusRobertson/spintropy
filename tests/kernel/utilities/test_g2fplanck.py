"""Tests for kernel/utilities/g2fplanck.py.

MATLAB's linspace(-0.5, 0.5, 1) returns +0.5, where np.linspace(-0.5, 0.5, 1) returns -0.5, so a gradient
axis with a single grid point has the opposite sign. The Zeeman Hamiltonian and the polyadic container are
replaced by recorders, so that what is checked is the diagonal that g2fplanck builds for each axis.

MATLAB's H/magnet rounds each real and imaginary part of the quotient once. A product with 1/magnet, which
is how scipy divides a sparse matrix by a scalar and how numpy divides a complex array by one, can land one
ulp away, so the division is checked on an element where the two roundings part, dense and sparse.

Coverage: SCOPE31-PARTIAL - this pins the gradient diagonals for one, two and three axes, and the division
of the Zeeman Hamiltonian by the magnet.
"""

from __future__ import annotations

import importlib
import struct
from fractions import Fraction

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create

g2fplanck_module = importlib.import_module('spintropy.kernel.utilities.g2fplanck')


class _RecordedPolyadic:
    """Keeps the factor list it is given, and the scalar it is multiplied by."""

    def __init__(self, cells):
        self.cells = cells
        self.scale = 1.0

    def __rmul__(self, scalar):
        self.scale = scalar
        return self


@pytest.fixture
def spin_system_and_recorders(monkeypatch):
    """A magnet-only spin system, with the Hamiltonian and polyadic container replaced."""
    monkeypatch.setattr(g2fplanck_module, 'assume', lambda spin_system, *args: spin_system)
    monkeypatch.setattr(g2fplanck_module, 'hamiltonian', lambda spin_system: (sps.identity(2, format='csc'), None))
    monkeypatch.setattr(g2fplanck_module, 'Polyadic', _RecordedPolyadic)
    return {'inter': {'magnet': 1.0}}


class TestSinglePointAxis:
    """One grid point sits at +0.5 of the sample, scaled by its dimension."""

    def test_one_axis_with_one_point_is_positive(self, spin_system_and_recorders):
        gradients = g2fplanck_module.g2fplanck(spin_system_and_recorders, {'dims': [2.0], 'npts': [1]})
        gradient_x = gradients[0]
        np.testing.assert_array_equal(gradient_x.cells[0][0].diagonal(), [0.5])
        assert gradient_x.scale == 2.0

    def test_two_axes_with_a_single_point_on_the_first(self, spin_system_and_recorders):
        gradients = g2fplanck_module.g2fplanck(spin_system_and_recorders, {'dims': [0.1, 0.2], 'npts': [1, 3]})
        np.testing.assert_allclose(gradients[0].cells[0][1].diagonal(), [0.05], rtol=1e-14)
        np.testing.assert_allclose(gradients[1].cells[0][0].diagonal(), [-0.1, 0.0, 0.1], rtol=1e-14, atol=1e-18)

    def test_three_axes_with_single_points_on_the_second_and_third(self, spin_system_and_recorders):
        gradients = g2fplanck_module.g2fplanck(spin_system_and_recorders, {'dims': [1.0, 2.0, 4.0], 'npts': [3, 1, 1]})
        np.testing.assert_allclose(gradients[1].cells[0][1].diagonal(), [1.0], rtol=1e-14)
        np.testing.assert_allclose(gradients[2].cells[0][0].diagonal(), [2.0], rtol=1e-14)


class TestOrdinaryAxis:
    """An axis with several points runs from -0.5 to +0.5 of the sample."""

    def test_the_one_dimensional_diagonal_is_symmetric(self, spin_system_and_recorders):
        gradients = g2fplanck_module.g2fplanck(spin_system_and_recorders, {'dims': [1.0], 'npts': [5]})
        np.testing.assert_allclose(gradients[0].cells[0][0].diagonal(), [-0.5, -0.25, 0.0, 0.25, 0.5], atol=1e-18)


class TestAgainstMatlabOnARealSpinSystem:
    """g2fplanck.m in R2025b on one proton at 14.1 T, with nothing replaced, printed with %bx."""

    @pytest.fixture
    def proton_system(self):
        spin_sys = {'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}
        spin_system = create(spin_sys, {'zeeman': {'scalar': [1.0]}})
        return basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})

    def test_one_axis_with_one_point(self, proton_system):
        gradient = g2fplanck_module.g2fplanck(proton_system, {'dims': [2.0], 'npts': [1]})[0]
        value = struct.unpack('>d', bytes.fromhex('41afe4232d3451dd'))[0]
        np.testing.assert_array_equal(gradient.inflate().toarray(), np.diag([0.0, -value, 0.0, value]))

    def test_two_axes_with_a_single_point_on_the_first(self, proton_system):
        gradients = g2fplanck_module.g2fplanck(proton_system, {'dims': [0.1, 0.2], 'npts': [1, 3]})
        value_x = struct.unpack('>d', bytes.fromhex('4169834f575d0e4b'))[0]
        value_y = struct.unpack('>d', bytes.fromhex('4179834f575d0e4b'))[0]
        np.testing.assert_array_equal(gradients[0].inflate().toarray(), np.diag([0.0, -value_x, 0.0, value_x] * 3))
        expected_y = [0.0, value_y, 0.0, -value_y] + [0.0] * 4 + [0.0, -value_y, 0.0, value_y]
        np.testing.assert_array_equal(gradients[1].inflate().toarray(), np.diag(expected_y))


# An element of one proton's Zeeman superoperator at 14.1 T before the division: its quotient by 14.1 in one
# rounding is one ulp below its product with 1/14.1
ZEEMAN_ELEMENT = 3772066609.8908377
MAGNET = 14.1


def divided_hamiltonian(monkeypatch, zeeman_hamiltonian):
    """The per-tesla Hamiltonian that g2fplanck puts into its one-axis gradient, for a given Zeeman Hamiltonian."""
    monkeypatch.setattr(g2fplanck_module, 'assume', lambda spin_system, *args: spin_system)
    monkeypatch.setattr(g2fplanck_module, 'hamiltonian', lambda spin_system: (zeeman_hamiltonian, None))
    monkeypatch.setattr(g2fplanck_module, 'Polyadic', _RecordedPolyadic)
    gradients = g2fplanck_module.g2fplanck({'inter': {'magnet': MAGNET}}, {'dims': [1.0], 'npts': [3]})
    return gradients[0].cells[0][1]


class TestTheDivisionByTheMagnet:
    """Each stored real and imaginary part is divided by the magnet in one rounding, as MATLAB's / divides it."""

    def test_the_element_is_one_where_the_two_roundings_part(self):
        assert ZEEMAN_ELEMENT / MAGNET != ZEEMAN_ELEMENT * (1 / MAGNET)

    def test_a_sparse_complex_hamiltonian(self, monkeypatch):
        elements = np.array(
            [[complex(ZEEMAN_ELEMENT, -ZEEMAN_ELEMENT), 0], [0, complex(-ZEEMAN_ELEMENT, ZEEMAN_ELEMENT)]]
        )
        zeeman_hamiltonian = sps.csc_matrix(elements)
        per_tesla = divided_hamiltonian(monkeypatch, zeeman_hamiltonian)
        assert sps.issparse(per_tesla) and per_tesla.format == 'csc' and per_tesla.nnz == 2
        quotient = ZEEMAN_ELEMENT / MAGNET
        np.testing.assert_array_equal(per_tesla.toarray().real, [[quotient, 0.0], [0.0, -quotient]])
        np.testing.assert_array_equal(per_tesla.toarray().imag, [[-quotient, 0.0], [0.0, quotient]])

    def test_a_dense_complex_hamiltonian(self, monkeypatch):
        zeeman_hamiltonian = np.array([[complex(ZEEMAN_ELEMENT, ZEEMAN_ELEMENT), 0], [0, -ZEEMAN_ELEMENT]])
        per_tesla = divided_hamiltonian(monkeypatch, zeeman_hamiltonian)
        assert isinstance(per_tesla, np.ndarray) and per_tesla.dtype == np.complex128
        quotient = ZEEMAN_ELEMENT / MAGNET
        np.testing.assert_array_equal(per_tesla.real, [[quotient, 0.0], [0.0, -quotient]])
        np.testing.assert_array_equal(per_tesla.imag, [[quotient, 0.0], [0.0, 0.0]])

    def test_a_sparse_real_hamiltonian(self, monkeypatch):
        zeeman_hamiltonian = sps.csc_matrix(np.diag([ZEEMAN_ELEMENT, -ZEEMAN_ELEMENT]))
        per_tesla = divided_hamiltonian(monkeypatch, zeeman_hamiltonian)
        assert sps.issparse(per_tesla) and per_tesla.dtype == np.float64
        np.testing.assert_array_equal(per_tesla.toarray(), np.diag([ZEEMAN_ELEMENT / MAGNET, -ZEEMAN_ELEMENT / MAGNET]))

    def test_a_dense_real_hamiltonian(self, monkeypatch):
        zeeman_hamiltonian = np.diag([ZEEMAN_ELEMENT, -ZEEMAN_ELEMENT])
        per_tesla = divided_hamiltonian(monkeypatch, zeeman_hamiltonian)
        assert per_tesla.dtype == np.float64
        np.testing.assert_array_equal(per_tesla, np.diag([ZEEMAN_ELEMENT / MAGNET, -ZEEMAN_ELEMENT / MAGNET]))

    def test_an_infinite_imaginary_part_leaves_the_real_part_finite(self, monkeypatch):
        zeeman_hamiltonian = sps.csc_matrix(np.array([[complex(1.0, np.inf)]]))
        per_tesla = divided_hamiltonian(monkeypatch, zeeman_hamiltonian).toarray()
        assert per_tesla[0, 0].real == 1.0 / MAGNET
        assert per_tesla[0, 0].imag == np.inf

    def test_the_hamiltonian_handed_over_is_not_written_to(self, monkeypatch):
        zeeman_hamiltonian = sps.csc_matrix(np.array([[complex(ZEEMAN_ELEMENT, ZEEMAN_ELEMENT)]]))
        per_tesla = divided_hamiltonian(monkeypatch, zeeman_hamiltonian)
        assert per_tesla is not zeeman_hamiltonian
        np.testing.assert_array_equal(zeeman_hamiltonian.toarray(), [[complex(ZEEMAN_ELEMENT, ZEEMAN_ELEMENT)]])


def _correctly_rounded_quotients(numerators, denominator):
    """The doubles nearest the exact quotients, from rational arithmetic, with no float division anywhere."""
    exact_denominator = Fraction(float(denominator))
    return np.array([float(Fraction(float(numerator)) / exact_denominator) for numerator in numerators.ravel()])


class TestEveryStoredPartIsTheExactQuotientRounded:
    """Against rational arithmetic: each stored part of H/magnet is its exact quotient rounded once, as IEEE / is."""

    @pytest.mark.parametrize('magnet', [14.1, 9.4, 3.4, 0.33, 7.0])
    def test_a_random_sparse_complex_hamiltonian(self, monkeypatch, magnet):
        rng = np.random.default_rng(2026)
        dense = np.zeros((40, 40), dtype=complex)
        rows = rng.integers(0, 40, 300)
        cols = rng.integers(0, 40, 300)
        scales = 10.0 ** rng.uniform(-3, 10, 300)
        dense[rows, cols] = scales * (rng.standard_normal(300) + 1j * rng.standard_normal(300))
        zeeman_hamiltonian = sps.csc_matrix(dense)
        monkeypatch.setattr(g2fplanck_module, 'assume', lambda spin_system, *args: spin_system)
        monkeypatch.setattr(g2fplanck_module, 'hamiltonian', lambda spin_system: (zeeman_hamiltonian, None))
        monkeypatch.setattr(g2fplanck_module, 'Polyadic', _RecordedPolyadic)
        gradients = g2fplanck_module.g2fplanck({'inter': {'magnet': magnet}}, {'dims': [1.0], 'npts': [3]})
        per_tesla = gradients[0].cells[0][1].toarray()
        expected_real = _correctly_rounded_quotients(dense.real, magnet).reshape(dense.shape)
        expected_imag = _correctly_rounded_quotients(dense.imag, magnet).reshape(dense.shape)
        np.testing.assert_array_equal(per_tesla.real, expected_real)
        np.testing.assert_array_equal(per_tesla.imag, expected_imag)


class TestTheCallersParameters:
    """g2fplanck.m reads its parameters by value: the Python spelling of a scalar stays with the caller."""

    def test_a_bare_number_stays_a_bare_number(self, spin_system_and_recorders):
        parameters = {'dims': 2.0, 'npts': 3}
        g2fplanck_module.g2fplanck(spin_system_and_recorders, parameters)
        assert parameters == {'dims': 2.0, 'npts': 3}

    def test_a_bare_number_gives_what_a_list_of_one_gives(self, proton_real_system):
        by_number = g2fplanck_module.g2fplanck(proton_real_system, {'dims': 2.0, 'npts': 3})[0]
        by_list = g2fplanck_module.g2fplanck(proton_real_system, {'dims': [2.0], 'npts': [3]})[0]
        np.testing.assert_array_equal(by_number.inflate().toarray(), by_list.inflate().toarray())


@pytest.fixture
def proton_real_system():
    spin_sys = {'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}
    return basis(
        create(spin_sys, {'zeeman': {'scalar': [1.0]}}), {'formalism': 'sphten-liouv', 'approximation': 'none'}
    )
