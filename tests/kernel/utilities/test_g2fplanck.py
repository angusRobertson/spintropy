"""Tests for kernel/utilities/g2fplanck.py.

MATLAB's linspace(-0.5, 0.5, 1) returns +0.5, where np.linspace(-0.5, 0.5, 1) returns -0.5, so a gradient
axis with a single grid point has the opposite sign. The Zeeman Hamiltonian and the polyadic container are
replaced by recorders, so that what is checked is the diagonal that g2fplanck builds for each axis.

Coverage: SCOPE31-PARTIAL - this pins the gradient diagonals for one, two and three axes.
"""

from __future__ import annotations

import importlib
import struct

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
        value = struct.unpack('>d', bytes.fromhex('41afe4232deca3d4'))[0]
        np.testing.assert_array_equal(gradient.inflate().toarray(), np.diag([0.0, -value, 0.0, value]))

    def test_two_axes_with_a_single_point_on_the_first(self, proton_system):
        gradients = g2fplanck_module.g2fplanck(proton_system, {'dims': [0.1, 0.2], 'npts': [1, 3]})
        value_x = struct.unpack('>d', bytes.fromhex('4169834f57f08310'))[0]
        value_y = struct.unpack('>d', bytes.fromhex('4179834f57f08310'))[0]
        np.testing.assert_array_equal(gradients[0].inflate().toarray(), np.diag([0.0, -value_x, 0.0, value_x] * 3))
        expected_y = [0.0, value_y, 0.0, -value_y] + [0.0] * 4 + [0.0, -value_y, 0.0, value_y]
        np.testing.assert_array_equal(gradients[1].inflate().toarray(), np.diag(expected_y))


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
