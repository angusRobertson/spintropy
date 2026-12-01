"""By-value parity tests for kernel/residual.py.

`residual.m` is declared `function spin_system=residual(spin_system)`. MATLAB
passes the struct by value, so every tensor the function replaces is replaced
in its own copy and the caller's struct is untouched. `residual()` must not
write the replacements into the caller's `zeeman['matrix']` list and
`coupling['matrix']` row lists, and `liquid()` could not contain such a write
-- `assume()` copies the enclosing dicts but never the `matrix` lists -- so
after `liquid(..., needs=['rdc'])` the user's `spin_system` would hold
weak-order residuals, couplings under the cutoff would become `None`, and a
second `liquid()` call would residualise the residuals: each anisotropy scaled
by the order matrix again, which is not what MATLAB computes.

The expected values are a MATLAB R2026a measurement, on a
hand-built two-spin struct that never reaches `create()` (its inputs are
`_hand_built()` below). `fprintf` prints a matrix column-major, so the rows
below are compared against `ravel(order='F')`:

    RES caller_c12 10 1 2 1 -5 3 2 3 -5
    RES out_z1 6.0012266666666667 0 0 0 6.0012266666666667 0 0 0 5.9975466666666666
    RES out_z2_empty 1
    RES out_c12 -0.0051999999999999998 0 0 0 -0.0051999999999999998 0 0 0 0.0104
    RES out_c21_empty 1
    RES second_call_same_z1 1
    RES second_call_same_c12 1
    RES twice_c12_empty 1
    RES twice_z1 5.9999963200000002 0 0 0 5.9999963200000002 0 0 0 6.0000073599999997

Coverage: SCOPE31-PARTIAL -- this pins the by-value contract and the values
of one single-part system. It does not cover several chemical subsystems, each
with its own order matrix.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create, liquid, residual

# The order matrix of the probe: traceless and symmetric, with off-diagonals
ORDER_MATRIX = np.array([[1e-3, 4e-4, -2e-4], [4e-4, 2e-3, 1e-4], [-2e-4, 1e-4, -3e-3]])

# MATLAB R2026a, residual(ss): the Zeeman tensor of spin 1 (column-major)
MATLAB_OUT_Z1 = np.array([6.0012266666666667, 0, 0, 0, 6.0012266666666667, 0, 0, 0, 5.9975466666666666])

# MATLAB R2026a, residual(ss): the coupling tensor {1,2} (column-major)
MATLAB_OUT_C12 = np.array([-0.0051999999999999998, 0, 0, 0, -0.0051999999999999998, 0, 0, 0, 0.0104])

# MATLAB R2026a, residual(residual(ss)): the Zeeman tensor of spin 1 (column-major)
MATLAB_TWICE_Z1 = np.array([5.9999963200000002, 0, 0, 0, 5.9999963200000002, 0, 0, 0, 6.0000073599999997])


def _hand_built() -> dict:
    """The probe's struct, rebased to 0-based spin indices."""

    return {
        'sys': {'output': 'hush'},
        'chem': {'parts': [[0, 1]]},
        'tols': {'inter_cutoff': 1e-3},
        'inter': {
            'order_matrix': [ORDER_MATRIX.copy()],
            'zeeman': {'matrix': [np.array([[5, 0.3, -0.1], [0.3, 6, 0.2], [-0.1, 0.2, 7]]), None]},
            'coupling': {
                'matrix': [
                    [None, np.array([[10.0, 1, 2], [1, -5, 3], [2, 3, -5]])],
                    [1e-3 * np.eye(3), None],
                ]
            },
        },
    }


def _rdc_twospin() -> dict:
    """`examples/liquid_crystals/rdc_twospin.py`'s system, through create() and basis()."""

    sys = {'magnet': 5.9, 'isotopes': ['1H', '13C'], 'output': 'hush'}
    inter = {
        'zeeman': {'scalar': [5.0, 65.0]},
        'coupling': {'scalar': [[None, 140], [None, None]]},
        'coordinates': [[0.0, 0.0, 0.0], [0.6, 0.7, 0.8]],
        'order_matrix': [np.diag([1e-3, 2e-3, -3e-3])],
    }
    return basis(create(sys, inter), {'formalism': 'sphten-liouv', 'approximation': 'none'})


class TestTheValuesMatchMatlab:
    """What `residual.m` returns for the probe's struct."""

    def test_the_zeeman_tensor_is_its_weak_order_residual(self):
        out = residual(_hand_built())
        np.testing.assert_allclose(
            out['inter']['zeeman']['matrix'][0].ravel(order='F'), MATLAB_OUT_Z1, rtol=1e-14, atol=1e-15
        )

    def test_an_empty_zeeman_tensor_stays_empty(self):
        assert residual(_hand_built())['inter']['zeeman']['matrix'][1] is None

    def test_the_coupling_tensor_is_its_weak_order_residual(self):
        out = residual(_hand_built())
        np.testing.assert_allclose(
            out['inter']['coupling']['matrix'][0][1].ravel(order='F'), MATLAB_OUT_C12, rtol=1e-14, atol=1e-17
        )

    def test_a_coupling_under_the_cutoff_is_dropped(self):
        """`norm(1e-3*eye(3),2)` is below `2*pi*1e-3`, so `residual.m`'s cutoff test empties it."""

        assert residual(_hand_built())['inter']['coupling']['matrix'][1][0] is None

    def test_residualising_the_output_again_matches_matlab(self):
        """`residual(residual(ss))` is a legitimate call in MATLAB; it is not a no-op."""

        twice = residual(residual(_hand_built()))
        np.testing.assert_allclose(
            twice['inter']['zeeman']['matrix'][0].ravel(order='F'), MATLAB_TWICE_Z1, rtol=1e-14, atol=1e-15
        )
        assert twice['inter']['coupling']['matrix'][0][1] is None


class TestTheCallersSpinSystemIsLeftAlone:
    """`residual.m` replaces tensors in its own by-value copy only."""

    def test_the_callers_zeeman_tensors_are_untouched(self):
        spin_system = _hand_built()
        before = copy.deepcopy(spin_system['inter']['zeeman']['matrix'])
        residual(spin_system)
        np.testing.assert_array_equal(spin_system['inter']['zeeman']['matrix'][0], before[0])
        assert spin_system['inter']['zeeman']['matrix'][1] is None

    def test_the_callers_coupling_tensors_are_untouched(self):
        """MATLAB: `caller_c12` is still `10 1 2 1 -5 3 2 3 -5` and `caller_c21` is still `1e-3*eye(3)`."""

        spin_system = _hand_built()
        before = copy.deepcopy(spin_system['inter']['coupling']['matrix'])
        residual(spin_system)
        np.testing.assert_array_equal(spin_system['inter']['coupling']['matrix'][0][1], before[0][1])
        np.testing.assert_array_equal(spin_system['inter']['coupling']['matrix'][1][0], before[1][0])

    def test_a_second_call_on_the_same_input_gives_the_same_answer(self):
        """MATLAB: `second_call_same_z1 1` and `second_call_same_c12 1`."""

        spin_system = _hand_built()
        first = residual(spin_system)
        second = residual(spin_system)
        np.testing.assert_array_equal(second['inter']['zeeman']['matrix'][0], first['inter']['zeeman']['matrix'][0])
        np.testing.assert_array_equal(
            second['inter']['coupling']['matrix'][0][1], first['inter']['coupling']['matrix'][0][1]
        )
        np.testing.assert_allclose(
            second['inter']['zeeman']['matrix'][0].ravel(order='F'), MATLAB_OUT_Z1, rtol=1e-14, atol=1e-15
        )

    def test_the_output_does_not_share_its_tensor_lists_with_the_input(self):
        spin_system = _hand_built()
        out = residual(spin_system)
        assert out['inter']['zeeman']['matrix'] is not spin_system['inter']['zeeman']['matrix']
        assert out['inter']['coupling']['matrix'] is not spin_system['inter']['coupling']['matrix']
        for row_out, row_in in zip(out['inter']['coupling']['matrix'], spin_system['inter']['coupling']['matrix']):
            assert row_out is not row_in


class TestLiquidRdcIsRepeatable:
    """`liquid.m` calls `residual` on liquid's own copy; two calls agree."""

    @staticmethod
    def _hamiltonian(spin_system: dict) -> np.ndarray:
        parameters = {'spins': ['13C', '1H'], 'offset': [4250, 1200], 'needs': ['rdc']}
        H = liquid(spin_system, lambda spin_system, parameters, H, R, K: H, parameters, 'nmr')
        return H.toarray() if sps.issparse(H) else np.asarray(H)

    def test_the_callers_coupling_tensor_survives_liquid(self):
        spin_system = _rdc_twospin()
        before = spin_system['inter']['coupling']['matrix'][0][1].copy()
        self._hamiltonian(spin_system)
        np.testing.assert_array_equal(spin_system['inter']['coupling']['matrix'][0][1], before)

    def test_a_second_liquid_call_builds_the_same_hamiltonian(self):
        spin_system = _rdc_twospin()
        first = self._hamiltonian(spin_system)
        second = self._hamiltonian(spin_system)
        np.testing.assert_array_equal(second, first)


def test_a_missing_order_matrix_is_refused():
    """`residual.m`'s grumble refuses a missing order matrix."""

    spin_system = _hand_built()
    del spin_system['inter']['order_matrix']
    with pytest.raises(ValueError, match='order matrix'):
        residual(spin_system)
