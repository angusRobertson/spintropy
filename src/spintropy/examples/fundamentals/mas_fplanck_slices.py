"""
Comparison of explicitly sliced and Fokker-Planck MAS evolution
for single-crystal 13C CSA and 27Al quadrupolar systems. The 13C
calculation includes RF; the 27Al central transition includes the
third-order rotating-frame correction.

Syntax: mas_fplanck_slices()

Prints convergence metrics and fails if the two routes disagree.

Translated from mas_fplanck_slices.m

Calculation time: minutes

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from scipy.linalg import expm
from scipy.sparse.linalg import norm as spnorm

from spintropy import basis, create, eeqq2nqi, operator, rotor_stack, singlerot, spin, spinach_capture, state

# DIV: 24f2490f9fecf0ae7006aa
from spintropy.examples.fundamentals.fp_signal import fp_signal


def mas_fplanck_slices():
    """Sliced and Fokker-Planck MAS evolution of single-crystal 13C CSA and 27Al quadrupolar systems."""

    # 13C system specification
    sys = {}
    sys['magnet'] = 9.4
    sys['isotopes'] = ['13C']
    sys['parallel'] = ['processes', 1]
    sys['parprops'] = []
    inter = {}
    inter['zeeman'] = {}
    inter['zeeman']['eigs'] = [[-120, -25, 145]]
    inter['zeeman']['euler'] = [[0.4, 0.7, 0.2]]

    # Basis set
    bas = {}
    bas['formalism'] = 'zeeman-liouv'
    bas['approximation'] = 'none'

    # Spin system
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # MAS and RF parameters
    parameters = {}
    parameters['rate'] = 10000
    parameters['axis'] = [np.sqrt(2 / 3), 0, np.sqrt(1 / 3)]
    parameters['grid'] = 'single_crystal'
    parameters['spins'] = ['13C']
    parameters['offset'] = 0
    parameters['rframes'] = [['13C', 1]]
    parameters['rho0'] = state(spin_system, 'L+', '13C')
    parameters['coil'] = state(spin_system, 'Lz', '13C')
    parameters['ref_norm'] = spnorm(parameters['rho0']) * spnorm(parameters['coil'])
    parameters['rf_op'] = operator(spin_system, 'Lx', '13C')
    parameters['rf_amp'] = 2 * np.pi * 3500
    parameters['duration'] = 1 / parameters['rate']
    parameters['serial'] = True
    parameters['verbose'] = 0

    # Compare independent rotor-rank and slice-count refinements
    fp_csa, sl_csa = _compare_routes(spin_system, parameters, np.array([4, 6, 8, 10]), np.array([33, 65, 129]))
    _check_limit('13C CSA with RF', fp_csa, sl_csa, 1e-3)

    # 27Al quadrupolar system specification
    sys = {}
    inter = {}
    bas = {}
    sys['magnet'] = 2 * np.pi * 400e6 / spin('1H')[1]
    sys['isotopes'] = ['27Al']
    sys['parallel'] = ['processes', 1]
    sys['parprops'] = []
    inter['coupling'] = {}
    inter['coupling']['matrix'] = [[eeqq2nqi(3.2e6, 0.16, 5 / 2, [0, 0, 0])]]
    inter['zeeman'] = {}
    inter['zeeman']['eigs'] = [[-5, -5, 10]]
    inter['zeeman']['euler'] = [[0, 0, 0]]

    # Basis set
    bas['formalism'] = 'zeeman-liouv'
    bas['approximation'] = 'none'

    # Spin system
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # MAS parameters and central-transition observable
    parameters['spins'] = ['27Al']
    parameters['rframes'] = [['27Al', 3]]
    rho_ct = sps.csc_matrix(([1.0], ([2], [3])), shape=(6, 6))
    parameters['rho0'] = rho_ct.reshape((36, 1), order='F').tocsc()
    parameters['coil'] = parameters['rho0']
    parameters['ref_norm'] = spnorm(parameters['rho0']) * spnorm(parameters['coil'])
    parameters['rf_op'] = operator(spin_system, 'Lx', '27Al')
    parameters['rf_amp'] = 0

    # Resolve the third-order central-transition evolution on both routes
    fp_nqi, sl_nqi = _compare_routes(spin_system, parameters, np.array([3, 5, 7, 9]), np.array([17, 33, 65, 129]))
    _check_limit('27Al Q3 central transition', fp_nqi, sl_nqi, 1e-4)

    # Confirm that the third-order correction contributes
    parameters['max_rank'] = 1
    parameters['masframe'] = 'rotor'
    parameters['orientation'] = [0, 0, 0]
    third_gen, _ = rotor_stack(spin_system, parameters, 'labframe')
    parameters['rframes'] = [['27Al', 2]]
    second_gen, _ = rotor_stack(spin_system, parameters, 'labframe')
    q3_norm = np.linalg.norm(_full(third_gen[0] - second_gen[0]), 'fro')
    if not (q3_norm > 100 * np.spacing(np.linalg.norm(_full(third_gen[0]), 'fro'))):
        raise RuntimeError('The third-order quadrupolar correction was not resolved.')
    print('Third-order correction norm: %.9g rad/s' % q3_norm)
    print('MAS_FPLANCK_SLICES_SUCCESS')

    # Record the outputs for parity comparison
    spinach_capture(fp_csa=fp_csa, sl_csa=sl_csa, fp_nqi=fp_nqi, sl_nqi=sl_nqi, q3_norm=q3_norm)


def _compare_routes(spin_system, parameters, rotor_ranks, slice_counts):
    """Compare phase-space propagation with a midpoint rotor stack."""

    # Local copy of the parameters
    # KEEP: f469aa2667d059bf68a28a
    parameters = dict(parameters)

    # Propagate a single-crystal phase delta with the FP rotor generator
    fp_sig = np.zeros(rotor_ranks.size, dtype=complex)
    for rank_idx in range(rotor_ranks.size):
        parameters['max_rank'] = rotor_ranks[rank_idx]
        fp_sig[rank_idx] = singlerot(spin_system, fp_signal, parameters, 'labframe')
        print('FP rank %d: %.9g%+.9gi' % (rotor_ranks[rank_idx], np.real(fp_sig[rank_idx]), np.imag(fp_sig[rank_idx])))

    # Traverse midpoint slices toward decreasing phase as in the FP generator
    sl_sig = np.zeros(slice_counts.size, dtype=complex)
    for slice_idx in range(slice_counts.size):
        slice_count = slice_counts[slice_idx]
        parameters['max_rank'] = (slice_count - 1) / 2
        parameters['orientation'] = [0, 0, -np.pi / slice_count]
        parameters['masframe'] = 'rotor'
        liouv_stack, _ = rotor_stack(spin_system, parameters, 'labframe')
        rho = parameters['rho0']
        for step_idx in range(slice_count):
            rotor_idx = (-step_idx) % slice_count
            rho = (
                expm(
                    -1j
                    * _full(liouv_stack[rotor_idx] + parameters['rf_amp'] * parameters['rf_op'])
                    * (parameters['duration'] / slice_count)
                )
                @ rho
            )
        # DIV: 2a2e8488ef0072c2c50d85
        sl_sig[slice_idx] = (parameters['coil'].conj().T @ rho)[0, 0] / parameters['ref_norm']
        print('Slices %d: %.9g%+.9gi' % (slice_count, np.real(sl_sig[slice_idx]), np.imag(sl_sig[slice_idx])))

    return fp_sig, sl_sig


def _check_limit(label, fp_sig, sl_sig, tolerance):
    """Require both independent refinements to meet a normalised-signal tolerance."""

    # Test the last refinement and the cross-route complex-signal difference
    fp_step = abs(fp_sig[-1] - fp_sig[-2])
    sl_step = abs(sl_sig[-1] - sl_sig[-2])
    route_gap = abs(fp_sig[-1] - sl_sig[-1])
    print('%s: FP step %.6g, slice step %.6g, gap %.6g' % (label, fp_step, sl_step, route_gap))
    if not (
        np.all(np.isfinite([fp_step, sl_step, route_gap]))
        and fp_step < tolerance / 2
        and sl_step < tolerance / 2
        and route_gap < tolerance
    ):
        raise RuntimeError('%s MAS routes have not converged to the same signal.' % label)


def _full(matrix):
    """Dense array of a sparse or dense matrix, as full() returns it."""

    # Densify a sparse matrix, and read a dense one as an array
    # DIV: fdc85d8e1aeafc8b82f2c4
    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


if __name__ == '__main__':
    mas_fplanck_slices()
