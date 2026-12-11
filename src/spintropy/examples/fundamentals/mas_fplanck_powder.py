"""
Comparison of powder-averaged sliced and Fokker-Planck MAS
evolution for a 13C spin with CSA and transverse RF. Both routes
use the same weighted Lebedev crystallite grid.

Syntax: mas_fplanck_powder()

Checks rotor rank, slice count, rotor phase, and powder grid.

Translated from mas_fplanck_powder.m

Calculation time: minutes

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import os

import numpy as np
import scipy.sparse as sps
from scipy.linalg import expm

from spintropy import basis, create, matload, operator, rotor_stack, singlerot, spinach_capture, state

# DIV: ac75fb0a738e980bfc3dc1
from spintropy.examples.fundamentals.fp_powder_signal import fp_powder_signal


def mas_fplanck_powder():
    """Powder-averaged sliced and Fokker-Planck MAS evolution of a 13C spin with CSA and RF."""

    # System specification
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
    spin_system['sys']['output'] = 'hush'

    # MAS and RF parameters
    parameters = {}
    parameters['rate'] = 10000
    parameters['axis'] = [np.sqrt(2 / 3), 0, np.sqrt(1 / 3)]
    parameters['grid'] = 'leb_2ang_rank_5'
    parameters['spins'] = ['13C']
    parameters['offset'] = 0
    parameters['rframes'] = [['13C', 1]]
    parameters['rho0'] = state(spin_system, 'L+', '13C')
    parameters['coil'] = parameters['rho0']
    # DIV: 2fc8228be14357dceb9281
    parameters['ref_norm'] = (parameters['coil'].conj().T @ parameters['rho0'])[0, 0]
    parameters['rf_op'] = operator(spin_system, 'Lx', '13C')
    parameters['rf_amp'] = 2 * np.pi * 3500
    parameters['duration'] = 1 / parameters['rate']
    parameters['serial'] = True
    parameters['verbose'] = 0

    # Fokker-Planck rotor-rank convergence
    rotor_ranks = np.array([6, 8])
    fp_sig = np.zeros(rotor_ranks.size, dtype=complex)
    for rank_idx in range(rotor_ranks.size):
        parameters['max_rank'] = rotor_ranks[rank_idx]
        fp_sig[rank_idx] = singlerot(spin_system, fp_powder_signal, parameters, 'labframe')
        print(
            'Powder FP rank %d: %.9g%+.9gi'
            % (rotor_ranks[rank_idx], np.real(fp_sig[rank_idx]), np.imag(fp_sig[rank_idx]))
        )

    # Sliced propagation and rotor-phase convergence
    slice_counts = np.array([33, 65])
    phase_counts = np.array([7, 13])
    sl_sig = np.zeros((slice_counts.size, phase_counts.size), dtype=complex)
    for slice_idx in range(slice_counts.size):
        for phase_idx in range(phase_counts.size):
            sl_sig[slice_idx, phase_idx] = _sliced_powder_signal(
                spin_system, parameters, slice_counts[slice_idx], phase_counts[phase_idx]
            )
            print(
                'Powder slices %d phases %d: %.9g%+.9gi'
                % (
                    slice_counts[slice_idx],
                    phase_counts[phase_idx],
                    np.real(sl_sig[slice_idx, phase_idx]),
                    np.imag(sl_sig[slice_idx, phase_idx]),
                )
            )

    # Powder quadrature convergence
    parameters['grid'] = 'leb_2ang_rank_11'
    fp_fine = singlerot(spin_system, fp_powder_signal, parameters, 'labframe')
    grid_step = abs(fp_fine - fp_sig[-1])

    # Comparison of the two simulation routes
    fp_step = abs(fp_sig[-1] - fp_sig[-2])
    sl_step = abs(sl_sig[-1, -1] - sl_sig[-2, -1])
    phase_step = abs(sl_sig[-1, -1] - sl_sig[-1, -2])
    route_gap = abs(fp_sig[-1] - sl_sig[-1, -1])
    print('Powder CSA: FP step %.6g, slice step %.6g, ' % (fp_step, sl_step), end='')
    print('phase step %.6g, grid step %.6g, gap %.6g' % (phase_step, grid_step, route_gap))
    tolerance = 0.002
    if not (
        np.all(np.isfinite([fp_step, sl_step, phase_step, grid_step, route_gap]))
        and fp_step < tolerance / 2
        and sl_step < tolerance / 2
        and phase_step < tolerance / 2
        and grid_step < tolerance
        and route_gap < tolerance
    ):
        raise RuntimeError('Powder-averaged MAS routes did not converge.')
    print('MAS_FPLANCK_POWDER_SUCCESS')

    # Record the outputs for parity comparison
    spinach_capture(fp_sig=fp_sig, sl_sig=sl_sig, fp_fine=fp_fine)


def _sliced_powder_signal(spin_system, parameters, slice_count, phase_count):
    """Build the sliced propagator for each crystallite and rotor start phase."""

    # Local copy of the parameters
    # KEEP: 33de4b1a78565b73bad343
    parameters = dict(parameters)

    # Load the common powder grid and configure single-crystal rotor stacks
    powder_grid = matload(os.path.join(spin_system['sys']['root_dir'], 'kernel', 'grids', parameters['grid']))
    parameters['grid'] = 'single_crystal'
    parameters['masframe'] = 'rotor'
    parameters['max_rank'] = (slice_count - 1) / 2

    # Average rotor start phases for each weighted crystallite
    signal = 0
    for crystal_idx in range(powder_grid['weights'].size):
        crystal_signal = 0
        for phase_idx in range(phase_count):
            rotor_phase = 2 * np.pi * phase_idx / phase_count

            # Build the phase-shifted midpoint rotor stack
            parameters['orientation'] = [
                powder_grid['alphas'].ravel(order='F')[crystal_idx] + rotor_phase - np.pi / slice_count,
                powder_grid['betas'].ravel(order='F')[crystal_idx],
                powder_grid['gammas'].ravel(order='F')[crystal_idx],
            ]
            liouv_stack, _ = rotor_stack(spin_system, parameters, 'labframe')

            # Propagate towards decreasing rotor phase
            rho = parameters['rho0']
            for slice_idx in range(slice_count):
                rotor_idx = (-slice_idx) % slice_count
                rho = (
                    expm(
                        -1j
                        * _full(liouv_stack[rotor_idx] + parameters['rf_amp'] * parameters['rf_op'])
                        * (parameters['duration'] / slice_count)
                    )
                    @ rho
                )

            # Accumulate the rotor-phase signal
            # DIV: 29894ba995ac8934b6b174
            crystal_signal = crystal_signal + (parameters['coil'].conj().T @ rho)[0, 0] / phase_count

        # Apply the crystallite weight
        signal = signal + powder_grid['weights'].ravel(order='F')[crystal_idx] * crystal_signal / parameters['ref_norm']

    return signal


def _full(matrix):
    """Dense array of a sparse or dense matrix, as full() returns it."""

    # Densify a sparse matrix, and read a dense one as an array
    # DIV: 356e5b6695fb037edde426
    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


if __name__ == '__main__':
    mas_fplanck_powder()
