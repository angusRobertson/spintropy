"""
Evolution of state populations under ortho-deuterium bubbling in the
presence of a parahydrogenation catalyst. No pulses, just evolution.
Paper link to follow in due course.

Translated from just_bubbling.m

MATLAB implementation author(s):

    thhu@mpinat.mpg.de
    anakin.aden@mpinat.mpg.de
    denismoll@hotmail.de
    julius.matz@mpinat.mpg.de
    stefan.gloeggler@mpinat.mpg.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import (
    assume,
    basis,
    create,
    deut_pair,
    evolution,
    hamiltonian,
    kfigure,
    kgrid,
    kinetics,
    klegend,
    kxlabel,
    kylabel,
    magpump,
    relaxan,
    relaxation,
    scale_figure,
    spinach_capture,
    unit_state,
)

import matplotlib.pyplot as plt
from matplotlib.axes import Axes


def just_bubbling():
    """State populations under ortho-deuterium bubbling with a parahydrogenation catalyst."""

    # Spin system
    sys = {}
    sys['isotopes'] = ['2H', '2H', '2H', '2H']

    # Experimental chemical shifts
    inter = {}
    inter['zeeman'] = {'scalar': [4.55, 4.55, -13.5, -16.5]}

    # Experimental J-couplings
    inter['coupling'] = {'scalar': [[None] * 4 for _ in range(4)]}
    inter['coupling']['scalar'][0][1] = 12.0
    inter['coupling']['scalar'][2][3] = 0.24

    # NQI tensors from a DFT calculation
    inter['coupling']['matrix'] = [[None] * 4 for _ in range(4)]
    # fmt: off
    inter['coupling']['matrix'][2][2] = 1e3 * np.array([[108.2,   0.1,  28.1],
                                                        [  0.1, -55.6,   4.5],
                                                        [ 28.1,   4.5, -52.6]])
    inter['coupling']['matrix'][3][3] = 1e3 * np.array([[-55.2,   8.1, -14.5],
                                                        [  8.1,  -6.3, -73.9],
                                                        [-14.5, -73.9,  61.5]])
    # fmt: on

    # Cartesian coordinates, DFT calculation, none for D2
    inter['coordinates'] = [None, None, [-1.98, 0.45, -0.55], [-0.25, 1.33, -1.65]]

    # Kinetics
    inter['chem'] = {}
    inter['chem']['parts'] = [[0, 1], [2, 3]]
    inter['chem']['rates'] = [[-1, 5000], [1, -5000]]
    inter['chem']['concs'] = [1, 0]

    # Magnet field
    sys['magnet'] = 7.05

    # Simulation formalism
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Relaxation theory
    inter['relaxation'] = ['redfield', 't1_t2']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'secular'
    inter['tau_c'] = [1e-12, 400e-12]
    inter['r1_rates'] = [0.04, 0.04, 0, 0]
    inter['r2_rates'] = [8.00, 8.00, 0, 0]

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Relaxation analysis
    relaxan(spin_system)

    # Pertinent spin states and coherences
    S, T, Q, _, _ = deut_pair(spin_system, 0, 1)

    # Initial spin state: nothing
    rho0 = unit_state(spin_system)

    # Detection: all relevant states, traceless
    # DIV: b266e6adfe6feace563f0f
    coils = sps.hstack([S, T[0], T[1], T[2], Q[0], Q[1], Q[2], Q[3], Q[4]], format='lil')
    coils[0, :] = 0
    coils = coils.tocsc()

    # Assumptions
    spin_system = assume(spin_system, 'nmr')

    # Evolution generators
    H, _ = hamiltonian(spin_system)
    R = relaxation(spin_system)

    # Free kinetics
    KF = kinetics(spin_system)

    # Kinetics with bubbling (a guess, needs proper rate)
    # DIV: 95f9e9cce00030940fb914
    pumped_state = sps.lil_matrix(S + Q[0] + Q[1] + Q[2] + Q[3] + Q[4])
    pumped_state[0, 0] = 0
    KB = magpump(spin_system, KF, pumped_state.tocsc(), 1e-1)

    # Assemble the Liouvillian for free evolution
    LF = H + 1j * R + 1j * KF

    # Assemble the Liouvillian for evolution with bubbling
    LB = H + 1j * R + 1j * KB

    # Run the bubbling for 7 seconds
    traj_a = evolution(spin_system, LB, [], rho0, 0.007, 1000, 'trajectory')

    # Free evolution for 30 seconds
    # DIV: 76a17a9ab1394e3053607e
    traj_b = evolution(spin_system, LF, [], traj_a[:, -1:], 0.03, 1000, 'trajectory')

    # Project out observables
    # DIV: dc5c38c266339982d7a7be
    obs = coils.conj().T @ _horzcat([traj_a, traj_b])

    # Time axis for both stages
    time_axis = np.concatenate([np.linspace(0, 7, 1001), np.linspace(0, 30, 1001) + 7])

    # Plotting
    kfigure()
    scale_figure(np.array([1.00, 0.75]))
    plt.plot(time_axis, np.real(_dense(obs[[0, 1, 2, 4, 5, 6], :])).T)
    kxlabel('time, seconds')
    _xlim_tight()
    _ylim_padded()
    kylabel('spin state coefficient, a.u.')
    kgrid()
    klegend([r'$S$', r'$T_{\pm1}$', r'$T_{0}$', r'$Q_{\pm2}$', r'$Q_{\pm1}$', r'$Q_{0}$'])
    plt.show()

    spinach_capture(time_axis=time_axis, obs=obs)


def _horzcat(blocks: list[np.ndarray | sps.spmatrix]) -> np.ndarray | sps.spmatrix:
    """Horizontal concatenation that keeps the blocks' storage type."""

    # DIV: 2d238eeb23a8d33a14281a

    # A sparse block makes the result sparse
    if any(sps.issparse(block) for block in blocks):
        return sps.hstack(blocks, format='csc')

    # Full blocks give a full result
    return np.hstack(blocks)


def _dense(matrix: np.ndarray | sps.spmatrix) -> np.ndarray:
    """Dense array view of a matrix that may have arrived sparse."""

    # DIV: 6929078d11f66679303bc4

    # Sparse matrices need an explicit conversion before matplotlib sees them
    if sps.issparse(matrix):
        return np.asarray(matrix.todense())

    return np.asarray(matrix)


def _xlim_tight(ax: Axes | None = None) -> None:
    """MATLAB xlim('tight'): x limits set to the exact data range."""

    # DIV: 686fb3c9b90bdc3c8a689e

    # Use the current axes if none provided
    if ax is None:
        ax = plt.gca()

    # A zero x margin is what makes an autoscale tight
    ax.set_xmargin(0.0)


def _ylim_padded(ax: Axes | None = None) -> None:
    """MATLAB ylim('padded'): y limits set to the data range plus a thin margin."""

    # DIV: 9dc6ef8b94b4730a19bcfd

    # Use the current axes if none provided
    if ax is None:
        ax = plt.gca()

    # Pad each y limit by 7% of the data range
    ax.set_ymargin(0.07)


if __name__ == '__main__':
    just_bubbling()
