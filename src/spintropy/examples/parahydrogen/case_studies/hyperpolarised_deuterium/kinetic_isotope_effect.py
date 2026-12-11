"""
Evolution of state populations under ortho-deuterium bubbling in the
presence of a parahydrogenation catalyst. Bubbling is followed by a
45-degree pulse and acquisition. Paper link to follow in due course.

Translated from kinetic_isotope_effect.m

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
    DeutPairOutputs,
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
    operator,
    relaxan,
    relaxation,
    scale_figure,
    spinach_capture,
    step,
    unit_state,
)
from spintropy.kernel.backend import is_gpu, to_cpu, to_gpu

import matplotlib.pyplot as plt


def kinetic_isotope_effect():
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
    S, T, Q, Tc, Qc = deut_pair(spin_system, 0, 1, n_outputs=DeutPairOutputs.QUINTET_COHERENCES)

    # Initial spin state: nothing
    rho0 = unit_state(spin_system)

    # Detection: all relevant states, traceless
    # DIV: 8041a19294e717eecfa29d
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
    # DIV: 910dde123825a9225e792e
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
    # DIV: e3015d5f9954124cdbcccd
    traj_b = evolution(spin_system, LF, [], traj_a[:, -1:], 0.03, 1000, 'trajectory')

    # Stack the two trajectories side by side
    # DIV: 155ac94b7370328efa59b1
    traj_ab = _horzcat([traj_a, traj_b])

    # Project out observables
    obs = coils.conj().T @ traj_ab

    # Time axis for both stages
    time_axis = np.concatenate([np.linspace(0, 7, 1001), np.linspace(0, 30, 1001) + 7])

    # Plotting
    kfigure()
    scale_figure(np.array([1.75, 0.75]))
    plt.subplot(1, 2, 1)
    plt.plot(time_axis, np.real(_dense(obs[[0, 1, 2, 4, 5, 6], :])).T)
    kxlabel('time, seconds')
    _xlim_tight()
    _ylim_padded()
    kylabel('spin state coefficient, a.u.')
    kgrid()
    klegend([r'$S$', r'$T_{\pm1}$', r'$T_{0}$', r'$Q_{\pm2}$', r'$Q_{\pm1}$', r'$Q_{0}$'])

    # Assemble the coils array
    coils = sps.hstack([Tc[1], Qc[2], Qc[3]], format='lil')
    coils[0, :] = 0
    coils = coils.tocsc()

    # 45-degree pulse on deuterium
    Dy = operator(spin_system, 'Ly', '2H')
    traj = step(spin_system, Dy, traj_ab, np.pi / 4)

    # Observables, projected where the trajectory is and gathered for the plot
    # DIV: babb309a495a0079c1775d
    coils = to_gpu(coils) if is_gpu(traj) else coils
    obs = to_cpu(coils.conj().T @ traj)

    # Plotting
    plt.subplot(1, 2, 2)
    plt.plot(time_axis, np.real(_dense(obs)).T)
    kxlabel('time, seconds')
    _xlim_tight()
    _ylim_padded()
    kylabel('spin state coefficient, a.u.')
    kgrid()
    klegend([r'$T_{1} \rightarrow T_{0}$', r'$Q_{1} \rightarrow Q_{0}$', r'$Q_{2} \rightarrow Q_{1}$'])
    plt.show()

    spinach_capture(time_axis=time_axis, obs=obs)


def _horzcat(blocks):
    """Horizontal concatenation that keeps the blocks' storage type."""

    # DIV: 0cf211a561bef8ee4a80cb

    # A sparse block makes the result sparse
    if any(sps.issparse(block) for block in blocks):
        return sps.hstack(blocks, format='csc')

    # Full blocks give a full result
    return np.hstack(blocks)


def _dense(matrix):
    """Dense array view of a matrix that may have arrived sparse."""

    # DIV: 1894827bbd1dc3ab7380c2

    # Sparse matrices need an explicit conversion before matplotlib sees them
    if sps.issparse(matrix):
        return np.asarray(matrix.todense())

    return np.asarray(matrix)


def _xlim_tight(ax=None):
    """MATLAB xlim('tight'): x limits set to the exact data range."""

    # DIV: c96d6b3fb86d3d54112246

    # Use current axes if none provided
    if ax is None:
        ax = plt.gca()

    # A zero x margin is what makes an autoscale tight
    ax.set_xmargin(0.0)


def _ylim_padded(ax=None):
    """MATLAB ylim('padded'): y limits set to the data range plus a thin margin."""

    # DIV: c883dd5f6f16dca402c01b

    # Use current axes if none provided
    if ax is None:
        ax = plt.gca()

    # Pad each y limit by 7% of the data range
    ax.set_ymargin(0.07)


if __name__ == '__main__':
    kinetic_isotope_effect()
