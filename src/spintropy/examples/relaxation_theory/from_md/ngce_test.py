"""
Test of the numerical integral route to the Redfield relaxation
superoperator against the analytical results for isotropic rota-
tional diffusion.

Translated from ngce_test.m

Calculation time: minutes.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    jpresteg@uga.edu

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sps
from matplotlib.axes import Axes

from spintropy import (
    assume,
    basis,
    create,
    hamiltonian,
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    ngce,
    parfor,
    relaxation,
    rwalk,
    spinach_capture,
)
from spintropy.examples.relaxation_theory.from_md.frame_hamiltonian import frame_hamiltonian


def ngce_test():
    """NGCE vs analytical Redfield relaxation superoperator test."""

    # System specification
    sys = {'magnet': 9.4, 'isotopes': ['1H', '13C']}
    inter = {'coordinates': [np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.02])]}

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'labframe'
    inter['tau_c'] = [1.0e-10]

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Get Redfield relaxation matrix
    R_red = np.real(relaxation(spin_system))

    # Get lab frame Hamiltonian components
    H0, Q = hamiltonian(assume(spin_system, 'labframe'), compute_aniso=True)

    # Get a random walk on a sphere
    tau_c = inter['tau_c'][0]
    dt = tau_c / 25
    eulers = rwalk(100000, tau_c, dt)

    # Get Hamiltonian trajectory
    H1 = [None] * eulers.shape[0]
    # KEEP: e112548836f07c8869ffa3
    H1[:] = parfor(frame_hamiltonian, range(eulers.shape[0]), (Q, eulers), chunksize=64)

    # Compute the relaxation matrix using GCE
    R_gce, dR_gce = ngce(spin_system, H0, H1, dt, tau_c, 1e-3, calc_err=True)

    # Get the answers to the user
    print('Relaxation superoperator, analytical')
    print(_dense(R_red))
    print('Relaxation superoperator, numerical ')
    print(_dense(R_gce))
    print('Relaxation superoperator, STD(mean) ')
    print(_dense(dR_gce))

    # Get relaxation rates
    gce_rates_stdm = dR_gce.diagonal()
    gce_rates = R_gce.diagonal()
    red_rates = R_red.diagonal()

    # Draw a diagonal straight line
    min_rate = min(np.min(gce_rates), np.min(red_rates))
    max_rate = max(np.max(gce_rates), np.max(red_rates))
    kfigure()
    plt.plot([min_rate, max_rate], [min_rate, max_rate], 'b-')

    # Plot 95% confidence bands for the rates
    plt.errorbar(gce_rates, red_rates, xerr=2 * gce_rates_stdm, linestyle='none', marker='o', color='r')
    _xlim_padded()
    _ylim_padded()
    kgrid()
    kxlabel('numerical relaxation rates')
    kylabel('analytical relaxation rates')

    plt.show()

    spinach_capture(red_rates=red_rates, R_red=R_red, max_rate=max_rate)


def _dense(matrix: np.ndarray | sps.spmatrix) -> np.ndarray:
    """Dense array view of a matrix that may have arrived sparse."""

    # DIV: cf663880ce5373c6bb0501

    # Sparse matrices need an explicit conversion before they can be printed
    if sps.issparse(matrix):
        return np.asarray(matrix.todense())

    return np.asarray(matrix)


def _xlim_padded(ax: Axes | None = None) -> None:
    """Pads the horizontal limits of one set of axes around the data range."""

    # Use the current axes if none provided
    if ax is None:
        ax = plt.gca()

    # Pad the horizontal limits by 7% of the data range on each side
    # DIV: 66c5ad94c85a9976e0b3ac
    ax.set_xmargin(0.07)
    ax.autoscale(enable=True, axis='x', tight=False)


def _ylim_padded(ax: Axes | None = None) -> None:
    """Pads the vertical limits of one set of axes around the data range."""

    # Use the current axes if none provided
    if ax is None:
        ax = plt.gca()

    # Pad the vertical limits by 7% of the data range on each side
    # DIV: 66c5ad94c85a9976e0b3ac
    ax.set_ymargin(0.07)
    ax.autoscale(enable=True, axis='y', tight=False)


if __name__ == '__main__':
    ngce_test()
