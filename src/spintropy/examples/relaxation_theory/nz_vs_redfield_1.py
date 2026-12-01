"""
Nakajima-Zwanzig relaxation theory against Redfield theory for a
two-spin system with dipolar and CSA cross-correlations. The three
superoperators compared are the off-shell NZ kernel (resolvent form),
the on-shell NZ kernel (back-rotated form), and Redfield theory. The
on-shell kernel at zero shift reproduces Redfield theory exactly; the
off-shell kernel agrees with Redfield theory on the zero-frequency
subspace of the coherent Liouvillian and differs in first order in
omega*tau_c on coherences; a lifetime shift suppresses all rates by
pushing the kernel off the real axis.

Translated from nz_vs_redfield_1.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from scipy.linalg import null_space

import matplotlib.pyplot as plt

from spintropy import (
    assume,
    basis,
    create,
    hamiltonian,
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    num2str,
    relaxation,
    scale_figure,
    spinach_capture,
)


def nz_vs_redfield_1():
    """Nakajima-Zwanzig relaxation theory against Redfield theory."""

    # Magnet and isotopes
    sys = {'magnet': 14.1}
    sys['isotopes'] = ['1H', '13C']

    # Chemical shielding tensors
    # fmt: off
    inter = {'zeeman': {}}
    inter['zeeman']['eigs'] = [[7,  15, -22],
                               [11, 18, -29]]
    inter['zeeman']['euler'] = [[np.pi / 3, np.pi / 4, np.pi / 5],
                                [np.pi / 6, np.pi / 7, np.pi / 8]]

    # Coordinates for the dipolar coupling
    inter['coordinates'] = [[0.00, 0.00, 0.00],
                            [0.00, 0.00, 1.02]]
    # fmt: on

    # Relaxation theory common settings
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'labframe'
    inter['rlx_dfs'] = 'keep'

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Redfield superoperator
    inter_rf = dict(inter)
    inter_rf['relaxation'] = ['redfield']
    inter_rf['tau_c'] = [200e-12]
    R_rf = _dense(relaxation(basis(create(sys, inter_rf), bas)))

    # On-shell NZ superoperator at zero shift
    inter_on = dict(inter)
    inter_on['relaxation'] = ['naka-zwan']
    inter_on['tau_c'] = [200e-12]
    inter_on['nz_onshell'] = True
    inter_on['nz_shift'] = 0
    R_on = _dense(relaxation(basis(create(sys, inter_on), bas)))

    # Off-shell NZ superoperator at zero shift
    inter_off = dict(inter_on)
    inter_off['nz_onshell'] = False
    spin_system = basis(create(sys, inter_off), bas)
    R_off = _dense(relaxation(spin_system))

    # On-shell kernel at zero shift is Redfield theory
    print(
        'on-shell NZ vs Redfield, relative difference: '
        + num2str(np.linalg.norm(R_on - R_rf, 1) / np.linalg.norm(R_rf, 1))
    )

    # Off-shell kernel agrees with Redfield theory on the kite
    H_lab, _ = hamiltonian(assume(spin_system, 'labframe'))
    V0 = null_space(_dense(H_lab))
    print(
        'off-shell NZ vs Redfield on the zero-frequency subspace: '
        + num2str(np.linalg.norm(R_off @ V0 - R_rf @ V0, 1) / np.linalg.norm(R_rf @ V0, 1))
    )
    print(
        'off-shell NZ vs Redfield, whole superoperator: '
        + num2str(np.linalg.norm(R_off - R_rf, 1) / np.linalg.norm(R_rf, 1))
    )

    # Off-shell difference is first order in omega*tau_c
    tau_grid = np.array([2.5e-12, 5e-12, 10e-12, 20e-12])
    rel_diff = np.zeros(4)
    for n in range(4):
        inter_a = dict(inter_rf)
        inter_a['tau_c'] = [tau_grid[n]]
        R_a = _dense(relaxation(basis(create(sys, inter_a), bas)))
        inter_b = dict(inter_off)
        inter_b['tau_c'] = [tau_grid[n]]
        R_b = _dense(relaxation(basis(create(sys, inter_b), bas)))
        rel_diff[n] = np.linalg.norm(R_b - R_a, 1) / np.linalg.norm(R_a, 1)
    print('off-shell NZ vs Redfield difference against tau_c:')
    print(np.vstack([tau_grid, rel_diff]))

    # Lifetime shift suppresses relaxation rates
    shift_grid = np.array([0, 1e9, 1e10, 1e11])
    max_rates = np.zeros(4)
    for n in range(4):
        inter_c = dict(inter_off)
        inter_c['nz_shift'] = shift_grid[n]
        R_c = _dense(relaxation(basis(create(sys, inter_c), bas)))
        max_rates[n] = np.max(np.abs(np.diag(R_c)))
    print('largest relaxation rate against the lifetime shift, Hz:')
    print(np.vstack([shift_grid, max_rates]))

    # Plot the two trends
    kfigure()
    scale_figure(np.array([1.75, 0.75]))
    plt.subplot(1, 2, 1)
    plt.plot(tau_grid, rel_diff, '-o')
    kxlabel(r'$\tau_{c}$, seconds')
    kgrid()
    kylabel('rel. difference from Redfield')
    plt.subplot(1, 2, 2)
    plt.semilogx(shift_grid[1:], max_rates[1:], '-o')
    kxlabel('lifetime shift, Hz')
    kgrid()
    kylabel('largest relaxation rate, Hz')

    # DIV: 93a49492a59f01cf9f42c1
    plt.show()

    # DIV: 7114571cef3470bbcb50c0
    spinach_capture(
        tau_grid=tau_grid,
        rel_diff=rel_diff,
        shift_grid=shift_grid,
        max_rates=max_rates,
        R_rf=R_rf,
        R_on=R_on,
        V0=V0,
        R_off=R_off,
    )


# Dense copy, because relaxation() and hamiltonian() return sparse matrices here
# DIV: 3bcff5db911ca533f9e584
def _dense(matrix: np.ndarray | sps.spmatrix) -> np.ndarray:
    """Dense copy of a possibly sparse matrix."""

    # Densify only when the argument is sparse
    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


if __name__ == '__main__':
    nz_vs_redfield_1()
