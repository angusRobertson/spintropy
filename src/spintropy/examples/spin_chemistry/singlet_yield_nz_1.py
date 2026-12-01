"""
Magnetic field effect on a triplet-born benzophenone ketyl / thiyl
radical pair in a viscous ionic liquid, computed with Redfield theory
and with the lifetime-shifted Nakajima-Zwanzig kernel. The cage life-
time of tens of nanoseconds and the rotational correlation time of a
few nanoseconds put k*tau_c near 0.1, where the recombination drain
visibly competes with rotational decorrelation of the anisotropic
hyperfine couplings. Parameters are representative of the TMPA-TFSA
measurements of the Wakasa group:

         https://doi.org/10.1021/jp074331a
         https://doi.org/10.1039/c2cp23747d

Translated from singlet_yield_nz_1.m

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
from scipy.sparse.linalg import bicg

import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    assume,
    basis,
    create,
    hamiltonian,
    kfigure,
    kgrid,
    kinetics,
    klegend,
    kxlabel,
    kylabel,
    mt2hz,
    relaxation,
    scale_figure,
    singlet,
    spinach_capture,
    state,
)


@add_citation('Wakasa2007', 'Ionic liquid magnetic field effect parameters')
@add_citation('Okada2012', 'Ionic liquid cage lifetime parameters')
def singlet_yield_nz_1():
    """Magnetic field effect on a caged radical pair, two theories."""

    # Field grid, cage drain, and correlation time
    fields = np.linspace(0.5e-3, 50e-3, 15)
    k_cage = 3e7
    tau_c = 3.3e-9

    # Preallocate singlet yields
    yield_rf = np.zeros(fields.shape)
    yield_nz = np.zeros(fields.shape)

    # Loop over the field grid
    for n in range(fields.size):
        # Compute both theories at this field
        yield_rf[n] = _cage_pair(fields[n], k_cage, tau_c, 'redfield')
        yield_nz[n] = _cage_pair(fields[n], k_cage, tau_c, 'naka-zwan')

    # Report the two curves
    print('field (T), Redfield yield, Nakajima-Zwanzig yield:')
    # DIV: a7516ce0c3c2fca28ec050
    print(_trimmed_table(np.column_stack([fields, yield_rf, yield_nz])))

    # Drain rate ladder at the rising edge of the MARY curve
    drains = np.array([1e6, 3e6, 1e7, 3e7, 1e8])
    edge_rf = np.zeros(drains.shape)
    edge_nz = np.zeros(drains.shape)
    for n in range(drains.size):
        edge_rf[n] = _cage_pair(3e-3, drains[n], tau_c, 'redfield')
        edge_nz[n] = _cage_pair(3e-3, drains[n], tau_c, 'naka-zwan')

    # Report the drain ladder
    print('drain rate (Hz), Redfield yield, Nakajima-Zwanzig yield:')
    print(_trimmed_table(np.column_stack([drains, edge_rf, edge_nz])))

    # Plot the MARY curves and the drain ladder
    kfigure()
    scale_figure(np.array([1.75, 0.75]))
    plt.subplot(1, 2, 1)
    plt.plot(1e3 * fields, np.column_stack([yield_rf, yield_nz]))
    klegend(['Redfield', 'Nakajima-Zwanzig'], loc='upper right')
    kxlabel('magnetic field, mT')
    kgrid()
    kylabel('singlet recombination yield')
    plt.subplot(1, 2, 2)
    plt.semilogx(tau_c * drains, edge_nz - edge_rf, '-o')
    kxlabel(r'$k\tau_{c}$')
    kgrid()
    kylabel('NZ minus Redfield yield')

    # DIV: a2d0e0ab2ba8964368aaaf
    plt.show()

    # DIV: d2472cab745d0366e83de4
    spinach_capture(
        fields=fields,
        yield_rf=yield_rf,
        yield_nz=yield_nz,
        tau_c=tau_c,
        drains=drains,
        edge_nz=edge_nz,
        edge_rf=edge_rf,
    )


# Singlet recombination yield of the caged pair
def _cage_pair(field, k_cage, tau_c, theory):
    """Singlet recombination yield of the caged pair."""

    # Magnet and isotopes
    sys = {'magnet': field}
    sys['isotopes'] = ['E', 'E', '1H', '1H']

    # Silence the console
    sys['output'] = 'hush'

    # Electron g-factors, ketyl and thiyl
    inter = {'zeeman': {'scalar': [2.0032, 2.0080, 0, 0]}}

    # Anisotropic ketyl proton hyperfine tensors
    inter['coupling'] = {
        'eigs': [[None] * 4 for _ in range(4)],
        'euler': [[None] * 4 for _ in range(4)],
    }
    inter['coupling']['eigs'][0][2] = mt2hz(np.array([0.14, 0.14, 0.59]))
    inter['coupling']['eigs'][0][3] = mt2hz(np.array([0.21, 0.21, 0.66]))
    inter['coupling']['euler'][0][2] = [0, 0, 0]
    inter['coupling']['euler'][0][3] = [np.pi / 7, np.pi / 5, np.pi / 3]

    # Exponential cage recombination kinetics
    inter['chem'] = {'rp_theory': 'exponential'}
    inter['chem']['rp_electrons'] = [1, 2]
    inter['chem']['rp_rates'] = [k_cage / 2, k_cage / 2]

    # Relaxation theory settings
    inter['relaxation'] = [theory]
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'labframe'
    inter['rlx_dfs'] = 'keep'
    inter['tau_c'] = [tau_c]

    # Lifetime shift from the declared kinetics
    if theory == 'naka-zwan':
        inter['nz_shift'] = 'chem'
        inter['nz_onshell'] = False

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Hamiltonian, relaxation, and kinetics superoperators
    H, _ = hamiltonian(assume(spin_system, 'labframe'))
    R = relaxation(spin_system)
    K = kinetics(spin_system)

    # Singlet projector and triplet-born initial state
    S = singlet(spin_system, 0, 1)
    EE = state(spin_system, ['E', 'E'], [0, 1])
    rho0 = (EE - S) / 3

    # Resolvent solve for the reaction integral
    L = H + 1j * R + 1j * K
    # DIV: 6cc759a66846e5378be5e1
    L = L if sps.issparse(L) else np.asarray(L)
    rho0 = _dense(rho0).ravel()
    x, exit_flag = bicg(L, rho0, rtol=1e-8, maxiter=rho0.size)

    # Report a resolvent solve that did not converge
    if exit_flag != 0:
        print('bicg did not converge, exit flag: ' + str(exit_flag))

    # Convention-free fractional singlet yield
    S = _dense(S).ravel()
    EE = _dense(EE).ravel()
    recomb_yield = np.real((k_cage / 2) * np.imag(np.vdot(S, x)) / (k_cage * np.imag(np.vdot(EE, x))))

    return recomb_yield


def _trimmed_table(table):
    """Rows of %14.6g columns, less the leading blank columns every row shares."""

    # Format every row, then count the blanks all rows start with
    lines = [''.join(f'{value:14.6g}' for value in row) for row in table]
    common_blanks = min(len(line) - len(line.lstrip(' ')) for line in lines)

    # Drop those columns
    return '\n'.join(line[common_blanks:] for line in lines)


# Dense copy, because state vectors and superoperators may arrive sparse here
# DIV: 1cb039cf8040c74fa6f1a4
def _dense(matrix: np.ndarray | sps.spmatrix) -> np.ndarray:
    """Dense copy of a possibly sparse matrix."""

    # Densify only when the argument is sparse
    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


if __name__ == '__main__':
    singlet_yield_nz_1()
