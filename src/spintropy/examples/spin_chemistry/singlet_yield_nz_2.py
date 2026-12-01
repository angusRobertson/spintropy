"""
Field dependence of the decay rate of a micelle-confined triplet-born
benzophenone ketyl / alkyl radical pair, computed with Redfield theory
and with the lifetime-shifted Nakajima-Zwanzig kernel. The high-field
decay of micellar pairs is relaxation-controlled: the T+/- states drain
into the reactive S/T0 subspace at rates set by spectral densities of
the anisotropic hyperfine modulation. Contact recombination at 1e9 Hz
against a supercage correlation time of 0.7 ns puts the scalar lifetime
shift at k*tau_c near 0.35, and the two theories separate. The observed
decay rate is the slowest eigenmode of the pair Liouvillian. Parameters
are representative of the SDS supercage systems of Sakaguchi, Hayashi,
and Nagakura:

         https://doi.org/10.1246/bcsj.57.322
         https://doi.org/10.1016/0009-2614(80)80325-2

Translated from singlet_yield_nz_2.m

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
    spinach_capture,
)


@add_citation('Hayashi1984', 'Relaxation mechanism in magnetic field effects')
@add_citation('Sakaguchi1980', 'SDS micelle radical pair parameters')
def singlet_yield_nz_2():
    """Field dependence of the decay rate of a micelle-confined pair."""

    # Field grid, contact recombination rate, and correlation time
    fields = np.array([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.34])
    k_rec = 1e9
    tau_c = 0.7e-9

    # Preallocate observed decay rates
    decay_rf = np.zeros(fields.shape)
    decay_nz = np.zeros(fields.shape)

    # Loop over the field grid
    for n in range(fields.size):
        # Compute both theories at this field
        decay_rf[n] = _scrp_decay(fields[n], k_rec, tau_c, 'redfield')
        decay_nz[n] = _scrp_decay(fields[n], k_rec, tau_c, 'naka-zwan')

    # Report the two curves
    print('field (T), Redfield decay rate (Hz), Nakajima-Zwanzig decay rate (Hz):')
    # DIV: ceb9dda6a7423a8cf7568f
    print(_trimmed_table(np.column_stack([fields, decay_rf, decay_nz])))

    # Plot the two curves
    kfigure()
    plt.semilogy(fields, np.column_stack([decay_rf, decay_nz]), '-o')
    klegend(['Redfield', 'Nakajima-Zwanzig'], loc='upper right')
    kxlabel('magnetic field, Tesla')
    kgrid()
    kylabel('slowest pair decay rate, Hz')

    # DIV: b316e9388f8e270f6d96d4
    plt.show()

    # DIV: 53c10012ef71a9f3cf5657
    spinach_capture(fields=fields, decay_rf=decay_rf, decay_nz=decay_nz)


# Slowest decay eigenmode of the confined pair
def _scrp_decay(field, k_rec, tau_c, theory):
    """Slowest decay eigenmode of the confined pair."""

    # Magnet and isotopes
    sys = {'magnet': field}
    sys['isotopes'] = ['E', 'E', '1H', '1H']

    # Silence the console
    sys['output'] = 'hush'

    # Electron g-factors, ketyl and alkyl
    inter = {'zeeman': {'scalar': [2.0031, 2.0026, 0, 0]}}

    # Anisotropic alkyl proton hyperfine tensors
    inter['coupling'] = {
        'eigs': [[None] * 4 for _ in range(4)],
        'euler': [[None] * 4 for _ in range(4)],
    }
    inter['coupling']['eigs'][1][2] = mt2hz(np.array([1.7, 1.7, 3.2]))
    inter['coupling']['eigs'][1][3] = mt2hz(np.array([2.1, 2.1, 3.3]))
    inter['coupling']['euler'][1][2] = [0, 0, 0]
    inter['coupling']['euler'][1][3] = [np.pi / 5, np.pi / 3, np.pi / 7]

    # Haberkorn recombination, singlet channel only
    inter['chem'] = {'rp_theory': 'haberkorn'}
    inter['chem']['rp_electrons'] = [1, 2]
    inter['chem']['rp_rates'] = [k_rec, 0]

    # Relaxation theory settings
    inter['relaxation'] = [theory]
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'labframe'
    inter['rlx_dfs'] = 'keep'
    inter['tau_c'] = [tau_c]

    # Scalar lifetime shift from the declared kinetics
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

    # Decay rates of the Liouvillian eigenmodes
    L = _dense(H + 1j * R + 1j * K)
    mode_rates = -np.imag(np.linalg.eigvals(L))

    # Slowest decaying mode above the numerical floor
    decay = np.min(mode_rates[mode_rates > 1])

    return decay


def _trimmed_table(table):
    """Rows of %14.6g columns, less the leading blank columns every row shares."""

    # Format every row, then count the blanks all rows start with
    lines = [''.join(f'{value:14.6g}' for value in row) for row in table]
    common_blanks = min(len(line) - len(line.lstrip(' ')) for line in lines)

    # Drop those columns
    return '\n'.join(line[common_blanks:] for line in lines)


# Dense copy, because the Liouvillian blocks may arrive sparse here
# DIV: 951ec4a4b4e024d93719a4
def _dense(matrix: np.ndarray | sps.spmatrix) -> np.ndarray:
    """Dense copy of a possibly sparse matrix."""

    # Densify only when the argument is sparse
    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


if __name__ == '__main__':
    singlet_yield_nz_2()
