"""
Field dependence of geminate CIDNP from a radical pair in a viscous
solvent, computed with Redfield theory and with the lifetime-shifted
Nakajima-Zwanzig kernel. At a rotational correlation time of 1 ns and
a singlet recombination rate of 3e8 Hz, the anisotropic hyperfine
relaxation proceeds at a fair fraction of the recombination rate, and
the pair drains before the bath decorrelates: the spectral densities
seen by the surviving pair are lifetime-broadened, which changes the
nuclear polarisation left in the diamagnetic product. The doubled-space
bookkeeping follows the cidnp_geminate.py example; the low-field regime
is motivated by the field-cycling CIDNP work of the Yurkovskaya and
Ivanov school:

         https://doi.org/10.1039/c3cp44098k

Translated from cidnp_nz_1.m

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
    evolution,
    hamiltonian,
    kfigure,
    kgrid,
    kinetics,
    klegend,
    kxlabel,
    kylabel,
    mt2hz,
    relaxation,
    singlet,
    spinach_capture,
    state,
)


@add_citation('Placeholder_c3cp44098k', 'Field-cycling CIDNP experiments')
def cidnp_nz_1():
    """Geminate CIDNP under Redfield and Nakajima-Zwanzig theories."""

    # Field grid, recombination rate, and correlation time
    fields = np.array([0.002, 0.005, 0.01, 0.02, 0.035, 0.05, 0.075])
    k_rec = 3e8
    tau_c = 1e-9

    # Preallocate product polarisations
    pol_rf = np.zeros(fields.shape)
    pol_nz = np.zeros(fields.shape)

    # Loop over the field grid
    for n in range(fields.size):
        # Compute both theories at this field
        pol_rf[n] = _geminate_pol(fields[n], k_rec, tau_c, 'redfield')
        pol_nz[n] = _geminate_pol(fields[n], k_rec, tau_c, 'naka-zwan')

    # Report the two curves
    print('field (T), Redfield product polarisation, Nakajima-Zwanzig product polarisation:')
    # DIV: fe88c9a9ba42567d68b252
    print(_trimmed_table(np.column_stack([fields, pol_rf, pol_nz])))

    # Plot the two curves
    kfigure()
    plt.plot(1e3 * fields, np.column_stack([pol_rf, pol_nz]), '-o')
    klegend(['Redfield', 'Nakajima-Zwanzig'], loc='lower right')
    kxlabel('magnetic field, mT')
    kgrid()
    kylabel('product nuclear polarisation')

    # DIV: 9aea33d903d05bdfa6cab5
    plt.show()

    # DIV: c81adc269eff7ba9b8fa38
    spinach_capture(fields=fields, pol_rf=pol_rf, pol_nz=pol_nz)


# Nuclear polarisation left in the product by the geminate stage
def _geminate_pol(field, k_rec, tau_c, theory):
    """Nuclear polarisation left in the product by the geminate stage."""

    # Magnet and isotopes
    sys = {'magnet': field}
    sys['isotopes'] = ['E', 'E', '1H']

    # Silence the console
    sys['output'] = 'hush'

    # Electron g-factors
    inter = {'zeeman': {'scalar': [2.0023, 2.0034, 0]}}

    # Anisotropic hyperfine tensor on the proton
    inter['coupling'] = {
        'eigs': [[None] * 3 for _ in range(3)],
        'euler': [[None] * 3 for _ in range(3)],
    }
    inter['coupling']['eigs'][1][2] = mt2hz(np.array([0.6, 0.6, 3.6]))
    inter['coupling']['euler'][1][2] = [0, 0, 0]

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

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Hamiltonian, relaxation, and kinetics superoperators
    H, _ = hamiltonian(assume(spin_system, 'labframe'))
    R = relaxation(spin_system)
    K = kinetics(spin_system)

    # Singlet-born initial condition
    rho = singlet(spin_system, 0, 1)

    # Double up the problem, products carry no dynamics
    # DIV: a752d625ccc47b6193ea04
    dim = H.shape[0]
    Z = sps.csc_matrix((dim, dim))
    H = sps.bmat([[H, Z], [Z, Z]], format='csc')
    R = sps.bmat([[R, Z], [Z, Z]], format='csc')
    rho = sps.vstack([sps.csc_matrix(rho), sps.csc_matrix((dim, 1))], format='csc')

    # Reaction moves whatever leaves the reactants into the products
    K = sps.bmat([[K, Z], [-K, Z]], format='csc')

    # Assemble the Liouvillian
    L = H + 1j * R + 1j * K

    # Evolve through the geminate stage
    rho = evolution(spin_system, L, [], rho, 200e-9, 1, 'final')

    # Nuclear magnetisation in the product block
    Nz = state(spin_system, 'Lz', '1H')
    # DIV: 864cbbe284492defc00bf7
    rho = _dense(rho).ravel()
    rho_prod = rho[(rho.size // 2) :]
    pol = np.real(np.vdot(_dense(Nz).ravel(), rho_prod))

    return pol


def _trimmed_table(table):
    """Rows of %14.6g columns, less the leading blank columns every row shares."""

    # Format every row, then count the blanks all rows start with
    lines = [''.join(f'{value:14.6g}' for value in row) for row in table]
    common_blanks = min(len(line) - len(line.lstrip(' ')) for line in lines)

    # Drop those columns
    return '\n'.join(line[common_blanks:] for line in lines)


# Dense copy, because state vectors and superoperators may arrive sparse here
# DIV: 56ec79f3be02583e821609
def _dense(matrix: np.ndarray | sps.spmatrix) -> np.ndarray:
    """Dense copy of a possibly sparse matrix."""

    # Densify only when the argument is sparse
    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


if __name__ == '__main__':
    cidnp_nz_1()
