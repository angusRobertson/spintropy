"""
A basic example of the geminate CIDNP effect simulation.

Translated from cidnp_geminate.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    h.j.hogben@chem.ox.ac.uk
    peter.hore@chem.ox.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import assume, basis, create, evolution, hamiltonian, kinetics, num2str, singlet, spinach_capture, state


def cidnp_geminate():
    """Basic geminate CIDNP effect simulation."""

    # System specification
    sys = {'magnet': 14.1}
    sys['isotopes'] = ['E', 'E', '1H']
    inter = {'zeeman': {'scalar': [2.0023, 2.0024, 1.0]}}
    n = 3
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][1][2] = 1e7
    inter['chem'] = {'rp_theory': 'haberkorn', 'rp_electrons': [1, 2], 'rp_rates': [1e7, 0]}

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Get the Hamiltonian
    H, _ = hamiltonian(assume(spin_system, 'esr'))

    # Get the kinetics superoperator
    K = kinetics(spin_system)

    # Get the initial state
    rho = singlet(spin_system, 0, 1)

    # Double up the problem (no dynamics assumed in the product subspace)
    dim = H.shape[0]
    Z = sps.csc_matrix((dim, dim))
    H_double = sps.bmat([[H, Z], [Z, Z]], format='csc')
    if sps.issparse(rho):
        rho_double = sps.vstack([rho, sps.csc_matrix(rho.shape)], format='csc')
    else:
        rho_double = np.vstack([rho, np.zeros_like(rho)])

    # Set up a reaction ("whatever is leaving reactants must appear in products")
    K_double = sps.bmat([[K, Z], [-K, Z]], format='csc')

    # Assemble the Liouvillian
    L = H_double + 1j * K_double

    # Evolve for a microsecond
    rho_final = evolution(spin_system, L, [], rho_double, 1e-6, 1, 'final')

    # Check the nuclear magnetisation
    Nz = state(spin_system, 'Lz', '1H')

    # Split into reactant and product subspaces
    if sps.issparse(rho_final):
        rho_final = rho_final.toarray().ravel()
    else:
        rho_final = np.asarray(rho_final).ravel()
    half = len(rho_final) // 2
    rho_reac = rho_final[:half]
    rho_prod = rho_final[half:]

    # Convert Nz for dot product
    if sps.issparse(Nz):
        Nz_dense = Nz.toarray().ravel()
    else:
        Nz_dense = np.asarray(Nz).ravel()

    # Report nuclear magnetisation
    mag_reac = np.real(np.conj(Nz_dense) @ rho_reac)
    mag_prod = np.real(np.conj(Nz_dense) @ rho_prod)
    print('Nuclear magnetisation in reactants: ' + num2str(mag_reac))
    print('Nuclear magnetisation in products:  ' + num2str(mag_prod))

    spinach_capture(Nz=Nz, rho_reac=rho_reac, rho_prod=rho_prod)


if __name__ == '__main__':
    cidnp_geminate()
