"""
Long-lived spin states in the diacetylene molecule (2 protons,
4 carbons, 4096-dimensional Liouville space). The relaxation
superoperator accounts for every dipolar coupling and every CSA
tensor in the system.

Translated from decoherence_diacetylene.m

Calculation time: seconds

MATLAB implementation author(s):

    yesu.feng@duke.edu
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from scipy.sparse import eye as speye
from scipy.sparse.linalg import eigs

from spintropy import basis, create, g2spinach, gparse, relaxation, singlet, spinach_capture, stateinfo
from spintropy.demodata import demodata_path


def decoherence_diacetylene():
    """Long-lived spin states in diacetylene."""

    # Read the spin system (coordinates, chemical shifts,
    # J-couplings and CSAs) from a vacuum DFT calculation
    sys, inter = g2spinach(
        gparse(demodata_path('gaussian', 'standard_systems', 'diacetylene.log')),
        [['H', '1H'], ['C', '13C']],
        [31.8, 182.4],
        [],
    )

    # Set magnet field to 14.1 Tesla
    sys['magnet'] = 14.1

    # Tighten up the tolerances
    sys['tols'] = {'rlx_integration': 1e-5, 'rlx_zero': 1e-5}

    # Set relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'labframe'
    inter['tau_c'] = [100e-12]

    # Use complete basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Build the relaxation superoperator
    R = relaxation(spin_system)

    # List twenty smallest magnitude eigenvalues of the relaxation
    # superoperator (diagonal preconditioning is used)
    n = R.shape[0]
    print('20 smallest eigenvalues of the relaxation superoperator:')
    eigenvalues = eigs(R - speye(n), k=20, which='SM', return_eigenvectors=False) + 1

    # List them in ascending magnitude of the eigenvalue of R - I
    eigenvalues = eigenvalues[np.argsort(np.abs(eigenvalues - 1), kind='stable')]
    print(eigenvalues)

    # Compute the self-relaxation rate of the singlet state between the two
    # centre carbons (spins 1 and 2 in this case)
    S = singlet(spin_system, 0, 1)
    S = S / np.linalg.norm(S.toarray(), 2)
    print('Self-relaxation rate of the two-carbon singlet:')
    result = S.conj().T @ R @ S
    if hasattr(result, 'toarray'):
        result = result.toarray()
    print(float(np.real(np.squeeze(result))))

    # Find the eigenvectors corresponding to the slowly relaxing states
    eigenvalues, v = eigs(R - speye(n), k=2, which='SM')

    # Get the spherical tensor composition of the slowly relaxing states
    print('Slowly relaxing state 1:')
    stateinfo(spin_system, v[:, 0], 100)
    print('Slowly relaxing state 2:')
    stateinfo(spin_system, v[:, 1], 100)

    spinach_capture(R=R, S=S)


if __name__ == '__main__':
    decoherence_diacetylene()
