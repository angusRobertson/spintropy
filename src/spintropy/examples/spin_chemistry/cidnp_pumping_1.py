"""
A simulation of the matrix in Equation 2 of IK's paper on chemically
amplified NOEs (https://doi.org/10.1016/j.jmr.2004.01.011).

Translated from cidnp_pumping_1.m

Calculation time: seconds.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, basis, create, magpump, relaxation, spinach_capture, state, unit_state


@add_citation('Kuprov2004', 'Chemically amplified 19F-1H NOE')
def cidnp_pumping_1():
    """Equation 2 matrix from IK's chemically amplified NOE paper."""

    # Magnet field
    sys = {'magnet': 14.1}

    # Isotopes
    sys['isotopes'] = ['1H', '19F']

    # Chemical shifts
    inter = {'zeeman': {'scalar': [0.0, 0.0]}}

    # Chemical shift anisotropies (DFT)
    inter['zeeman']['eigs'] = [[0, 0, 0], [-47, -16, 63]]
    inter['zeeman']['euler'] = [[0, 0, 0], [0, 0, 0]]

    # Coordinates (DFT)
    inter['coordinates'] = [[0, 0, 0], [0, 2.60, 0]]

    # J-coupling (expt)
    n = 2
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][0][1] = 50

    # Relaxation theory
    inter['relaxation'] = ['redfield']
    inter['rlx_keep'] = 'secular'
    inter['tau_c'] = [110e-12]
    inter['equilibrium'] = 'IME'
    inter['temperature'] = 298

    # Formalism and basis
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Get relaxation matrix
    R = relaxation(spin_system)

    # Build relevant states
    U = unit_state(spin_system)
    Hz = state(spin_system, ['Lz'], [0])
    Fz = state(spin_system, ['Lz'], [1])
    HzFz = state(spin_system, ['Lz', 'Lz'], [0, 1])

    # Normalise the states
    U = U / np.linalg.norm(U.toarray(), 2)
    Hz = Hz / np.linalg.norm(Hz.toarray(), 2)
    Fz = Fz / np.linalg.norm(Fz.toarray(), 2)
    HzFz = HzFz / np.linalg.norm(HzFz.toarray(), 2)

    # Add pumping terms
    R = magpump(spin_system, R, Hz, 1.3)
    R = magpump(spin_system, R, Fz, 34.0)

    # Build active space projector
    if sps.issparse(U):
        P = sps.hstack([U, Hz, Fz, -HzFz], format='csc')
    else:
        P = np.column_stack([U, Hz, Fz, -HzFz])

    # Project the relaxation matrix into the active space
    projected = P.conj().T @ R @ P
    if sps.issparse(projected):
        projected = projected.toarray()
    print("Kuprov's matrix in Equation 2:")
    print(projected)

    spinach_capture(R=R, P=P)


if __name__ == '__main__':
    cidnp_pumping_1()
