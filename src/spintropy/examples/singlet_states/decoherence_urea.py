"""
A demonstration that the nitrogen singlet state in urea is not
long-lived. The relaxation superoperator accounts for every di-
polar coupling and every CSA tensor in the system.

Translated from decoherence_urea.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from scipy.sparse.linalg import norm as spnorm

from spintropy import basis, create, g2spinach, gparse, num2str, relaxation, singlet, spinach_capture, state
from spintropy.demodata import demodata_path


def decoherence_urea():
    """Nitrogen singlet state in urea is not long-lived."""

    # Read the spin system (coordinates, chemical shifts,
    # J-couplings and CSAs) from a vacuum DFT calculation
    sys, inter = g2spinach(
        gparse(demodata_path('gaussian', 'standard_systems', 'urea.log')),
        [['H', '1H'], ['N', '15N']],
        [30.0, 166.0],
        [],
    )

    # Set magnet field to 1.0 Tesla
    sys['magnet'] = 1.0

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

    # Get the Lz and the singlet for 15N
    Lz = state(spin_system, 'Lz', '15N')
    S = singlet(spin_system, 0, 3)

    # See what remains of them under R
    norm_RLz = spnorm(R @ Lz) / spnorm(Lz)
    norm_RS = spnorm(R @ S) / spnorm(S)
    print('Norm of R|Lz>: ' + num2str(norm_RLz))
    print('Norm of R|S>:  ' + num2str(norm_RS))

    spinach_capture(R=R, Lz=Lz, S=S)


if __name__ == '__main__':
    decoherence_urea()
