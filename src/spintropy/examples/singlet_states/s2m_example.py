"""
An example of the S2M sequence for a two-spin system.

Translated from s2m_example.m

Calculation time: seconds

MATLAB implementation author(s):

    a.j.allami@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import assume, basis, create, hamiltonian, num2str, operator, s2m, singlet, spinach_capture, state
from spintropy.kernel.backend import is_gpu, to_cpu, to_gpu


def s2m_example():
    """S2M sequence for a two-spin system."""

    # Spin system and interactions
    sys = {'magnet': 9.4, 'isotopes': ['13C', '13C']}
    inter = {'zeeman': {'scalar': [0.03, -0.03]}}

    # Scalar coupling
    inter['coupling'] = {'scalar': [[None, None], [None, None]]}
    inter['coupling']['scalar'][0][1] = 55

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Hamiltonian
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Pulse operators
    Cx = operator(spin_system, 'Lx', '13C')
    Cy = operator(spin_system, 'Ly', '13C')

    # Start with singlet state
    rho0 = singlet(spin_system, 0, 1)

    # Detect longitudinal magnetisation
    coil = state(spin_system, 'Lz', 'all')

    # Call the S2M sequence
    rho = s2m(spin_system, H, Cx, Cy, rho0, 55, 6.0)

    # Display the longitudinal magnetisation, the overlap computed where the state is
    # DIV: d919d87ba88f3d77d0a8eb
    detection_coil = to_gpu(coil) if is_gpu(rho) else coil
    result = to_cpu(detection_coil.conj().T @ rho)
    if sps.issparse(result):
        result = result.toarray()
    print('Longitudinal magnetisation: ' + num2str(np.asarray(result).reshape(-1)))

    spinach_capture(rho=rho, coil=coil)


if __name__ == '__main__':
    s2m_example()
