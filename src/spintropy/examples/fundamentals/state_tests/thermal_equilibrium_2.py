"""
Thermal equilibrium states, using all the different formalisms
supported by Spinach kernel.

Translated from thermal_equilibrium_2.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from spintropy import basis, create, equilibrium, sphten2zeeman, spinach_capture


def thermal_equilibrium_2():
    """Cross-formalism thermal equilibrium state comparison."""

    # Spin system parameters
    sys = {}
    sys['magnet'] = 14.1
    sys['isotopes'] = ['E8', '1H', '14N', '15N']

    inter = {}
    inter['zeeman'] = {'scalar': [2.002319, 1.0, 2.0, 3.0]}
    inter['coupling'] = {'scalar': [[None] * 4 for _ in range(4)]}
    # Remove these couplings to get machine precision match
    inter['coupling']['scalar'][0][1] = 1e6
    inter['coupling']['scalar'][1][2] = 1e6
    inter['coupling']['scalar'][0][2] = 1e3
    inter['coupling']['scalar'][2][3] = 1e3
    inter['coupling']['scalar'][0][3] = 1e2
    inter['temperature'] = 4.2

    # Get thermal equilibrium states at finite temperature
    formalisms = ['zeeman-hilb', 'zeeman-liouv', 'sphten-liouv']
    rho = [None] * len(formalisms)
    for n, formalism in enumerate(formalisms):
        bas = {}
        bas['formalism'] = formalism
        bas['approximation'] = 'none'
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)
        rho[n] = equilibrium(spin_system)

    # Zeeman-liouv to zeeman-hilb
    rho1_dense = rho[1].toarray().flatten() if sparse.issparse(rho[1]) else np.asarray(rho[1]).flatten()
    rho[1] = rho1_dense.reshape((96, 96), order='F')

    # Sphten-liouv to zeeman-hilb
    mult_factor = np.prod(spin_system['comp']['mults'])
    rho2_proj = sphten2zeeman(spin_system) @ rho[2]
    rho2_dense = rho2_proj.toarray().flatten() if sparse.issparse(rho2_proj) else np.asarray(rho2_proj).flatten()
    rho[2] = rho2_dense.reshape((96, 96), order='F') / mult_factor

    # Check the differences
    if np.linalg.norm(rho[0] - rho[1], 2) > 1e-8 or np.linalg.norm(rho[1] - rho[2], 2) > 1e-8:
        raise RuntimeError('Cross-formalism thermal equilibrium test FAILED.')
    else:
        print('Cross-formalism thermal equilibrium test PASSED.')

    spinach_capture(rho_1=rho[0], rho_2=rho[1], rho_3=rho[2], mult_factor=mult_factor)


if __name__ == '__main__':
    thermal_equilibrium_2()
