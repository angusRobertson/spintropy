"""
Extreme narrowing limit case comparison between the dipolar relaxation
rates in proton-proton and proton-deuterium system. The rate must sca-
le with the square of the magnetogyric ratio and with S(S+1), where S
is the quantum number of the partner spin.

Translated from dd_relaxation_3.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import scipy.sparse as sps

from spintropy import basis, create, num2str, relaxation, spin, spinach_capture, state


def dd_relaxation_3():
    """Dipolar relaxation rate scaling with gyromagnetic ratio."""

    # -- System with two protons --

    # System specification
    sys = {'magnet': 14.1, 'isotopes': ['1H', '1H']}
    inter = {'coordinates': [np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 2.50])]}

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'labframe'
    inter['tau_c'] = [1e-12]

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Relaxation superoperator
    R = relaxation(spin_system)

    # Helper: densify a vector for norm computation
    def densify(v):
        return v.toarray() if sps.issparse(v) else np.asarray(v)

    # Helper: extract a real scalar from a bilinear form a'*M*b
    def bilinear(a, M, b):
        result = a.conj().T @ M @ b
        if sps.issparse(result):
            result = result.toarray()
        return float(np.real(np.asarray(result).item()))

    # Longitudinal relaxation rate
    rho = state(spin_system, ['Lz'], [0])
    rho = rho / np.linalg.norm(densify(rho))
    R1pp = bilinear(rho, R, rho)

    # -- System with a proton and a deuteron --

    # System specification
    sys2 = {'magnet': 14.1, 'isotopes': ['1H', '2H']}
    inter2 = {'coordinates': [np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 2.50])]}

    # Relaxation theory parameters
    inter2['relaxation'] = ['redfield']
    inter2['equilibrium'] = 'zero'
    inter2['rlx_keep'] = 'labframe'
    inter2['tau_c'] = [1e-12]

    # Basis set
    bas2 = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system2 = create(sys2, inter2)
    spin_system2 = basis(spin_system2, bas2)

    # Relaxation superoperator
    R2 = relaxation(spin_system2)

    # Longitudinal relaxation rate
    rho = state(spin_system2, ['Lz'], [0])
    rho = rho / np.linalg.norm(densify(rho))
    R1pd = bilinear(rho, R2, rho)

    # -- Comparison --
    print('R1 rate ratio, Spinach: ' + num2str(R1pp / R1pd))
    _, gamma_H, _ = spin('1H')
    _, gamma_D, _ = spin('2H')
    ratio = ((0.5 * (0.5 + 1)) / (1 * (1 + 1))) * (gamma_H / gamma_D) ** 2
    print('R1 rate ratio, textbook: ' + num2str(ratio))

    spinach_capture(R1pp=R1pp, R1pd=R1pd, ratio=ratio)


if __name__ == '__main__':
    dd_relaxation_3()
