"""
Computes and prints the full Redfield superoperator for an electron-
nucleus system with an anisotropic hyperfine coupling in liquid state.
Hyperfine coupling is computed from the Cartesian coordinates using
the point dipole approximation.

Translated from hfc_relaxation_1.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import scipy.sparse as sps

from spintropy import basis, create, relaxation, rlx_dip, spinach_capture, state


def hfc_relaxation_1():
    """HFC relaxation superoperator with textbook comparison."""

    # System specification
    sys = {'magnet': 14.1, 'isotopes': ['1H', 'E']}
    inter = {'coordinates': [np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.5])]}

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'labframe'
    inter['tau_c'] = [10e-12]

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Relaxation superoperator
    R = relaxation(spin_system)

    # Textbook rates
    r1, r2, rx = rlx_dip(
        sys['magnet'],
        sys['isotopes'],
        np.linalg.norm(inter['coordinates'][0] - inter['coordinates'][1]),
        inter['tau_c'][0],
    )

    # Helper: densify a vector for norm computation
    def densify(v):
        return v.toarray() if sps.issparse(v) else np.asarray(v)

    # Helper: extract a real scalar from a bilinear form a'*M*b
    def bilinear(a, M, b):
        result = a.conj().T @ M @ b
        if sps.issparse(result):
            result = result.toarray()
        return float(np.real(np.asarray(result).item()))

    # Textbook and Spinach R1 for first spin
    rho = state(spin_system, ['Lz'], [0])
    rho = rho / np.linalg.norm(densify(rho), 2)
    R1_sp = -bilinear(rho, R, rho)
    print(f'(Spin 1, {sys["isotopes"][0]}) R1 textbook: {r1[0]:.6f} Hz, Spinach: {R1_sp:.6f} Hz')

    # Textbook and Spinach R1 for second spin
    rho = state(spin_system, ['Lz'], [1])
    rho = rho / np.linalg.norm(densify(rho), 2)
    R1_sp = -bilinear(rho, R, rho)
    print(f'(Spin 2, {sys["isotopes"][1]}) R1 textbook: {r1[1]:.6f} Hz, Spinach: {R1_sp:.6f} Hz')

    # Textbook and Spinach R2 for first spin
    rho = state(spin_system, ['L+'], [0])
    rho = rho / np.linalg.norm(densify(rho), 2)
    R2_sp = -bilinear(rho, R, rho)
    print(f'(Spin 1, {sys["isotopes"][0]}) R2 textbook: {r2[0]:.6f} Hz, Spinach: {R2_sp:.6f} Hz')

    # Textbook and Spinach R2 for second spin
    rho = state(spin_system, ['L+'], [1])
    rho = rho / np.linalg.norm(densify(rho), 2)
    R2_sp = -bilinear(rho, R, rho)
    print(f'(Spin 2, {sys["isotopes"][1]}) R2 textbook: {r2[1]:.6f} Hz, Spinach: {R2_sp:.6f} Hz')

    # Print textbook cross-relaxation rate
    rho_a = state(spin_system, ['Lz'], [0])
    rho_a = rho_a / np.linalg.norm(densify(rho_a), 2)
    rho_b = state(spin_system, ['Lz'], [1])
    rho_b = rho_b / np.linalg.norm(densify(rho_b), 2)
    Rx_sp = -bilinear(rho_b, R, rho_a)
    print(f'(1) -> (2) Rx, textbook: {rx:.6f} Hz, Spinach: {Rx_sp:.6f} Hz')

    # Print the full relaxation superoperator
    print('Complete relaxation superoperator, IST basis:')
    print(densify(R))

    spinach_capture(r1=r1, r2=r2, rx=rx, R=R)


if __name__ == '__main__':
    hfc_relaxation_1()
