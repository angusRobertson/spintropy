"""
Self- and cross-relaxation rates in cross-correlated DNP, considering
a system with two electrons connected by exchange coupling, both cou-
pled to a nucleus by dipolar couplings. Further particulars in:

              https://doi.org/10.1016/j.jmr.2021.106940

Translated from rates_si_sys_a.m

Calculation time: seconds

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, basis, create, num2str, relaxation, spinach_capture, state


@add_citation('Concilio2021', 'Cross-correlation solution state DNP')
def rates_si_sys_a():
    """Cross-correlated DNP relaxation rates, SI system A parameters."""

    # Magnet field
    sys = {}
    sys['magnet'] = 14.1

    # Spin system
    sys['isotopes'] = ['1H', 'E', 'E']

    # Zeeman interactions
    inter = {}
    inter['zeeman'] = {
        'eigs': [[0, 10, 20], [1.977873, 1.977798, 1.977792], [1.977919, 1.978000, 1.978000]],
        'euler': [[0, 0, 0], [0, 0, 0], [-0.590, -0.100, 0.490]],
    }

    # Exchange coupling
    inter['coupling'] = {'scalar': [[None, None, None], [None, None, 6.2e6], [None, None, None]]}

    # Coordinates for anisotropic HF
    inter['coordinates'] = [
        np.array([0.0000, 0.0000, 0.0000]),
        np.array([7.0300, 0.0187, 0.9820]),
        np.array([-7.0300, 0.2051, -1.0001]),
    ]

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Relaxation theory
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'labframe'
    inter['temperature'] = 298
    inter['tau_c'] = [100e-12]
    sys['tols'] = {'rlx_integration': 1e-10}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Relaxation superoperator
    R = relaxation(spin_system)

    # Helper function: extract scalar rate from matrix product
    def rate(a, b):
        result = a.conj().T @ R @ b
        if sps.issparse(result):
            result = result.toarray()
        return np.real(np.asarray(result).item())

    # Helper function: normalise a state vector
    def normalise(v):
        v_dense = v.toarray() if sps.issparse(v) else np.asarray(v)
        return v / np.linalg.norm(v_dense, 2)

    # Rate printouts - longitudinal self and cross rates
    print()
    Nz = normalise(state(spin_system, ['Lz'], [0]))
    E1z = normalise(state(spin_system, ['Lz'], [1]))
    E2z = normalise(state(spin_system, ['Lz'], [2]))
    print(f'R(E1z): {num2str(rate(E1z, E1z))}')
    print(f'R(E2z): {num2str(rate(E2z, E2z))}')
    print(f'R(E1z -> Nz): {num2str(rate(E1z, Nz))}')
    print(f'R(E2z -> Nz): {num2str(rate(E2z, Nz))}')
    print(f'R(Nz):  {num2str(rate(Nz, Nz))}')

    # Transverse rates for electron coherences
    print()
    E1p = state(spin_system, ['L+'], [1])
    E2p = state(spin_system, ['L+'], [2])
    E1pE2z = state(spin_system, ['L+', 'Lz'], [1, 2])
    E1zE2p = state(spin_system, ['Lz', 'L+'], [1, 2])
    E1_a = normalise(E1p + 2 * E1pE2z)
    E1_b = normalise(E1p - 2 * E1pE2z)
    E2_a = normalise(E2p + 2 * E1zE2p)
    E2_b = normalise(E2p - 2 * E1zE2p)
    print(f'R(E1p+2*E1pE2z): {num2str(rate(E1_a, E1_a))}')
    print(f'R(E1p-2*E1pE2z): {num2str(rate(E1_b, E1_b))}')
    print(f'R(E2p+2*E1zE2p): {num2str(rate(E2_a, E2_a))}')
    print(f'R(E2p-2*E1zE2p): {num2str(rate(E2_b, E2_b))}')

    # Cross-relaxation rates involving transverse coherences
    print()
    E1p = normalise(state(spin_system, ['L+'], [1]))
    NzE1p = normalise(state(spin_system, ['Lz', 'L+'], [0, 1]))
    E1pE2z = normalise(state(spin_system, ['L+', 'Lz'], [1, 2]))
    NzE1pE2z = normalise(state(spin_system, ['Lz', 'L+', 'Lz'], [0, 1, 2]))
    print(f'R([E1p -> NzE1p]): {num2str(rate(NzE1p, E1p))}')
    print(f'R([E1p -> NzE1pE2z]): {num2str(rate(NzE1pE2z, E1p))}')
    print(f'R([E1pE2z -> NzE1pE2z]): {num2str(rate(NzE1pE2z, E1pE2z))}')

    # Longitudinal multi-spin order cross-relaxation rates
    print()
    Nz = normalise(state(spin_system, ['Lz'], [0]))
    NzE1z = normalise(state(spin_system, ['Lz', 'Lz'], [0, 1]))
    NzE2z = normalise(state(spin_system, ['Lz', 'Lz'], [0, 2]))
    NzE1zE2z = normalise(state(spin_system, ['Lz', 'Lz', 'Lz'], [0, 1, 2]))
    print(f'R(NzE1z -> Nz): {num2str(rate(Nz, NzE1z))}')
    print(f'R(NzE2z -> Nz): {num2str(rate(Nz, NzE2z))}')
    print(f'R(NzE1zE2z -> Nz): {num2str(rate(Nz, NzE1zE2z))}')

    # Record the outputs for parity comparison
    spinach_capture(
        E1z=E1z,
        E2z=E2z,
        Nz=Nz,
        E1_a=E1_a,
        E1_b=E1_b,
        E2_a=E2_a,
        E2_b=E2_b,
        NzE1p=NzE1p,
        E1p=E1p,
        NzE1pE2z=NzE1pE2z,
        E1pE2z=E1pE2z,
        NzE1z=NzE1z,
        NzE2z=NzE2z,
        NzE1zE2z=NzE1zE2z,
    )


if __name__ == '__main__':
    rates_si_sys_a()
