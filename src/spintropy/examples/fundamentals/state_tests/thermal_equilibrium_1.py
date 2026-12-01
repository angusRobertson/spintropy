"""
Observables at thermal equilibrium using the three formalisms
supported by Spinach kernel, tested against known answers.

Translated from thermal_equilibrium_1.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from spintropy import basis, create, equilibrium, levelpop, spinach_capture, state


def thermal_equilibrium_1():
    """Cross-formalism thermal equilibrium test against analytical answers."""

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

    # Preallocate the answers
    eq_mags_spinach = np.zeros((4, 3), dtype=complex)
    eq_mags_textbook = np.zeros((4, 1), dtype=complex)

    # Get numerical equilibrium magnetisation
    formalisms = ['zeeman-hilb', 'zeeman-liouv', 'sphten-liouv']
    for n, formalism in enumerate(formalisms):
        bas = {}
        bas['formalism'] = formalism
        bas['approximation'] = 'none'
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)
        rho = equilibrium(spin_system)
        coil_E = state(spin_system, 'Lz', 'E8')
        coil_H = state(spin_system, 'Lz', '1H')
        coil_14N = state(spin_system, 'Lz', '14N')
        coil_15N = state(spin_system, 'Lz', '15N')

        # Compute expectation values via trace(coil' * rho)
        def _expect(coil, rho, formalism):
            """Compute expectation value for Hilbert or Liouville space."""
            if formalism == 'zeeman-hilb':
                c = coil.toarray() if sparse.issparse(coil) else np.asarray(coil)
                r = rho.toarray() if sparse.issparse(rho) else np.asarray(rho)
                return np.trace(c.conj().T @ r)
            else:
                result = coil.conj().T @ rho
                if sparse.issparse(result):
                    result = result.toarray()
                return np.asarray(result).ravel()[0]

        eq_mags_spinach[0, n] = _expect(coil_E, rho, formalism)
        eq_mags_spinach[1, n] = _expect(coil_H, rho, formalism)
        eq_mags_spinach[2, n] = _expect(coil_14N, rho, formalism)
        eq_mags_spinach[3, n] = _expect(coil_15N, rho, formalism)

    # Get analytical equilibrium magnetisations
    _, P, _ = levelpop('E8', sys['magnet'], inter['temperature'])
    eq_mags_textbook[0] = (
        +3.5 * P[0] + 2.5 * P[1] + 1.5 * P[2] + 0.5 * P[3] - 0.5 * P[4] - 1.5 * P[5] - 2.5 * P[6] - 3.5 * P[7]
    )
    _, P, _ = levelpop('1H', sys['magnet'], inter['temperature'])
    eq_mags_textbook[1] = 0.5 * P[0] - 0.5 * P[1]
    _, P, _ = levelpop('14N', sys['magnet'], inter['temperature'])
    eq_mags_textbook[2] = P[0] - P[2]
    _, P, _ = levelpop('15N', sys['magnet'], inter['temperature'])
    eq_mags_textbook[3] = 0.5 * P[0] - 0.5 * P[1]

    # Display the answers
    if np.any(np.abs(eq_mags_spinach - eq_mags_textbook) > 1e-5):
        raise RuntimeError('Cross-formalism thermal equilibrium test FAILED.')
    else:
        print('Cross-formalism thermal equilibrium test PASSED.')

    spinach_capture(eq_mags_spinach=eq_mags_spinach, eq_mags_textbook=eq_mags_textbook)


if __name__ == '__main__':
    thermal_equilibrium_1()
