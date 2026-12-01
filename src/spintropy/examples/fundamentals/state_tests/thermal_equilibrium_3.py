"""
Test of the thermal equilibrium functionality against the
textbook expressions for the Boltzmann populations.

Translated from thermal_equilibrium_3.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from spintropy import basis, create, equilibrium, levelpop, spinach_capture, state


def thermal_equilibrium_3():
    """Thermal equilibrium vs textbook Boltzmann populations test."""

    # X-band magnet
    sys = {}
    sys['magnet'] = 0.34

    # Electron and two protons
    sys['isotopes'] = ['E', '1H', '1H']

    # Zeeman interactions (g-tensor for trityl, ppm guess for 1H)
    inter = {}
    inter['zeeman'] = {
        'eigs': [[2.00319, 2.00319, 2.00258], [0, 0, 5], [0, 5, 0]],
        'euler': [
            [(np.pi / 180) * a for a in [0, 10, 0]],
            [(np.pi / 180) * a for a in [0, 0, 10]],
            [(np.pi / 180) * a for a in [100, 0, 0]],
        ],
    }

    # Cartesian coordinates
    inter['coordinates'] = [[0.000, 0.000, 0.000], [0.000, 3.500, 0.000], [2.475, 2.475, 0.000]]

    # Spin temperature
    inter['temperature'] = 80

    # Formalisms to test
    formalisms = ['zeeman-hilb', 'zeeman-liouv', 'sphten-liouv']

    # Loop over formalisms
    for formalism in formalisms:
        # Formalism and basis set
        bas = {}
        bas['formalism'] = formalism
        bas['approximation'] = 'none'

        # Spinach housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Isotropic thermal equilibrium
        rho_eq = equilibrium(spin_system)

        # Detection states
        coil_a = state(spin_system, ['Lz'], [0])
        coil_b = state(spin_system, ['Lz'], [1])
        coil_c = state(spin_system, ['Lz'], [2])

        # Get the expectation values from Spinach
        if formalism == 'zeeman-hilb':
            # Hilbert space: expectation value = Tr(O^dag @ rho)
            coil_a_d = coil_a.toarray() if sparse.issparse(coil_a) else np.asarray(coil_a)
            coil_b_d = coil_b.toarray() if sparse.issparse(coil_b) else np.asarray(coil_b)
            coil_c_d = coil_c.toarray() if sparse.issparse(coil_c) else np.asarray(coil_c)
            rho_eq_d = rho_eq.toarray() if sparse.issparse(rho_eq) else np.asarray(rho_eq)
            expt_a_spinach = np.trace(coil_a_d.conj().T @ rho_eq_d)
            expt_b_spinach = np.trace(coil_b_d.conj().T @ rho_eq_d)
            expt_c_spinach = np.trace(coil_c_d.conj().T @ rho_eq_d)
        else:
            # Liouville space: expectation value = coil^dag @ rho (scalar)
            expt_a_spinach = coil_a.conj().T @ rho_eq
            expt_b_spinach = coil_b.conj().T @ rho_eq
            expt_c_spinach = coil_c.conj().T @ rho_eq

            # Extract scalar value
            def _to_scalar(x):
                if sparse.issparse(x):
                    x = x.toarray()
                return np.asarray(x).ravel()[0]

            expt_a_spinach = _to_scalar(expt_a_spinach)
            expt_b_spinach = _to_scalar(expt_b_spinach)
            expt_c_spinach = _to_scalar(expt_c_spinach)

        # Get the expectation values from textbook
        _, PE, _ = levelpop('E', sys['magnet'], inter['temperature'])
        _, PH, _ = levelpop('1H', sys['magnet'], inter['temperature'])
        expt_a_textbook = 0.5 * PE[0] - 0.5 * PE[1]
        expt_b_textbook = 0.5 * PH[0] - 0.5 * PH[1]
        expt_c_textbook = 0.5 * PH[0] - 0.5 * PH[1]

        # Test for differences
        if (
            abs((expt_a_spinach - expt_a_textbook) / expt_a_textbook) > 1e-3
            or abs((expt_b_spinach - expt_b_textbook) / expt_b_textbook) > 1e-3
            or abs((expt_c_spinach - expt_c_textbook) / expt_c_textbook) > 1e-3
        ):
            raise RuntimeError('Thermodynamic equilibrium test FAILED.')

    # Report success
    print('Thermodynamic equilibrium tests PASSED.')

    spinach_capture(
        expt_a_spinach=expt_a_spinach,
        expt_b_spinach=expt_b_spinach,
        expt_c_spinach=expt_c_spinach,
        expt_a_textbook=expt_a_textbook,
        expt_b_textbook=expt_b_textbook,
        expt_c_textbook=expt_c_textbook,
        rho_eq=rho_eq,
    )


if __name__ == '__main__':
    thermal_equilibrium_3()
