"""
Stationary state analysis for the spin system of allyl pyruvate,
finding out which component of the singlet state commutes with
the drift Hamiltonian.

Translated from eigenstate_analysis.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import (
    allyl_pyruvate,
    assume,
    basis,
    create,
    dilute,
    frqoffset,
    hamiltonian,
    num2str,
    operator,
    remncomm,
    remtrace,
    report,
    singlet,
    spinach_capture,
    state,
)


def eigenstate_analysis():
    """Stationary state analysis for allyl pyruvate singlet."""

    # Get the spin system from Anu's fits
    sys, inter = allyl_pyruvate(['1H', '13C'])

    # Set the magnet
    sys['magnet'] = 14.1

    # Spinach housekeeping
    spin_system = create(sys, inter)

    # Pick out the required 13C isotopomer
    subsystems = dilute(spin_system, '13C', 1)
    spin_system = subsystems[3]

    # Generate the basis
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}
    spin_system = basis(spin_system, bas)

    # Get isotropic Hamiltonian
    spin_system = assume(spin_system, 'nmr')
    H, _ = hamiltonian(spin_system)
    H = H.toarray()

    # Tidy up rounding errors
    H = (H + H.conj().T) / 2

    # Get the singlet state
    rho = singlet(spin_system, 2, 3)

    # Report the norm
    report(spin_system, f'Singlet state norm: {num2str(np.linalg.norm(rho.toarray(), 2))}')

    # Remove the part that does not commute with H
    # KEEP: 6892ce0447ac54e70ad555
    evals_h, EvH = np.linalg.eigh(H)
    rho_inv = remncomm(rho, EvH, evals_h)

    # Remove the unit part
    rho_inv = remtrace(rho_inv)

    # Report the norm
    report(
        spin_system,
        f'...of which commutes with H: '
        f'{num2str(np.linalg.norm(rho_inv.toarray() if hasattr(rho_inv, "toarray") else rho_inv, 2))}',
    )

    # Project out the ZZ component
    zz_state = state(spin_system, ['Lz', 'Lz'], [2, 3])
    zz_state_dense = zz_state.toarray() if hasattr(zz_state, 'toarray') else zz_state
    zz_state_dense = zz_state_dense / np.linalg.norm(zz_state_dense, 'fro')
    rho_inv_dense = rho_inv.toarray() if hasattr(rho_inv, 'toarray') else rho_inv
    rho_inv_dense = rho_inv_dense - zz_state_dense * np.trace(zz_state_dense.conj().T @ rho_inv_dense)

    # Report the norm
    report(spin_system, f'...of which is not ZZ: {num2str(np.linalg.norm(rho_inv_dense, 2))}')

    ## Apply offset and spin-lock, repeat process

    # Hamiltonian offset
    parameters = {'offset': 2850, 'spins': ['1H']}
    H = frqoffset(spin_system, H, parameters)

    # Spin-lock term at 1 kHz
    H = H + 2 * np.pi * 1000 * operator(spin_system, 'Lx', '1H')

    # Get the singlet state
    rho = singlet(spin_system, 2, 3)

    # Report the norm
    report(spin_system, f'Singlet state norm: {num2str(np.linalg.norm(rho.toarray(), 2))}')

    # Tidy up rounding errors
    H_dense = H.toarray() if hasattr(H, 'toarray') else H
    H_dense = (H_dense + H_dense.conj().T) / 2

    # Remove the part that does not commute with H
    # KEEP: bbf17886a82b3563605f09
    evals_h, EvH = np.linalg.eigh(H_dense)
    rho_inv = remncomm(rho, EvH, evals_h)

    # Remove the unit part
    rho_inv = remtrace(rho_inv)

    # Report the norm
    report(
        spin_system,
        f'...of which commutes with H: '
        f'{num2str(np.linalg.norm(rho_inv.toarray() if hasattr(rho_inv, "toarray") else rho_inv, 2))}',
    )

    # Project out the ZZ component
    zz_state = state(spin_system, ['Lz', 'Lz'], [2, 3])
    zz_state_dense = zz_state.toarray() if hasattr(zz_state, 'toarray') else zz_state
    zz_state_dense = zz_state_dense / np.linalg.norm(zz_state_dense, 'fro')
    rho_inv_dense = rho_inv.toarray() if hasattr(rho_inv, 'toarray') else rho_inv
    rho_inv_dense = rho_inv_dense - zz_state_dense * np.trace(zz_state_dense.conj().T @ rho_inv_dense)

    # Report the norm
    report(spin_system, f'...of which is not ZZ: {num2str(np.linalg.norm(rho_inv_dense, 2))}')

    spinach_capture(evals_h=evals_h)


if __name__ == '__main__':
    eigenstate_analysis()
