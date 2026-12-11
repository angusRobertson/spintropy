"""
Hamiltonian operator or superoperator and its rotational
decomposition. Descriptor and operator generation are parallelised.

Syntax:

    H, _ = hamiltonian(spin_system, operator_type)
    H, Q = hamiltonian(spin_system, operator_type, compute_aniso=True)

Parameters:

    in Liouville space, operator_type can be set to

         'left'  - produces left side product superoperator

         'right' - produces right side product superoperator

         'comm'  - produces commutation superoperator (default)

         'acomm' - produces anticommutation superoperator

    in Hilbert space this parameter is ignored.

    compute_aniso - if False (DEFAULT), Q is not built and comes
                    back None; if True, Q is built and returned.

                    THE DEFAULT IS THE CHEAP ONE: a caller that
                    wants Q says so; silence buys the cheap path.

Outputs:

    ALWAYS a 2-tuple, whatever compute_aniso says. Only the CONTENT
    of Q depends on the flag, never the shape of the return.

    H   - rotationally invariant part of the Hamiltonian

    Q   - irreducible components of the anisotropic part,
          use orientation() to get the full Hamiltonian
          at each specific orientation; None when compute_aniso
          is False

Note: the code has a few rather eccentric blocks that bring the
      memory footprint to the absolute minimum and work around
      the sparse matrix addition efficiency problem.

Note: bosonic mode terms declared in inter.modes are added to the
      invariant part H at their input orientation; the Q part and
      the orientation machinery refer to the spin subsystem only,
      for which rotations are well-defined.

Translated from hamiltonian.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de
    hannah.hogben@chem.ox.ac.uk
    d.savostyanov@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=hamiltonian.m

"""

from __future__ import annotations

import os
import time
import pickle
import numpy as np
import scipy.sparse as sps

from spintropy import (
    operator,
    clean_up,
    report,
    md5_hash,
    mprealloc,
    parfor,
    mat2sphten,
    num2str,
    scomponents,
)


def _hamiltonian_algorithm(n, descr, parfor_ss, operator_type):
    """One operator of the Hamiltonian descriptor."""

    # Get descriptor line
    d = descr[n]

    # Compute operator from specification
    if d['nS'] == -1:
        return operator(parfor_ss, d['opL'], [d['nL']], operator_type, 'xyz')
    else:
        return operator(parfor_ss, [d['opL'], d['opS']], [d['nL'], d['nS']], operator_type, 'xyz')


def _fmte(val: complex | float) -> str:
    """Format a possibly-complex value as num2str(val, '%+0.5e') does.

    The real part is printed with the format and, when the imaginary part
    is nonzero, the imaginary part with the same format followed by 'i',
    so that 1e6-1e6i reads +1.00000e+06-1.00000e+06i. Python's format()
    raises ValueError for complex numbers with a sign spec, so the two
    parts are formatted separately.
    """

    # Real part first
    text = format(float(np.real(val)), '+0.5e')

    # An imaginary part follows only when it is nonzero
    imaginary_part = float(np.imag(val))
    if imaginary_part != 0:
        text += format(imaginary_part, '+0.5e') + 'i'

    return text


# DIV: 7d1a0c171277b2f5cbf3f9
def hamiltonian(
    spin_system: dict, operator_type: str = 'comm', compute_aniso: bool = False
) -> tuple[sps.spmatrix, list | None]:
    """Builds the Hamiltonian operator or superoperator and its
    rotational decomposition."""

    # Check consistency
    _grumble(spin_system, operator_type)

    # Inform the user
    report(spin_system, 'building Hamiltonian descriptor...')

    # Get number of spins
    nspins = spin_system['comp']['nspins']

    # Preallocate spin number tables
    nL = np.zeros((nspins, 8), dtype=int)
    nS = np.zeros((nspins, 8), dtype=int)

    # Preallocate operator specifications
    opL = [['E'] * 8 for _ in range(nspins)]
    opS = [['E'] * 8 for _ in range(nspins)]

    # Preallocate isotropic Hamiltonian coefficients
    isotropic = np.zeros((nspins, 8), dtype=complex)

    # Preallocate spherical tensor coefficients
    # Rank 1 [+1, 0, -1], Rank 2 [+2, +1, 0, -1, -2]
    ist_coeff_1 = np.zeros((nspins, 8, 3), dtype=complex)
    ist_coeff_2 = np.zeros((nspins, 8, 5), dtype=complex)

    # Preallocate irreducible components
    # Rank 1 [+1, 0, -1], Rank 2 [+2, +1, 0, -1, -2]
    irr_comp_1 = np.zeros((nspins, 8, 3), dtype=complex)
    irr_comp_2 = np.zeros((nspins, 8, 5), dtype=complex)

    # Process Zeeman interactions and NQI
    for n in range(nspins):
        # Write the isotropic Zeeman part
        zeeman_strength = spin_system['inter']['zeeman']['strength'][n]

        if zeeman_strength == 'full':
            # Keep the carrier frequency
            zeeman_iso = np.trace(spin_system['inter']['zeeman']['matrix'][n]) / 3

            # Update the Hamiltonian
            if abs(zeeman_iso) > spin_system['tols']['liouv_zero']:
                # Inform the user
                report(spin_system, 'complete isotropic Zeeman interaction for spin ' + num2str(n + 1) + '...')
                report(spin_system, '           (Lz) x ' + num2str(zeeman_iso / (2 * np.pi)) + ' Hz')

                # Update the Hamiltonian descriptor
                nL[n, 1] = n
                opL[n][1] = 'Lz'
                isotropic[n, 1] = zeeman_iso

        elif zeeman_strength == 'secular':
            # Subtract the carrier frequency
            zeeman_iso = np.trace(spin_system['inter']['zeeman']['matrix'][n]) / 3 - spin_system['inter']['basefrqs'][n]

            # Update the Hamiltonian
            if abs(zeeman_iso) > spin_system['tols']['liouv_zero']:
                # Inform the user
                report(spin_system, 'offset isotropic Zeeman interaction for spin ' + num2str(n + 1) + '...')
                report(spin_system, '           (Lz) x ' + num2str(zeeman_iso / (2 * np.pi)) + ' Hz')

                # Update the Hamiltonian descriptor
                nL[n, 1] = n
                opL[n][1] = 'Lz'
                isotropic[n, 1] = zeeman_iso

        elif zeeman_strength == 'ignore':
            # Inform the user
            report(spin_system, 'isotropic Zeeman interaction ignored for spin ' + num2str(n + 1) + '.')

        else:
            # Bomb out with unexpected strength parameters
            # DIV: 25814f0f8467ec2f30b149
            raise ValueError('unknown strength specification for the Zeeman interaction of spin ' + num2str(n + 1))

        # Process anisotropic Zeeman and NQI if required
        if compute_aniso:
            # Get spherical tensor components for Zeeman interactions
            _, lam_zeeman, phi_zeeman = mat2sphten(spin_system['inter']['zeeman']['matrix'][n])

            # Only process significant Zeeman anisotropies
            if (
                np.linalg.norm(lam_zeeman) > spin_system['tols']['liouv_zero']
                or np.linalg.norm(phi_zeeman) > spin_system['tols']['liouv_zero']
            ):
                # Store coefficients
                for k in range(3):
                    irr_comp_1[n, k, :] = lam_zeeman
                    irr_comp_2[n, k, :] = phi_zeeman

                # Write irreducible spherical tensors
                z_strength = spin_system['inter']['zeeman']['strength'][n]

                if z_strength == 'full':
                    # Inform the user
                    report(spin_system, 'complete anisotropic Zeeman interaction for spin ' + num2str(n + 1) + '...')
                    if np.linalg.norm(lam_zeeman) > spin_system['tols']['liouv_zero']:
                        report(
                            spin_system, '  T[1,+1]:      -0.5*(Lp) x ' + num2str(lam_zeeman[0] / (2 * np.pi)) + ' Hz'
                        )
                        report(
                            spin_system, '  T[1,-1]:      -0.5*(Lm) x ' + num2str(lam_zeeman[2] / (2 * np.pi)) + ' Hz'
                        )
                    if np.linalg.norm(phi_zeeman) > spin_system['tols']['liouv_zero']:
                        report(
                            spin_system, '  T[2,+1]:      -0.5*(Lp) x ' + num2str(phi_zeeman[1] / (2 * np.pi)) + ' Hz'
                        )
                        report(
                            spin_system, '  T[2, 0]: sqrt(2/3)*(Lz) x ' + num2str(phi_zeeman[2] / (2 * np.pi)) + ' Hz'
                        )
                        report(
                            spin_system, '  T[2,-1]:       0.5*(Lm) x ' + num2str(phi_zeeman[3] / (2 * np.pi)) + ' Hz'
                        )

                    # Prepare spherical tensor descriptors
                    nL[n, 0] = n
                    opL[n][0] = 'L+'
                    ist_coeff_1[n, 0, 0] = -0.5
                    ist_coeff_2[n, 0, 1] = -0.5

                    nL[n, 1] = n
                    opL[n][1] = 'Lz'
                    ist_coeff_2[n, 1, 2] = np.sqrt(2 / 3)

                    nL[n, 2] = n
                    opL[n][2] = 'L-'
                    ist_coeff_1[n, 2, 2] = -0.5
                    ist_coeff_2[n, 2, 3] = +0.5

                elif z_strength == 'secular':
                    # Inform the user
                    report(
                        spin_system, 'Z part of the anisotropic Zeeman interaction for spin ' + num2str(n + 1) + '...'
                    )
                    report(spin_system, '  T[2, 0]: sqrt(2/3)*(Lz) x ' + num2str(phi_zeeman[2] / (2 * np.pi)) + ' Hz')

                    # Prepare spherical tensor descriptors
                    nL[n, 1] = n
                    opL[n][1] = 'Lz'
                    ist_coeff_2[n, 1, 2] = np.sqrt(2 / 3)

                elif z_strength == 'ignore':
                    # Inform the user
                    report(spin_system, 'anisotropic Zeeman interaction ignored for spin ' + num2str(n + 1) + '.')

                else:
                    # Bomb out with unexpected strength parameters
                    raise ValueError(
                        'unknown Zeeman interaction strength specification for spin ' + num2str(n + 1) + '.'
                    )

            # Process quadrupolar interactions, which sit on the diagonal of the coupling matrix
            nqi_matrix = spin_system['inter']['coupling']['matrix'][n][n]
            # Spectral 2-norm criterion
            if (
                nqi_matrix is not None
                and np.linalg.norm(nqi_matrix, 2) > 2 * np.pi * spin_system['tols']['inter_cutoff']
            ):
                # Get spherical tensor components for NQIs
                iso_quad, lam_quad, phi_quad = mat2sphten(nqi_matrix)

                # Catch disallowed components
                if np.linalg.norm(iso_quad) > 1e-6 * np.linalg.norm(phi_quad) or np.linalg.norm(
                    lam_quad
                ) > 1e-6 * np.linalg.norm(phi_quad):
                    raise ValueError('quadratic couplings must be traceless and symmetric.')

                # Store coefficients
                for k in range(3, 8):
                    irr_comp_1[n, k, :] = np.array([0, 0, 0])
                    irr_comp_2[n, k, :] = phi_quad

                # Process the coupling
                nqi_strength = spin_system['inter']['coupling']['strength'][n][n]

                if nqi_strength == 'strong':
                    # Inform the user
                    report(spin_system, 'complete quadratic coupling for spin ' + num2str(n + 1) + '...')
                    report(spin_system, '           T(2,+2) x ' + _fmte(phi_quad[0] / (2 * np.pi)) + ' Hz')
                    report(spin_system, '           T(2,+1) x ' + _fmte(phi_quad[1] / (2 * np.pi)) + ' Hz')
                    report(spin_system, '           T(2, 0) x ' + _fmte(phi_quad[2] / (2 * np.pi)) + ' Hz')
                    report(spin_system, '           T(2,-1) x ' + _fmte(phi_quad[3] / (2 * np.pi)) + ' Hz')
                    report(spin_system, '           T(2,-2) x ' + _fmte(phi_quad[4] / (2 * np.pi)) + ' Hz')

                    # Prepare spherical tensor descriptors
                    nL[n, 3] = n
                    opL[n][3] = 'T2,+2'
                    ist_coeff_2[n, 3, 0] = 1

                    nL[n, 4] = n
                    opL[n][4] = 'T2,+1'
                    ist_coeff_2[n, 4, 1] = 1

                    nL[n, 5] = n
                    opL[n][5] = 'T2,0'
                    ist_coeff_2[n, 5, 2] = 1

                    nL[n, 6] = n
                    opL[n][6] = 'T2,-1'
                    ist_coeff_2[n, 6, 3] = 1

                    nL[n, 7] = n
                    opL[n][7] = 'T2,-2'
                    ist_coeff_2[n, 7, 4] = 1

                elif nqi_strength == 'secular':
                    # Inform the user
                    report(spin_system, 'secular part of the quadratic coupling for spin ' + num2str(n + 1) + '...')
                    report(spin_system, '           T(2, 0) x ' + _fmte(phi_quad[2] / (2 * np.pi)) + ' Hz')

                    # Prepare spherical tensor descriptors
                    nL[n, 5] = n
                    opL[n][5] = 'T2,0'
                    ist_coeff_2[n, 5, 2] = 1

                elif nqi_strength == 'ignore':
                    # Inform the user
                    report(spin_system, 'quadratic coupling ignored for spin ' + num2str(n + 1) + '.')

                else:
                    # Bomb out with unexpected strength parameters
                    raise ValueError(
                        'unknown strength specification for the quadratic coupling of spin ' + num2str(n + 1)
                    )

    # Pack single-spin descriptor table as a list of dicts
    D1 = _pack_descriptor_1spin(
        nL,
        nS,
        opL,
        opS,
        isotropic,
        ist_coeff_1,
        ist_coeff_2,
        irr_comp_1,
        irr_comp_2,
        nspins,
        spin_system['tols']['liouv_zero'],
    )

    # Discover significant coupling tensors and build
    # interacting pair list
    coupling_matrix = spin_system['inter']['coupling']['matrix']
    pair_list = []
    for i in range(nspins):
        for j in range(nspins):
            if i != j:
                m = coupling_matrix[i][j]
                # Spectral 2-norm criterion
                if m is not None and np.linalg.norm(m, 2) > 2 * np.pi * spin_system['tols']['inter_cutoff']:
                    pair_list.append((i, j))

    n_pairs = len(pair_list)

    # Preallocate spin indices
    nL2 = np.zeros((n_pairs, 3, 3), dtype=int)
    nS2 = np.zeros((n_pairs, 3, 3), dtype=int)

    # Preallocate operator specifications
    opL2 = [[['E'] * 3 for _ in range(3)] for _ in range(n_pairs)]
    opS2 = [[['E'] * 3 for _ in range(3)] for _ in range(n_pairs)]

    # Preallocate isotropic Hamiltonian coefficients
    isotropic2 = np.zeros((n_pairs, 3, 3), dtype=complex)

    # Preallocate spherical tensor coefficients
    ist_coeff2_1 = np.zeros((n_pairs, 3, 3, 3), dtype=complex)
    ist_coeff2_2 = np.zeros((n_pairs, 3, 3, 5), dtype=complex)

    # Preallocate irreducible components
    irr_comp2_1 = np.zeros((n_pairs, 3, 3, 3), dtype=complex)
    irr_comp2_2 = np.zeros((n_pairs, 3, 3, 5), dtype=complex)

    # Loop over the pair list
    for idx in range(n_pairs):
        # Extract spin numbers
        L_spin = pair_list[idx][0]
        S_spin = pair_list[idx][1]

        # Get the isotropic coupling constant
        coupling_iso = np.trace(coupling_matrix[L_spin][S_spin]) / 3

        # Filter out small isotropic parts
        if abs(coupling_iso) > 2 * np.pi * spin_system['tols']['inter_cutoff']:
            # Process the coupling
            c_strength = spin_system['inter']['coupling']['strength'][L_spin][S_spin]

            if c_strength in ('strong', 'secular'):
                # Inform the user
                report(
                    spin_system,
                    'complete isotropic coupling for spins ' + num2str(L_spin + 1) + ',' + num2str(S_spin + 1) + '...',
                )
                report(spin_system, '           (LxSx+LySy+LzSz) x ' + num2str(coupling_iso / (2 * np.pi)) + ' Hz')

                # Update the Hamiltonian descriptor
                nL2[idx, 1, 1] = L_spin
                nS2[idx, 1, 1] = S_spin
                opL2[idx][1][1] = 'Lz'
                opS2[idx][1][1] = 'Lz'
                isotropic2[idx, 1, 1] = coupling_iso

                nL2[idx, 0, 2] = L_spin
                nS2[idx, 0, 2] = S_spin
                opL2[idx][0][2] = 'L+'
                opS2[idx][0][2] = 'L-'
                isotropic2[idx, 0, 2] = coupling_iso / 2

                nL2[idx, 2, 0] = L_spin
                nS2[idx, 2, 0] = S_spin
                opL2[idx][2][0] = 'L-'
                opS2[idx][2][0] = 'L+'
                isotropic2[idx, 2, 0] = coupling_iso / 2

            elif c_strength in ('z*', '*z', 'zz'):
                # Inform the user
                report(
                    spin_system,
                    '(z,z) part of the isotropic coupling for spins '
                    + num2str(L_spin + 1)
                    + ','
                    + num2str(S_spin + 1)
                    + '...',
                )
                report(spin_system, '           (LzSz) x ' + num2str(coupling_iso / (2 * np.pi)) + ' Hz')

                # Update the Hamiltonian descriptor
                nL2[idx, 1, 1] = L_spin
                nS2[idx, 1, 1] = S_spin
                opL2[idx][1][1] = 'Lz'
                opS2[idx][1][1] = 'Lz'
                isotropic2[idx, 1, 1] = coupling_iso

            elif c_strength in ('ignore', 'z+', 'z-', '+z', '-z', 'T(L,+1)', 'T(L,-1)'):
                # Inform the user
                report(
                    spin_system,
                    'isotropic coupling ignored for spins ' + num2str(L_spin + 1) + ',' + num2str(S_spin + 1) + '.',
                )

            else:
                # Bomb out with unexpected strength parameters
                raise ValueError(
                    'unknown strength specification for the bilinear '
                    'coupling between spins ' + num2str(L_spin + 1) + ' and ' + num2str(S_spin + 1)
                )

        # Process anisotropic part if required
        if compute_aniso:
            # Get spherical tensor components
            _, lam_coupling, phi_coupling = mat2sphten(coupling_matrix[L_spin][S_spin])

            # Only process significant interaction anisotropies
            if (
                np.linalg.norm(lam_coupling) > spin_system['tols']['liouv_zero']
                or np.linalg.norm(phi_coupling) > spin_system['tols']['liouv_zero']
            ):
                # Store coefficients
                for k in range(3):
                    for m in range(3):
                        irr_comp2_1[idx, k, m, :] = lam_coupling
                        irr_comp2_2[idx, k, m, :] = phi_coupling

                # Write irreducible spherical tensors
                c_strength = spin_system['inter']['coupling']['strength'][L_spin][S_spin]

                if c_strength == 'strong':
                    # Inform the user
                    report(
                        spin_system,
                        'complete anisotropic coupling for spins '
                        + num2str(L_spin + 1)
                        + ','
                        + num2str(S_spin + 1)
                        + '...',
                    )
                    if np.linalg.norm(lam_coupling) > spin_system['tols']['liouv_zero']:
                        report(
                            spin_system,
                            '  T[1,+1]:                  -0.5*(LpSz-LzSp) x '
                            + _fmte(lam_coupling[0] / (2 * np.pi))
                            + ' Hz',
                        )
                        report(
                            spin_system,
                            '  T[1, 0]:            -sqrt(1/8)*(LpSm-LmSp) x '
                            + _fmte(lam_coupling[1] / (2 * np.pi))
                            + ' Hz',
                        )
                        report(
                            spin_system,
                            '  T[1,-1]:                  -0.5*(LmSz-LzSm) x '
                            + _fmte(lam_coupling[2] / (2 * np.pi))
                            + ' Hz',
                        )
                    if np.linalg.norm(phi_coupling) > spin_system['tols']['liouv_zero']:
                        report(
                            spin_system,
                            '  T[2,+2]:                        0.5*(LpSp) x '
                            + _fmte(phi_coupling[0] / (2 * np.pi))
                            + ' Hz',
                        )
                        report(
                            spin_system,
                            '  T[2,+1]:                  -0.5*(LzSp+LpSz) x '
                            + _fmte(phi_coupling[1] / (2 * np.pi))
                            + ' Hz',
                        )
                        report(
                            spin_system,
                            '  T[2, 0]: sqrt(2/3)*(LzSz-0.25*(LpSm+LmSp)) x '
                            + _fmte(phi_coupling[2] / (2 * np.pi))
                            + ' Hz',
                        )
                        report(
                            spin_system,
                            '  T[2,-1]:                   0.5*(LzSm+LmSz) x '
                            + _fmte(phi_coupling[3] / (2 * np.pi))
                            + ' Hz',
                        )
                        report(
                            spin_system,
                            '  T[2,-2]:                        0.5*(LmSm) x '
                            + _fmte(phi_coupling[4] / (2 * np.pi))
                            + ' Hz',
                        )

                    # Prepare spherical tensor descriptors
                    _set_strong_coupling_descr(idx, L_spin, S_spin, nL2, nS2, opL2, opS2, ist_coeff2_1, ist_coeff2_2)

                elif c_strength == 'z*':
                    _set_zstar_coupling_descr(
                        spin_system,
                        idx,
                        L_spin,
                        S_spin,
                        lam_coupling,
                        phi_coupling,
                        nL2,
                        nS2,
                        opL2,
                        opS2,
                        ist_coeff2_1,
                        ist_coeff2_2,
                    )

                elif c_strength == '*z':
                    _set_starz_coupling_descr(
                        spin_system,
                        idx,
                        L_spin,
                        S_spin,
                        lam_coupling,
                        phi_coupling,
                        nL2,
                        nS2,
                        opL2,
                        opS2,
                        ist_coeff2_1,
                        ist_coeff2_2,
                    )

                elif c_strength == 'secular':
                    _set_secular_coupling_descr(
                        spin_system,
                        idx,
                        L_spin,
                        S_spin,
                        lam_coupling,
                        phi_coupling,
                        nL2,
                        nS2,
                        opL2,
                        opS2,
                        ist_coeff2_1,
                        ist_coeff2_2,
                    )

                elif c_strength == 'zz':
                    _set_zz_coupling_descr(
                        spin_system, idx, L_spin, S_spin, phi_coupling, nL2, nS2, opL2, opS2, ist_coeff2_2
                    )

                elif c_strength == 'z+':
                    _set_zplus_coupling_descr(
                        spin_system,
                        idx,
                        L_spin,
                        S_spin,
                        lam_coupling,
                        phi_coupling,
                        nL2,
                        nS2,
                        opL2,
                        opS2,
                        ist_coeff2_1,
                        ist_coeff2_2,
                    )

                elif c_strength == '+z':
                    _set_plusz_coupling_descr(
                        spin_system,
                        idx,
                        L_spin,
                        S_spin,
                        lam_coupling,
                        phi_coupling,
                        nL2,
                        nS2,
                        opL2,
                        opS2,
                        ist_coeff2_1,
                        ist_coeff2_2,
                    )

                elif c_strength == 'T(L,+1)':
                    _set_TLp1_coupling_descr(
                        spin_system,
                        idx,
                        L_spin,
                        S_spin,
                        lam_coupling,
                        phi_coupling,
                        nL2,
                        nS2,
                        opL2,
                        opS2,
                        ist_coeff2_1,
                        ist_coeff2_2,
                    )

                elif c_strength == 'z-':
                    _set_zminus_coupling_descr(
                        spin_system,
                        idx,
                        L_spin,
                        S_spin,
                        lam_coupling,
                        phi_coupling,
                        nL2,
                        nS2,
                        opL2,
                        opS2,
                        ist_coeff2_1,
                        ist_coeff2_2,
                    )

                elif c_strength == '-z':
                    _set_minusz_coupling_descr(
                        spin_system,
                        idx,
                        L_spin,
                        S_spin,
                        lam_coupling,
                        phi_coupling,
                        nL2,
                        nS2,
                        opL2,
                        opS2,
                        ist_coeff2_1,
                        ist_coeff2_2,
                    )

                elif c_strength == 'T(L,-1)':
                    _set_TLm1_coupling_descr(
                        spin_system,
                        idx,
                        L_spin,
                        S_spin,
                        lam_coupling,
                        phi_coupling,
                        nL2,
                        nS2,
                        opL2,
                        opS2,
                        ist_coeff2_1,
                        ist_coeff2_2,
                    )

                elif c_strength == 'ignore':
                    # Inform the user
                    report(
                        spin_system,
                        'anisotropic coupling ignored for spins '
                        + num2str(L_spin + 1)
                        + ','
                        + num2str(S_spin + 1)
                        + '.',
                    )

                else:
                    # Bomb out with unexpected strength parameters
                    raise ValueError(
                        'unknown strength spec for the bilinear '
                        'coupling between spins ' + num2str(L_spin + 1) + ' and ' + num2str(S_spin + 1)
                    )

    # Pack two-spin descriptor table
    D2 = _pack_descriptor_2spin(
        nL2,
        nS2,
        opL2,
        opS2,
        isotropic2,
        ist_coeff2_1,
        ist_coeff2_2,
        irr_comp2_1,
        irr_comp2_2,
        n_pairs,
        spin_system['tols']['liouv_zero'],
    )

    # Merge descriptors
    descr = D1 + D2
    nterms = len(descr)
    report(spin_system, num2str(nterms) + ' unique operators in the Hamiltonian descriptor.')

    # Load the cache record if one exists
    # BUG: 7afe63433fa091779c8bac
    filename = None
    if 'ham_cache' in spin_system['sys'].get('enable', []):
        # Combine descriptor, operator type, isotopes, basis, giant terms, and modes
        # KEEP: fedfab67a5336bab7275a4
        if 'modes' in spin_system['inter']:
            ham_hash = md5_hash(
                [
                    descr,
                    operator_type,
                    spin_system['comp']['iso_hash'],
                    spin_system['bas']['basis_hash'],
                    spin_system['inter']['giant'],
                    spin_system['inter']['modes'],
                    spin_system['inter']['basefrqs'],
                    compute_aniso,
                ]
            )

        else:
            ham_hash = md5_hash(
                [
                    descr,
                    operator_type,
                    spin_system['comp']['iso_hash'],
                    spin_system['bas']['basis_hash'],
                    spin_system['inter']['giant'],
                    compute_aniso,
                ]
            )

        # Include rounding and storage policy in the cache identity
        ham_hash = md5_hash(
            [
                ham_hash,
                spin_system['tols']['liouv_zero'],
                spin_system['tols']['small_matrix'],
                spin_system['tols']['dense_matrix'],
                'clean-up' in spin_system['sys']['disable'],
            ]
        )

        # Generate the cache record name in the scratch directory
        filename = os.path.join(spin_system['sys']['scratch'], 'spinach_ham_' + ham_hash + '.pkl')

        # Check if the file exists
        if os.path.isfile(filename):
            # Try to use
            try:
                # Try to load
                with open(filename, 'rb') as fh:
                    cached_data = pickle.load(fh)

                # Check load success and let the user know
                if compute_aniso and len(cached_data) == 2:
                    report(spin_system, 'cache record found and loaded.')
                    return cached_data[0], cached_data[1]
                elif not compute_aniso:
                    report(spin_system, 'cache record found and loaded.')
                    # The cache file holds a bare H here; ham_hash covers
                    # compute_aniso, so a False record never reaches a True caller
                    return cached_data, None

            except Exception:
                # Do not make a fuss on fail
                report(spin_system, 'could not read the cache record, recomputing...')

        else:
            # Let the user know the Hamiltonian is being computed
            report(spin_system, 'cache record not found, computing...')

    # Strip the spin system object down to minimum size
    parfor_ss = {
        'sys': spin_system['sys'],
        'tols': spin_system['tols'],
        'bas': spin_system['bas'],
        'comp': spin_system['comp'],
    }

    # Build component operators in XYZ form
    report(spin_system, 'building individual operators...')
    t_start = time.time()

    # Parfor progress updater
    progress_state = {'done': 0, 'last_toc': 0.0}

    def parfor_progr():
        progress_state['done'] += 1
        elapsed = time.time() - t_start
        if (elapsed - progress_state['last_toc'] > 5) or (progress_state['done'] == nterms):
            report(
                spin_system,
                num2str(progress_state['done'])
                + '/'
                + num2str(nterms)
                + ' operators done, '
                + num2str(progress_state['done'] / elapsed)
                + ' operators per second.',
            )
            progress_state['last_toc'] = elapsed

    # Parallel operator construction loop
    oper = parfor(
        _hamiltonian_algorithm,
        range(nterms),
        (descr, parfor_ss, operator_type),
        progress=parfor_progr,
    )

    # Inform the user
    elapsed = time.time() - t_start
    report(spin_system, 'operator construction took ' + num2str(elapsed) + ' seconds')
    report(spin_system, 'assembling the Hamiltonian...')
    t_start = time.time()

    # Get matrix dimension
    dim = mprealloc(spin_system, 0).shape[0]

    # Preallocate index arrays
    max_nnz = 0
    for n in range(nterms):
        if abs(descr[n]['isotropic']) > spin_system['tols']['liouv_zero']:
            max_nnz += oper[n].shape[0]

    rows = np.zeros(max_nnz, dtype=int)
    cols = np.zeros(max_nnz, dtype=int)
    vals = np.zeros(max_nnz, dtype=complex)
    curr_idx = 0

    # Assemble isotropic part in indexed form
    for n in range(nterms):
        if abs(descr[n]['isotropic']) > spin_system['tols']['liouv_zero']:
            curr_oper = oper[n]
            curr_oper_nnz = curr_oper.shape[0]
            if curr_oper_nnz > 0:
                idx_range = slice(curr_idx, curr_idx + curr_oper_nnz)
                rows[idx_range] = curr_oper[:, 0].real.astype(int)
                cols[idx_range] = curr_oper[:, 1].real.astype(int)
                vals[idx_range] = descr[n]['isotropic'] * curr_oper[:, 2]
                curr_idx += curr_oper_nnz

    # Convert to sparse matrix
    if curr_idx == 0:
        H = mprealloc(spin_system, 0)
    else:
        H = sps.csc_matrix((vals[:curr_idx], (rows[:curr_idx], cols[:curr_idx])), shape=(dim, dim))
        H = clean_up(spin_system, H, spin_system['tols']['liouv_zero'])

    # Assemble anisotropic part
    Q = None
    if compute_aniso:
        # Rank loop
        Q = [None, None]
        for r in range(1, 3):
            # Preallocate output
            Q[r - 1] = [[None] * (2 * r + 1) for _ in range(2 * r + 1)]

            # Projection loops
            for m_idx in range(2 * r + 1):
                for k_idx in range(2 * r + 1):
                    # Preallocate index arrays
                    max_nnz = 0
                    for n in range(nterms):
                        # Ranks 1 and 2 sit one after the other in the flat coefficient lists
                        coeff = descr[n]['ist_coeff'][r * r + k_idx - 1] * descr[n]['irr_comp'][r * r + m_idx - 1]
                        if abs(coeff) > spin_system['tols']['liouv_zero']:
                            max_nnz += oper[n].shape[0]

                    rows_q = np.zeros(max_nnz, dtype=int)
                    cols_q = np.zeros(max_nnz, dtype=int)
                    vals_q = np.zeros(max_nnz, dtype=complex)
                    curr_idx_q = 0

                    # Assemble anisotropic part in indexed form
                    for n in range(nterms):
                        coeff = descr[n]['ist_coeff'][r * r + k_idx - 1] * descr[n]['irr_comp'][r * r + m_idx - 1]
                        if abs(coeff) > spin_system['tols']['liouv_zero']:
                            curr_oper = oper[n]
                            curr_oper_nnz = curr_oper.shape[0]
                            if curr_oper_nnz > 0:
                                idx_range = slice(curr_idx_q, curr_idx_q + curr_oper_nnz)
                                rows_q[idx_range] = curr_oper[:, 0].real.astype(int)
                                cols_q[idx_range] = curr_oper[:, 1].real.astype(int)
                                vals_q[idx_range] = coeff * curr_oper[:, 2]
                                curr_idx_q += curr_oper_nnz

                    # Convert to sparse matrix
                    if curr_idx_q == 0:
                        Q[r - 1][k_idx][m_idx] = mprealloc(spin_system, 0)
                    else:
                        J = sps.csc_matrix(
                            (vals_q[:curr_idx_q], (rows_q[:curr_idx_q], cols_q[:curr_idx_q])), shape=(dim, dim)
                        )
                        Q[r - 1][k_idx][m_idx] = clean_up(spin_system, J, spin_system['tols']['liouv_zero'])

    # Inform the user
    elapsed = time.time() - t_start
    report(spin_system, 'Hamiltonian assembly took ' + num2str(elapsed) + ' seconds')

    # Process giant spin Hamiltonian terms
    if compute_aniso and spin_system['inter'].get('giant') is not None:
        giant = spin_system['inter']['giant']
        if giant.get('coeff') is not None and len(giant['coeff']) > 0:
            # Detect the maximum spherical rank
            max_rank = max((len(c) for c in giant['coeff'] if c is not None), default=0)
            report(spin_system, 'maximum spherical rank in the giant spin Hamiltonian: ' + num2str(max_rank))

            # Expand the data structure
            while len(Q) < max_rank:
                r = len(Q) + 1
                new_block = [[mprealloc(spin_system, 0)] * (2 * r + 1) for _ in range(2 * r + 1)]
                Q.append(new_block)

            # Build the Hamiltonian
            for n in range(nspins):
                if giant['coeff'][n] is None or len(giant['coeff'][n]) == 0:
                    continue

                # Loop over spherical ranks
                for r in range(1, len(giant['coeff'][n]) + 1):
                    g_strength = giant['strength'][n]

                    if g_strength == 'strong':
                        # Inform the user
                        report(
                            spin_system,
                            'complete giant spin Hamiltonian of rank '
                            + num2str(r)
                            + ' for spin '
                            + num2str(n + 1)
                            + '...',
                        )

                        # Loop over spherical tensor indices
                        for k in range(2 * r + 1):
                            # Build the tensor spec
                            ist_spec = 'T' + num2str(r) + ',' + num2str(r - k)

                            # Inform the user
                            report(
                                spin_system,
                                '           '
                                + ist_spec
                                + ' x '
                                + _fmte(giant['coeff'][n][r - 1][k] / (2 * np.pi))
                                + ' Hz',
                            )

                            # Get the irreducible spherical tensor
                            T = operator(spin_system, [ist_spec], [n], operator_type)

                            # Loop over coefficient indices
                            for m in range(2 * r + 1):
                                # Operator building
                                Q[r - 1][k][m] = Q[r - 1][k][m] + T * giant['coeff'][n][r - 1][m]

                    elif g_strength == 'secular':
                        # Inform the user
                        report(
                            spin_system,
                            'secular giant spin Hamiltonian of rank '
                            + num2str(r)
                            + ' for spin '
                            + num2str(n + 1)
                            + '...',
                        )

                        # Build the tensor spec
                        ist_spec = 'T' + num2str(r) + ',0'

                        # Inform the user
                        report(
                            spin_system,
                            '           ' + ist_spec + ' x ' + _fmte(giant['coeff'][n][r - 1][r] / (2 * np.pi)) + ' Hz',
                        )

                        # Only use the zero projection for T_lm
                        T = operator(spin_system, [ist_spec], [n], operator_type)

                        # Loop over coefficient indices
                        for m in range(2 * r + 1):
                            # Operator building
                            Q[r - 1][r][m] = Q[r - 1][r][m] + T * giant['coeff'][n][r - 1][m]

                    elif g_strength == 'ignore':
                        # Tell the user
                        report(
                            spin_system,
                            'giant spin Hamiltonian terms of rank '
                            + num2str(r)
                            + ' for spin '
                            + num2str(n + 1)
                            + ' have been ignored.',
                        )

    # Process bosonic mode terms
    if 'modes' in spin_system['inter']:
        # Catch missing mode assumption information
        if 'strength' not in spin_system['inter']['modes']:
            raise ValueError('mode assumption information is missing, run assume() before calling this function.')

        # Shorthands for mode information and term strengths
        modes = spin_system['inter']['modes']
        mstr = modes['strength']

        # Locate bosonic modes
        mode_list = np.flatnonzero(np.array([t in ('C', 'V', 'T') for t in spin_system['comp']['types']]))

        # Decide mode energy reference frequencies
        mode_refs = np.zeros(nspins)
        if mstr['frqs'] == 'offset':
            # Build the particle connectivity graph from every coupling channel
            chan_flds = ('exchange', 'dispersive', 'kerr', 'longitudinal', 'coupling_mod', 'zeeman_mod')
            conmat = np.eye(nspins, dtype=bool)
            for name in chan_flds:
                cells = modes[name]
                for i in range(nspins):
                    for j in range(nspins):
                        if cells[i][j] is not None:
                            conmat[i, j] = True
            conmat = sps.csc_matrix(conmat | conmat.T)

            # Loop over connected subgraphs
            sci = scomponents(conmat)
            for n in np.unique(sci):
                # Find member particles and member spins
                members = np.flatnonzero(sci == n)
                spins_in = members[np.array([spin_system['comp']['types'][int(m)] == 'S' for m in members])]

                # Move on if the subgraph has no modes
                if not np.any(np.isin(members, mode_list)):
                    continue

                # Mode frame runs at the magnitude of the connected spin carrier
                if spins_in.size == 0:
                    omega_ref = 0.0
                else:
                    carrier_frqs = spin_system['inter']['basefrqs'][spins_in]
                    if np.any(np.abs(carrier_frqs - carrier_frqs[0]) > spin_system['tols']['liouv_zero']):
                        raise ValueError('modes coupled to multiple spin species do not have a unique carrier.')
                    omega_ref = abs(carrier_frqs[0])

                # Assign the reference to member modes without declared carriers
                # DIV: 6ed34b67873dd5090804d6
                # KEEP: 99c4d35c5618b878f2e4e1
                sub_modes = np.intersect1d(members, mode_list)
                no_carr = sub_modes[modes['carriers'][sub_modes] == 0]
                mode_refs[no_carr] = omega_ref

                # Declared carriers must agree with the connected spin carrier
                # KEEP: 16bf4b6f55ae395eab018b
                for k in sub_modes:
                    if (
                        modes['carriers'][k] > 0
                        and omega_ref > 0
                        and abs(modes['carriers'][k] - omega_ref) > spin_system['tols']['liouv_zero'] * omega_ref
                    ):
                        raise ValueError(
                            'bosonic mode '
                            + num2str(k + 1)
                            + ' declares a carrier of '
                            + num2str(modes['carriers'][k] / (2 * np.pi))
                            + ' Hz, but the spins it is connected to have a carrier of '
                            + num2str(omega_ref / (2 * np.pi))
                            + ' Hz.'
                        )

            # Report modes that have been left at their laboratory frequency
            stray_modes = mode_list[
                (mode_refs[mode_list] == 0)
                & (modes['carriers'][mode_list] == 0)
                & (np.abs(modes['frqs'][mode_list]) > spin_system['tols']['liouv_zero'])
            ]
            for k in stray_modes:
                report(
                    spin_system,
                    'WARNING - bosonic mode '
                    + num2str(k + 1)
                    + ' has no carrier reference, it stays at its laboratory frequency of '
                    + num2str(modes['frqs'][k] / (2 * np.pi))
                    + ' Hz.',
                )

        # Process mode energy terms
        # TODO: bb3ad7286128ffc3455a92
        for k in mode_list:
            if mstr['frqs'] in ('full', 'offset'):
                # Subtract the reference frequency
                omega = modes['frqs'][k] - mode_refs[k]

                # Update the Hamiltonian
                if abs(omega) > spin_system['tols']['liouv_zero']:
                    # Inform the user
                    report(spin_system, 'energy term for bosonic mode ' + num2str(k + 1) + '...')
                    report(spin_system, '           (N) x ' + num2str(omega / (2 * np.pi)) + ' Hz')

                    # Add to the invariant part
                    H = H + omega * operator(spin_system, ['N'], [k], operator_type)

                elif (mode_refs[k] != 0) or (modes['carriers'][k] > 0):
                    # Inform the user
                    report(spin_system, 'bosonic mode ' + num2str(k + 1) + ' is on resonance with its carrier.')

            elif mstr['frqs'] == 'ignore':
                # Inform the user
                report(spin_system, 'energy term ignored for bosonic mode ' + num2str(k + 1) + '.')

            else:
                # Bomb out with unexpected strength parameters
                raise ValueError('unknown strength specification for the energy of mode ' + num2str(k + 1))

        # Process mode anharmonicity terms
        # KEEP: a66134fd5637fa6ba8aa2b
        for k in mode_list:
            if abs(modes['anharms'][k]) > spin_system['tols']['liouv_zero']:
                if mstr['anharms'] == 'full':
                    # Inform the user
                    report(spin_system, 'anharmonicity term for bosonic mode ' + num2str(k + 1) + '...')
                    report(
                        spin_system,
                        '           (1/2)*(CCAA) x ' + num2str(modes['anharms'][k] / (2 * np.pi)) + ' Hz',
                    )

                    # Add to the invariant part
                    H = H + (modes['anharms'][k] / 2) * operator(spin_system, ['CCAA'], [k], operator_type)

                elif mstr['anharms'] == 'ignore':
                    # Inform the user
                    report(spin_system, 'anharmonicity term ignored for bosonic mode ' + num2str(k + 1) + '.')

                else:
                    # Bomb out with unexpected strength parameters
                    raise ValueError('unknown strength specification for the anharmonicity of mode ' + num2str(k + 1))

        # Process exchange coupling terms
        xrows, xcols = _find_nonempty(modes['exchange'])
        for n in range(len(xrows)):
            # Extract indices and the coupling constant
            xr = xrows[n]
            xc = xcols[n]
            xj = modes['exchange'][xr][xc]

            # Process the coupling
            if mstr['exchange'] in ('strong', 'rwa', 'nonelec'):
                # Distinguish mode-mode and spin-mode pairs
                if xr in mode_list and xc in mode_list:
                    # Inform the user
                    report(
                        spin_system,
                        'flip-flop exchange coupling for modes ' + num2str(xr + 1) + ',' + num2str(xc + 1) + '...',
                    )
                    report(spin_system, '           (CrAn+AnCr) x ' + num2str(xj / (2 * np.pi)) + ' Hz')

                    # Add the flip-flop terms between modes
                    H = H + xj * (
                        operator(spin_system, ['C', 'A'], [xr, xc], operator_type)
                        + operator(spin_system, ['A', 'C'], [xr, xc], operator_type)
                    )

                    # Add the counter-rotating terms unless the RWA applies
                    if mstr['exchange'] != 'rwa':
                        # Inform the user
                        report(spin_system, '           (CrCr+AnAn) x ' + num2str(xj / (2 * np.pi)) + ' Hz')

                        # Add the counter-rotating terms
                        H = H + xj * (
                            operator(spin_system, ['C', 'C'], [xr, xc], operator_type)
                            + operator(spin_system, ['A', 'A'], [xr, xc], operator_type)
                        )

                else:
                    # Identify the spin and the mode
                    if xr in mode_list:
                        ms = xr
                        ss = xc
                    else:
                        ms = xc
                        ss = xr

                    # Electron-mode exchange is not secular in the rotating frame
                    if mstr['exchange'] == 'nonelec' and spin_system['comp']['isotopes'][ss][0] == 'E':
                        # Inform the user and move on
                        report(
                            spin_system,
                            'exchange coupling ignored for particles ' + num2str(xr + 1) + ',' + num2str(xc + 1) + '.',
                        )
                        continue

                    # Co-rotating branch follows the sign of the spin carrier
                    if spin_system['inter']['basefrqs'][ss] < 0:
                        co_ops = ['C', 'A']
                        co_tag = '(L+Cr+L-An)'
                        ctr_tag = '(L+An+L-Cr)'
                    else:
                        co_ops = ['A', 'C']
                        co_tag = '(L+An+L-Cr)'
                        ctr_tag = '(L+Cr+L-An)'

                    # Inform the user
                    report(
                        spin_system,
                        'Jaynes-Cummings exchange coupling for spin '
                        + num2str(ss + 1)
                        + ' and mode '
                        + num2str(ms + 1)
                        + '...',
                    )
                    report(spin_system, '           ' + co_tag + ' x ' + num2str(xj / (2 * np.pi)) + ' Hz')

                    # Add the flip-flop terms between the spin and the mode
                    H = H + xj * (
                        operator(spin_system, ['L+', co_ops[0]], [ss, ms], operator_type)
                        + operator(spin_system, ['L-', co_ops[1]], [ss, ms], operator_type)
                    )

                    # Add the counter-rotating terms unless the RWA applies
                    if mstr['exchange'] != 'rwa':
                        # Inform the user
                        report(spin_system, '           ' + ctr_tag + ' x ' + num2str(xj / (2 * np.pi)) + ' Hz')

                        # Add the counter-rotating terms
                        H = H + xj * (
                            operator(spin_system, ['L+', co_ops[1]], [ss, ms], operator_type)
                            + operator(spin_system, ['L-', co_ops[0]], [ss, ms], operator_type)
                        )

            elif mstr['exchange'] == 'ignore':
                # Inform the user
                report(
                    spin_system,
                    'exchange coupling ignored for particles ' + num2str(xr + 1) + ',' + num2str(xc + 1) + '.',
                )

            else:
                # Bomb out with unexpected strength parameters
                raise ValueError(
                    'unknown strength specification for the exchange coupling of particles '
                    + num2str(xr + 1)
                    + ','
                    + num2str(xc + 1)
                )

        # Process cross-Kerr coupling terms
        xrows, xcols = _find_nonempty(modes['kerr'])
        for n in range(len(xrows)):
            # Extract indices and the coupling constant
            xr = xrows[n]
            xc = xcols[n]
            xj = modes['kerr'][xr][xc]

            # Process the coupling
            if mstr['kerr'] == 'full':
                # Inform the user
                report(spin_system, 'cross-Kerr coupling for modes ' + num2str(xr + 1) + ',' + num2str(xc + 1) + '...')
                report(spin_system, '           (N)x(N) x ' + num2str(xj / (2 * np.pi)) + ' Hz')

                # Add to the invariant part
                H = H + xj * operator(spin_system, ['N', 'N'], [xr, xc], operator_type)

            elif mstr['kerr'] == 'ignore':
                # Inform the user
                report(
                    spin_system,
                    'cross-Kerr coupling ignored for modes ' + num2str(xr + 1) + ',' + num2str(xc + 1) + '.',
                )

            else:
                # Bomb out with unexpected strength parameters
                raise ValueError(
                    'unknown strength specification for the cross-Kerr coupling of modes '
                    + num2str(xr + 1)
                    + ','
                    + num2str(xc + 1)
                )

        # Process longitudinal coupling terms
        xrows, xcols = _find_nonempty(modes['longitudinal'])
        for n in range(len(xrows)):
            # Extract indices and the coupling constant
            xr = xrows[n]
            xc = xcols[n]
            xj = modes['longitudinal'][xr][xc]

            # Process the coupling
            if mstr['longitudinal'] == 'full':
                # Distinguish mode-mode and spin-mode pairs
                if xr in mode_list and xc in mode_list:
                    # Inform the user
                    report(
                        spin_system,
                        'radiation pressure coupling with the number operator on mode '
                        + num2str(xr + 1)
                        + ' and the quadrature on mode '
                        + num2str(xc + 1)
                        + '...',
                    )
                    report(spin_system, '           N(Cr+An)/sqrt(2) x ' + num2str(xj / (2 * np.pi)) + ' Hz')

                    # Add to the invariant part
                    H = H + (xj / np.sqrt(2)) * (
                        operator(spin_system, ['N', 'C'], [xr, xc], operator_type)
                        + operator(spin_system, ['N', 'A'], [xr, xc], operator_type)
                    )

                else:
                    # Identify the spin and the mode
                    if xr in mode_list:
                        ms = xr
                        ss = xc
                    else:
                        ms = xc
                        ss = xr

                    # Inform the user
                    report(
                        spin_system,
                        'longitudinal coupling for spin ' + num2str(ss + 1) + ' and mode ' + num2str(ms + 1) + '...',
                    )
                    report(spin_system, '           Lz(Cr+An)/sqrt(2) x ' + num2str(xj / (2 * np.pi)) + ' Hz')

                    # Add to the invariant part
                    H = H + (xj / np.sqrt(2)) * (
                        operator(spin_system, ['Lz', 'C'], [ss, ms], operator_type)
                        + operator(spin_system, ['Lz', 'A'], [ss, ms], operator_type)
                    )

            elif mstr['longitudinal'] == 'ignore':
                # Inform the user
                report(
                    spin_system,
                    'longitudinal coupling ignored for particles ' + num2str(xr + 1) + ',' + num2str(xc + 1) + '.',
                )

            else:
                # Bomb out with unexpected strength parameters
                raise ValueError(
                    'unknown strength specification for the longitudinal coupling of particles '
                    + num2str(xr + 1)
                    + ','
                    + num2str(xc + 1)
                )

        # Process dispersive coupling terms
        xrows, xcols = _find_nonempty(modes['dispersive'])
        for n in range(len(xrows)):
            # Extract indices and the coupling constant
            xr = xrows[n]
            xc = xcols[n]
            xj = modes['dispersive'][xr][xc]

            # Identify the spin and the mode
            # KEEP: 75d7364aded32e353e8fb8
            if xr in mode_list:
                ms = xr
                ss = xc
            else:
                ms = xc
                ss = xr

            # Process the coupling
            if mstr['dispersive'] == 'full':
                # Inform the user
                report(
                    spin_system,
                    'dispersive coupling for spin ' + num2str(ss + 1) + ' and mode ' + num2str(ms + 1) + '...',
                )
                report(spin_system, '           Lz(N) x ' + num2str(xj / (2 * np.pi)) + ' Hz')

                # Add to the invariant part
                H = H + xj * operator(spin_system, ['Lz', 'N'], [ss, ms], operator_type)

            elif mstr['dispersive'] == 'ignore':
                # Inform the user
                report(
                    spin_system,
                    'dispersive coupling ignored for particles ' + num2str(xr + 1) + ',' + num2str(xc + 1) + '.',
                )

            else:
                # Bomb out with unexpected strength parameters
                raise ValueError(
                    'unknown strength specification for the dispersive coupling of particles '
                    + num2str(xr + 1)
                    + ','
                    + num2str(xc + 1)
                )

        # Process spin Hamiltonian modulation terms
        # DIV: bde217236e31c563da54d5
        for mod_name in ('coupling_mod', 'zeeman_mod'):
            # Find declared modulation entries
            xrows, xcols = _find_nonempty(modes[mod_name])

            # Move on if no entries are declared
            if len(xrows) == 0:
                continue

            # Decide the retention
            if mstr[mod_name] == 'ignore':
                # Inform the user
                report(spin_system, mod_name + ' terms ignored.')

            elif mstr[mod_name] == 'full':
                # Loop over mode pairs
                for n in range(len(xrows)):
                    # Extract mode indices and derivative orders
                    k1 = xrows[n]
                    k2 = xcols[n]
                    dorders = modes[mod_name][k1][k2]

                    # Loop over derivative orders
                    for m in range(len(dorders)):
                        # Move on if this order is not declared
                        if dorders[m] is None:
                            continue

                        # Get the mode quadrature factor expansion
                        # KEEP: 45178b2f02926da3008352
                        mops, midx, mcoeff = _mode_quads(m + 1, k1, k2)

                        # Find declared spin blocks
                        if mod_name == 'coupling_mod':
                            srows, scols = _find_nonempty(dorders[m])
                        else:
                            scols = _find_nonempty_flat(dorders[m])
                            srows = [0] * len(scols)

                        # Loop over spin blocks
                        for q_idx in range(len(srows)):
                            # Extract the spin indices and the derivative block
                            ns = srows[q_idx]
                            ps = scols[q_idx]
                            if mod_name == 'coupling_mod':
                                dblock = np.asarray(dorders[m][ns][ps])
                            else:
                                dblock = np.asarray(dorders[m][ps])

                            # Adjust indexing for field derivative vectors
                            if mod_name == 'zeeman_mod':
                                ns = ps

                            # Move on if the block is insignificant
                            if np.linalg.norm(dblock.ravel(), 2) < spin_system['tols']['liouv_zero']:
                                continue

                            # Catch spin-1/2 quadratic forms
                            if mod_name == 'coupling_mod' and ns == ps and spin_system['comp']['mults'][ns] == 2:
                                report(
                                    spin_system,
                                    'same-spin modulation term is zero for spin-1/2 particle '
                                    + num2str(ns + 1)
                                    + ', skipped.',
                                )
                                continue

                            # Inform the user
                            report(
                                spin_system,
                                mod_name
                                + ' term, order '
                                + num2str(m + 1)
                                + ', modes '
                                + num2str(k1 + 1)
                                + ','
                                + num2str(k2 + 1)
                                + ', spin block '
                                + num2str(ns + 1)
                                + ','
                                + num2str(ps + 1)
                                + ', norm '
                                + num2str(np.linalg.norm(dblock.ravel(), 2) / (2 * np.pi))
                                + ' Hz',
                            )

                            # Get the spin operator factor expansion
                            sops, sidx, scoeff = _spin_facts(dblock, ns, ps)

                            # Assemble the operator products
                            for p in range(len(sops)):
                                for q in range(len(mops)):
                                    coeff = scoeff[p] * mcoeff[q]
                                    if abs(coeff) > spin_system['tols']['liouv_zero']:
                                        H = H + coeff * operator(
                                            spin_system,
                                            list(sops[p]) + list(mops[q]),
                                            list(sidx[p]) + list(midx[q]),
                                            operator_type,
                                        )

            else:
                # Bomb out with unexpected strength parameters
                raise ValueError('unknown strength specification for ' + mod_name + ' terms.')

    # Remind the user about the anisotropic part
    if not compute_aniso:
        report(spin_system, 'WARNING - only the isotropic part has been returned.')

    # Warn about all-zero Hamiltonians
    if not compute_aniso:
        h_nnz = H.nnz if sps.issparse(H) else np.count_nonzero(H)
        if h_nnz == 0:
            report(spin_system, 'WARNING - the Hamiltonian is ALL ZERO.')

    # Write the cache record if caching is beneficial
    if 'ham_cache' in spin_system['sys'].get('enable', []):
        elapsed_total = time.time() - t_start
        if elapsed_total > 0.1 and filename is not None:
            # Do not fight other workers
            if not os.path.isfile(filename):
                # Try to save
                try:
                    # H and Q parts
                    if compute_aniso:
                        with open(filename, 'wb') as fh:
                            pickle.dump((H, Q), fh, protocol=pickle.HIGHEST_PROTOCOL)
                    else:
                        with open(filename, 'wb') as fh:
                            pickle.dump(H, fh, protocol=pickle.HIGHEST_PROTOCOL)
                    report(spin_system, 'cache record saved.')

                except Exception:
                    # Do not make a fuss on fail
                    report(spin_system, 'could not save cache record.')

        elif filename is not None:
            # Tell the user that caching is pointless here
            report(spin_system, 'cache record not worth saving.')

    # Return the results, a 2-tuple whatever compute_aniso says; only Q's content depends on it
    return (H, Q) if compute_aniso else (H, None)


def _pack_descriptor_1spin(
    nL: np.ndarray,
    nS: np.ndarray,
    opL: list[list[str]],
    opS: list[list[str]],
    isotropic: np.ndarray,
    ist_coeff_1: np.ndarray,
    ist_coeff_2: np.ndarray,
    irr_comp_1: np.ndarray,
    irr_comp_2: np.ndarray,
    nspins: int,
    liouv_zero: int | float | np.integer | np.floating,
) -> list[dict]:
    """Packs single-spin descriptor arrays into a list of dicts,
    filtering out insignificant rows."""

    descr = []
    for n in range(nspins):
        for col in range(8):
            iso_val = isotropic[n, col]
            ist_vec = np.concatenate([ist_coeff_1[n, col, :], ist_coeff_2[n, col, :]])
            irr_vec = np.concatenate([irr_comp_1[n, col, :], irr_comp_2[n, col, :]])

            # Kill insignificant rows
            mask_a = abs(iso_val) < liouv_zero
            mask_b = np.sum(np.abs(irr_vec)) < liouv_zero
            mask_c = np.sum(np.abs(ist_vec)) < liouv_zero
            if mask_a and (mask_b or mask_c):
                continue

            descr.append(
                {
                    'nL': int(nL[n, col]),
                    'nS': -1,
                    'opL': opL[n][col],
                    'opS': opS[n][col],
                    'isotropic': complex(iso_val),
                    'ist_coeff': ist_vec.copy(),
                    'irr_comp': irr_vec.copy(),
                }
            )

    return descr


def _pack_descriptor_2spin(
    nL2: np.ndarray,
    nS2: np.ndarray,
    opL2: list[list[list[str]]],
    opS2: list[list[list[str]]],
    isotropic2: np.ndarray,
    ist_coeff2_1: np.ndarray,
    ist_coeff2_2: np.ndarray,
    irr_comp2_1: np.ndarray,
    irr_comp2_2: np.ndarray,
    n_pairs: int,
    liouv_zero: int | float | np.integer | np.floating,
) -> list[dict]:
    """Packs two-spin descriptor arrays into a list of dicts,
    filtering out insignificant rows."""

    descr = []
    for idx in range(n_pairs):
        for row in range(3):
            for col in range(3):
                iso_val = isotropic2[idx, row, col]
                ist_vec = np.concatenate([ist_coeff2_1[idx, row, col, :], ist_coeff2_2[idx, row, col, :]])
                irr_vec = np.concatenate([irr_comp2_1[idx, row, col, :], irr_comp2_2[idx, row, col, :]])

                # Kill insignificant rows
                mask_a = abs(iso_val) < liouv_zero
                mask_b = np.sum(np.abs(irr_vec)) < liouv_zero
                mask_c = np.sum(np.abs(ist_vec)) < liouv_zero
                if mask_a and (mask_b or mask_c):
                    continue

                descr.append(
                    {
                        'nL': int(nL2[idx, row, col]),
                        'nS': int(nS2[idx, row, col]),
                        'opL': opL2[idx][row][col],
                        'opS': opS2[idx][row][col],
                        'isotropic': complex(iso_val),
                        'ist_coeff': ist_vec.copy(),
                        'irr_comp': irr_vec.copy(),
                    }
                )

    return descr


# ---- Anisotropic coupling descriptor setters ----


def _set_strong_coupling_descr(
    idx: int,
    L_spin: int,
    S_spin: int,
    nL2: np.ndarray,
    nS2: np.ndarray,
    opL2: list[list[list[str]]],
    opS2: list[list[list[str]]],
    ist_coeff2_1: np.ndarray,
    ist_coeff2_2: np.ndarray,
) -> None:
    """Sets spherical tensor descriptors for strong coupling."""

    nL2[idx, 1, 1] = L_spin
    nS2[idx, 1, 1] = S_spin
    opL2[idx][1][1] = 'Lz'
    opS2[idx][1][1] = 'Lz'
    ist_coeff2_2[idx, 1, 1, 2] = +np.sqrt(2 / 3)

    nL2[idx, 0, 2] = L_spin
    nS2[idx, 0, 2] = S_spin
    opL2[idx][0][2] = 'L+'
    opS2[idx][0][2] = 'L-'
    ist_coeff2_1[idx, 0, 2, 1] = -np.sqrt(1 / 8)
    ist_coeff2_2[idx, 0, 2, 2] = -np.sqrt(2 / 3) / 4

    nL2[idx, 2, 0] = L_spin
    nS2[idx, 2, 0] = S_spin
    opL2[idx][2][0] = 'L-'
    opS2[idx][2][0] = 'L+'
    ist_coeff2_1[idx, 2, 0, 1] = +np.sqrt(1 / 8)
    ist_coeff2_2[idx, 2, 0, 2] = -np.sqrt(2 / 3) / 4

    nL2[idx, 1, 0] = L_spin
    nS2[idx, 1, 0] = S_spin
    opL2[idx][1][0] = 'Lz'
    opS2[idx][1][0] = 'L+'
    ist_coeff2_1[idx, 1, 0, 0] = +1 / 2
    ist_coeff2_2[idx, 1, 0, 1] = -1 / 2

    nL2[idx, 0, 1] = L_spin
    nS2[idx, 0, 1] = S_spin
    opL2[idx][0][1] = 'L+'
    opS2[idx][0][1] = 'Lz'
    ist_coeff2_1[idx, 0, 1, 0] = -1 / 2
    ist_coeff2_2[idx, 0, 1, 1] = -1 / 2

    nL2[idx, 1, 2] = L_spin
    nS2[idx, 1, 2] = S_spin
    opL2[idx][1][2] = 'Lz'
    opS2[idx][1][2] = 'L-'
    ist_coeff2_1[idx, 1, 2, 2] = +1 / 2
    ist_coeff2_2[idx, 1, 2, 3] = +1 / 2

    nL2[idx, 2, 1] = L_spin
    nS2[idx, 2, 1] = S_spin
    opL2[idx][2][1] = 'L-'
    opS2[idx][2][1] = 'Lz'
    ist_coeff2_1[idx, 2, 1, 2] = -1 / 2
    ist_coeff2_2[idx, 2, 1, 3] = +1 / 2

    nL2[idx, 0, 0] = L_spin
    nS2[idx, 0, 0] = S_spin
    opL2[idx][0][0] = 'L+'
    opS2[idx][0][0] = 'L+'
    ist_coeff2_2[idx, 0, 0, 0] = +1 / 2

    nL2[idx, 2, 2] = L_spin
    nS2[idx, 2, 2] = S_spin
    opL2[idx][2][2] = 'L-'
    opS2[idx][2][2] = 'L-'
    ist_coeff2_2[idx, 2, 2, 4] = +1 / 2


def _set_zstar_coupling_descr(
    spin_system: dict,
    idx: int,
    L_spin: int,
    S_spin: int,
    lam_coupling: np.ndarray,
    phi_coupling: np.ndarray,
    nL2: np.ndarray,
    nS2: np.ndarray,
    opL2: list[list[list[str]]],
    opS2: list[list[list[str]]],
    ist_coeff2_1: np.ndarray,
    ist_coeff2_2: np.ndarray,
) -> None:
    """Sets spherical tensor descriptors for (z,*) coupling."""

    # Inform the user
    report(
        spin_system,
        '(z,*) part of the anisotropic coupling for spins ' + num2str(L_spin + 1) + ',' + num2str(S_spin + 1) + '...',
    )
    if np.linalg.norm(lam_coupling) > spin_system['tols']['liouv_zero']:
        report(spin_system, '  T[1,+1]:                0.5*(LzSp) x ' + _fmte(lam_coupling[0] / (2 * np.pi)) + ' Hz')
        report(spin_system, '  T[1,-1]:                0.5*(LzSm) x ' + _fmte(lam_coupling[2] / (2 * np.pi)) + ' Hz')
    if np.linalg.norm(phi_coupling) > spin_system['tols']['liouv_zero']:
        report(spin_system, '  T[2,+1]:               -0.5*(LzSp) x ' + _fmte(phi_coupling[1] / (2 * np.pi)) + ' Hz')
        report(spin_system, '  T[2, 0]:          sqrt(2/3)*(LzSz) x ' + _fmte(phi_coupling[2] / (2 * np.pi)) + ' Hz')
        report(spin_system, '  T[2,-1]:                0.5*(LzSm) x ' + _fmte(phi_coupling[3] / (2 * np.pi)) + ' Hz')

    # Prepare spherical tensor descriptors
    nL2[idx, 1, 1] = L_spin
    nS2[idx, 1, 1] = S_spin
    opL2[idx][1][1] = 'Lz'
    opS2[idx][1][1] = 'Lz'
    ist_coeff2_2[idx, 1, 1, 2] = +np.sqrt(2 / 3)

    nL2[idx, 1, 0] = L_spin
    nS2[idx, 1, 0] = S_spin
    opL2[idx][1][0] = 'Lz'
    opS2[idx][1][0] = 'L+'
    ist_coeff2_1[idx, 1, 0, 0] = +1 / 2
    ist_coeff2_2[idx, 1, 0, 1] = -1 / 2

    nL2[idx, 1, 2] = L_spin
    nS2[idx, 1, 2] = S_spin
    opL2[idx][1][2] = 'Lz'
    opS2[idx][1][2] = 'L-'
    ist_coeff2_1[idx, 1, 2, 2] = +1 / 2
    ist_coeff2_2[idx, 1, 2, 3] = +1 / 2


def _set_starz_coupling_descr(
    spin_system: dict,
    idx: int,
    L_spin: int,
    S_spin: int,
    lam_coupling: np.ndarray,
    phi_coupling: np.ndarray,
    nL2: np.ndarray,
    nS2: np.ndarray,
    opL2: list[list[list[str]]],
    opS2: list[list[list[str]]],
    ist_coeff2_1: np.ndarray,
    ist_coeff2_2: np.ndarray,
) -> None:
    """Sets spherical tensor descriptors for (*,z) coupling."""

    # Inform the user
    report(
        spin_system,
        '(*,z) part of the anisotropic coupling for spins ' + num2str(L_spin + 1) + ',' + num2str(S_spin + 1) + '...',
    )
    if np.linalg.norm(lam_coupling) > spin_system['tols']['liouv_zero']:
        report(spin_system, '  T[1,+1]:               -0.5*(LpSz) x ' + _fmte(lam_coupling[0] / (2 * np.pi)) + ' Hz')
        report(spin_system, '  T[1,-1]:               -0.5*(LmSz) x ' + _fmte(lam_coupling[2] / (2 * np.pi)) + ' Hz')
    if np.linalg.norm(phi_coupling) > spin_system['tols']['liouv_zero']:
        report(spin_system, '  T[2,+1]:               -0.5*(LpSz) x ' + _fmte(phi_coupling[1] / (2 * np.pi)) + ' Hz')
        report(spin_system, '  T[2, 0]:          sqrt(2/3)*(LzSz) x ' + _fmte(phi_coupling[2] / (2 * np.pi)) + ' Hz')
        report(spin_system, '  T[2,-1]:                0.5*(LmSz) x ' + _fmte(phi_coupling[3] / (2 * np.pi)) + ' Hz')

    # Prepare spherical tensor descriptors
    nL2[idx, 1, 1] = L_spin
    nS2[idx, 1, 1] = S_spin
    opL2[idx][1][1] = 'Lz'
    opS2[idx][1][1] = 'Lz'
    ist_coeff2_2[idx, 1, 1, 2] = +np.sqrt(2 / 3)

    nL2[idx, 0, 1] = L_spin
    nS2[idx, 0, 1] = S_spin
    opL2[idx][0][1] = 'L+'
    opS2[idx][0][1] = 'Lz'
    ist_coeff2_1[idx, 0, 1, 0] = -1 / 2
    ist_coeff2_2[idx, 0, 1, 1] = -1 / 2

    nL2[idx, 2, 1] = L_spin
    nS2[idx, 2, 1] = S_spin
    opL2[idx][2][1] = 'L-'
    opS2[idx][2][1] = 'Lz'
    ist_coeff2_1[idx, 2, 1, 2] = -1 / 2
    ist_coeff2_2[idx, 2, 1, 3] = +1 / 2


def _set_secular_coupling_descr(
    spin_system: dict,
    idx: int,
    L_spin: int,
    S_spin: int,
    lam_coupling: np.ndarray,
    phi_coupling: np.ndarray,
    nL2: np.ndarray,
    nS2: np.ndarray,
    opL2: list[list[list[str]]],
    opS2: list[list[list[str]]],
    ist_coeff2_1: np.ndarray,
    ist_coeff2_2: np.ndarray,
) -> None:
    """Sets spherical tensor descriptors for secular coupling."""

    # Inform the user
    report(
        spin_system,
        'secular part of the anisotropic coupling for spins ' + num2str(L_spin + 1) + ',' + num2str(S_spin + 1) + '...',
    )
    if np.linalg.norm(lam_coupling) > spin_system['tols']['liouv_zero']:
        report(
            spin_system,
            '  T[1, 0]:            -sqrt(1/8)*(LpSm-LmSp) x ' + _fmte(lam_coupling[1] / (2 * np.pi)) + ' Hz',
        )
    if np.linalg.norm(phi_coupling) > spin_system['tols']['liouv_zero']:
        report(
            spin_system,
            '  T[2, 0]: sqrt(2/3)*(LzSz-0.25*(LpSm+LmSp)) x ' + _fmte(phi_coupling[2] / (2 * np.pi)) + ' Hz',
        )

    # Prepare spherical tensor descriptors
    nL2[idx, 1, 1] = L_spin
    nS2[idx, 1, 1] = S_spin
    opL2[idx][1][1] = 'Lz'
    opS2[idx][1][1] = 'Lz'
    ist_coeff2_2[idx, 1, 1, 2] = +np.sqrt(2 / 3)

    nL2[idx, 0, 2] = L_spin
    nS2[idx, 0, 2] = S_spin
    opL2[idx][0][2] = 'L+'
    opS2[idx][0][2] = 'L-'
    ist_coeff2_1[idx, 0, 2, 1] = -np.sqrt(1 / 8)
    ist_coeff2_2[idx, 0, 2, 2] = -np.sqrt(2 / 3) / 4

    nL2[idx, 2, 0] = L_spin
    nS2[idx, 2, 0] = S_spin
    opL2[idx][2][0] = 'L-'
    opS2[idx][2][0] = 'L+'
    ist_coeff2_1[idx, 2, 0, 1] = +np.sqrt(1 / 8)
    ist_coeff2_2[idx, 2, 0, 2] = -np.sqrt(2 / 3) / 4


def _set_zz_coupling_descr(
    spin_system: dict,
    idx: int,
    L_spin: int,
    S_spin: int,
    phi_coupling: np.ndarray,
    nL2: np.ndarray,
    nS2: np.ndarray,
    opL2: list[list[list[str]]],
    opS2: list[list[list[str]]],
    ist_coeff2_2: np.ndarray,
) -> None:
    """Sets spherical tensor descriptors for (z,z) coupling."""

    # Inform the user
    report(
        spin_system,
        '(z,z) part of the anisotropic coupling for spins ' + num2str(L_spin + 1) + ',' + num2str(S_spin + 1) + '...',
    )
    if np.linalg.norm(phi_coupling) > spin_system['tols']['liouv_zero']:
        report(spin_system, '  T[2, 0]:          sqrt(2/3)*(LzSz) x ' + _fmte(phi_coupling[2] / (2 * np.pi)) + ' Hz')

    # Prepare spherical tensor descriptors
    nL2[idx, 1, 1] = L_spin
    nS2[idx, 1, 1] = S_spin
    opL2[idx][1][1] = 'Lz'
    opS2[idx][1][1] = 'Lz'
    ist_coeff2_2[idx, 1, 1, 2] = +np.sqrt(2 / 3)


def _set_zplus_coupling_descr(
    spin_system: dict,
    idx: int,
    L_spin: int,
    S_spin: int,
    lam_coupling: np.ndarray,
    phi_coupling: np.ndarray,
    nL2: np.ndarray,
    nS2: np.ndarray,
    opL2: list[list[list[str]]],
    opS2: list[list[list[str]]],
    ist_coeff2_1: np.ndarray,
    ist_coeff2_2: np.ndarray,
) -> None:
    """Sets spherical tensor descriptors for (z,+) coupling."""

    # Inform the user
    report(
        spin_system,
        '(z,+) part of the anisotropic coupling for spins ' + num2str(L_spin + 1) + ',' + num2str(S_spin + 1) + '...',
    )
    if np.linalg.norm(lam_coupling) > spin_system['tols']['liouv_zero']:
        report(spin_system, '  T[1,+1]:          0.5*(LzSp) x ' + _fmte(lam_coupling[0] / (2 * np.pi)) + ' Hz')
    if np.linalg.norm(phi_coupling) > spin_system['tols']['liouv_zero']:
        report(spin_system, '  T[2,+1]:         -0.5*(LzSp) x ' + _fmte(phi_coupling[1] / (2 * np.pi)) + ' Hz')

    # Prepare spherical tensor descriptors
    nL2[idx, 1, 0] = L_spin
    nS2[idx, 1, 0] = S_spin
    opL2[idx][1][0] = 'Lz'
    opS2[idx][1][0] = 'L+'
    ist_coeff2_1[idx, 1, 0, 0] = +1 / 2
    ist_coeff2_2[idx, 1, 0, 1] = -1 / 2


def _set_plusz_coupling_descr(
    spin_system: dict,
    idx: int,
    L_spin: int,
    S_spin: int,
    lam_coupling: np.ndarray,
    phi_coupling: np.ndarray,
    nL2: np.ndarray,
    nS2: np.ndarray,
    opL2: list[list[list[str]]],
    opS2: list[list[list[str]]],
    ist_coeff2_1: np.ndarray,
    ist_coeff2_2: np.ndarray,
) -> None:
    """Sets spherical tensor descriptors for (+,z) coupling."""

    # Inform the user
    report(
        spin_system,
        '(+,z) part of the anisotropic coupling for spins ' + num2str(L_spin + 1) + ',' + num2str(S_spin + 1) + '...',
    )
    if np.linalg.norm(lam_coupling) > spin_system['tols']['liouv_zero']:
        report(spin_system, '  T[1,+1]:         -0.5*(LpSz) x ' + _fmte(lam_coupling[0] / (2 * np.pi)) + ' Hz')
    if np.linalg.norm(phi_coupling) > spin_system['tols']['liouv_zero']:
        report(spin_system, '  T[2,+1]:         -0.5*(LpSz) x ' + _fmte(phi_coupling[1] / (2 * np.pi)) + ' Hz')

    # Prepare spherical tensor descriptors
    nL2[idx, 0, 1] = L_spin
    nS2[idx, 0, 1] = S_spin
    opL2[idx][0][1] = 'L+'
    opS2[idx][0][1] = 'Lz'
    ist_coeff2_1[idx, 0, 1, 0] = -1 / 2
    ist_coeff2_2[idx, 0, 1, 1] = -1 / 2


def _set_TLp1_coupling_descr(
    spin_system: dict,
    idx: int,
    L_spin: int,
    S_spin: int,
    lam_coupling: np.ndarray,
    phi_coupling: np.ndarray,
    nL2: np.ndarray,
    nS2: np.ndarray,
    opL2: list[list[list[str]]],
    opS2: list[list[list[str]]],
    ist_coeff2_1: np.ndarray,
    ist_coeff2_2: np.ndarray,
) -> None:
    """Sets spherical tensor descriptors for T(L,+1) coupling."""

    # Inform the user
    report(
        spin_system,
        'T(L,+1) part of the anisotropic coupling for spins ' + num2str(L_spin + 1) + ',' + num2str(S_spin + 1) + '...',
    )
    if np.linalg.norm(lam_coupling) > spin_system['tols']['liouv_zero']:
        report(spin_system, '  T[1,+1]:    -0.5*(LpSz-LzSp) x ' + _fmte(lam_coupling[0] / (2 * np.pi)) + ' Hz')
    if np.linalg.norm(phi_coupling) > spin_system['tols']['liouv_zero']:
        report(spin_system, '  T[2,+1]:    -0.5*(LpSz+LzSp) x ' + _fmte(phi_coupling[1] / (2 * np.pi)) + ' Hz')

    # Prepare spherical tensor descriptors
    nL2[idx, 1, 0] = L_spin
    nS2[idx, 1, 0] = S_spin
    opL2[idx][1][0] = 'Lz'
    opS2[idx][1][0] = 'L+'
    ist_coeff2_1[idx, 1, 0, 0] = +1 / 2
    ist_coeff2_2[idx, 1, 0, 1] = -1 / 2

    nL2[idx, 0, 1] = L_spin
    nS2[idx, 0, 1] = S_spin
    opL2[idx][0][1] = 'L+'
    opS2[idx][0][1] = 'Lz'
    ist_coeff2_1[idx, 0, 1, 0] = -1 / 2
    ist_coeff2_2[idx, 0, 1, 1] = -1 / 2


def _set_zminus_coupling_descr(
    spin_system: dict,
    idx: int,
    L_spin: int,
    S_spin: int,
    lam_coupling: np.ndarray,
    phi_coupling: np.ndarray,
    nL2: np.ndarray,
    nS2: np.ndarray,
    opL2: list[list[list[str]]],
    opS2: list[list[list[str]]],
    ist_coeff2_1: np.ndarray,
    ist_coeff2_2: np.ndarray,
) -> None:
    """Sets spherical tensor descriptors for (z,-) coupling."""

    # Inform the user
    report(
        spin_system,
        '(z,-) part of the anisotropic coupling for spins ' + num2str(L_spin + 1) + ',' + num2str(S_spin + 1) + '...',
    )
    if np.linalg.norm(lam_coupling) > spin_system['tols']['liouv_zero']:
        report(spin_system, '  T[1,-1]:          0.5*(LzSm) x ' + _fmte(lam_coupling[2] / (2 * np.pi)) + ' Hz')
    if np.linalg.norm(phi_coupling) > spin_system['tols']['liouv_zero']:
        report(spin_system, '  T[2,-1]:          0.5*(LzSm) x ' + _fmte(phi_coupling[3] / (2 * np.pi)) + ' Hz')

    # Prepare spherical tensor descriptors
    nL2[idx, 1, 2] = L_spin
    nS2[idx, 1, 2] = S_spin
    opL2[idx][1][2] = 'Lz'
    opS2[idx][1][2] = 'L-'
    ist_coeff2_1[idx, 1, 2, 2] = +1 / 2
    ist_coeff2_2[idx, 1, 2, 3] = +1 / 2


def _set_minusz_coupling_descr(
    spin_system: dict,
    idx: int,
    L_spin: int,
    S_spin: int,
    lam_coupling: np.ndarray,
    phi_coupling: np.ndarray,
    nL2: np.ndarray,
    nS2: np.ndarray,
    opL2: list[list[list[str]]],
    opS2: list[list[list[str]]],
    ist_coeff2_1: np.ndarray,
    ist_coeff2_2: np.ndarray,
) -> None:
    """Sets spherical tensor descriptors for (-,z) coupling."""

    # Inform the user
    report(
        spin_system,
        '(-,z) part of the anisotropic coupling for spins ' + num2str(L_spin + 1) + ',' + num2str(S_spin + 1) + '...',
    )
    if np.linalg.norm(lam_coupling) > spin_system['tols']['liouv_zero']:
        report(spin_system, '  T[1,-1]:         -0.5*(LmSz) x ' + _fmte(lam_coupling[2] / (2 * np.pi)) + ' Hz')
    if np.linalg.norm(phi_coupling) > spin_system['tols']['liouv_zero']:
        report(spin_system, '  T[2,-1]:          0.5*(LmSz) x ' + _fmte(phi_coupling[3] / (2 * np.pi)) + ' Hz')

    # Prepare spherical tensor descriptors
    nL2[idx, 2, 1] = L_spin
    nS2[idx, 2, 1] = S_spin
    opL2[idx][2][1] = 'L-'
    opS2[idx][2][1] = 'Lz'
    ist_coeff2_1[idx, 2, 1, 2] = -1 / 2
    ist_coeff2_2[idx, 2, 1, 3] = +1 / 2


def _set_TLm1_coupling_descr(
    spin_system: dict,
    idx: int,
    L_spin: int,
    S_spin: int,
    lam_coupling: np.ndarray,
    phi_coupling: np.ndarray,
    nL2: np.ndarray,
    nS2: np.ndarray,
    opL2: list[list[list[str]]],
    opS2: list[list[list[str]]],
    ist_coeff2_1: np.ndarray,
    ist_coeff2_2: np.ndarray,
) -> None:
    """Sets spherical tensor descriptors for T(L,-1) coupling."""

    # Inform the user
    report(
        spin_system,
        'T(L,-1) part of the anisotropic coupling for spins ' + num2str(L_spin + 1) + ',' + num2str(S_spin + 1) + '...',
    )
    if np.linalg.norm(lam_coupling) > spin_system['tols']['liouv_zero']:
        report(spin_system, '  T[1,-1]:    -0.5*(LmSz-LzSm) x ' + _fmte(lam_coupling[2] / (2 * np.pi)) + ' Hz')
    if np.linalg.norm(phi_coupling) > spin_system['tols']['liouv_zero']:
        report(spin_system, '  T[2,-1]:     0.5*(LmSz+LzSm) x ' + _fmte(phi_coupling[3] / (2 * np.pi)) + ' Hz')

    # Prepare spherical tensor descriptors
    nL2[idx, 1, 2] = L_spin
    nS2[idx, 1, 2] = S_spin
    opL2[idx][1][2] = 'Lz'
    opS2[idx][1][2] = 'L-'
    ist_coeff2_1[idx, 1, 2, 2] = +1 / 2
    ist_coeff2_2[idx, 1, 2, 3] = +1 / 2

    nL2[idx, 2, 1] = L_spin
    nS2[idx, 2, 1] = S_spin
    opL2[idx][2][1] = 'L-'
    opS2[idx][2][1] = 'Lz'
    ist_coeff2_1[idx, 2, 1, 2] = -1 / 2
    ist_coeff2_2[idx, 2, 1, 3] = +1 / 2


# ---- Bosonic mode term helpers ----


def _mode_quads(order: int, k1: int, k2: int) -> tuple[list[list[str]], list[list[int]], np.ndarray]:
    """Mode quadrature factor expansion into ladder operator products."""

    if order == 1:
        # First derivative quadrature is sqrt(1/2)*(Cr+An)
        mops = [['C'], ['A']]
        midx = [[k1], [k1]]
        mcoeff = np.array([np.sqrt(1 / 2), np.sqrt(1 / 2)])

    elif k1 == k2:
        # Same-mode Raman quadrature is (1/4)*(Cr+An)^2
        mops = [['CC'], ['CA'], ['AC'], ['AA']]
        midx = [[k1], [k1], [k1], [k1]]
        mcoeff = np.array([1 / 4, 1 / 4, 1 / 4, 1 / 4])

    else:
        # Mixed-mode Raman quadrature is (1/2)*(Cr+An)x(Cr+An)
        mops = [['C', 'C'], ['C', 'A'], ['A', 'C'], ['A', 'A']]
        midx = [[k1, k2], [k1, k2], [k1, k2], [k1, k2]]
        mcoeff = np.array([1 / 2, 1 / 2, 1 / 2, 1 / 2])

    return mops, midx, mcoeff


def _spin_facts(dblock: np.ndarray, ns: int, ps: int) -> tuple[list[list[str]], list[list[int]], np.ndarray]:
    """Spin operator factor expansion for Hamiltonian modulation blocks."""

    block = np.asarray(dblock)
    if block.shape == (1, 3):
        # Effective field vectors expand into single-spin operators
        b = block.ravel()
        sops = [['L+'], ['L-'], ['Lz']]
        sidx = [[ns], [ns], [ns]]
        scoeff = np.array([(b[0] - 1j * b[1]) / 2, (b[0] + 1j * b[1]) / 2, b[2]])

    elif ns == ps:
        # Same-spin quadratic forms expand into second-rank tensors
        # KEEP: 13848453ce6eadfbb321f2
        iso, lam, phi = mat2sphten(block)
        if abs(iso) > 1e-6 * np.linalg.norm(phi, 2) or np.linalg.norm(lam, 2) > 1e-6 * np.linalg.norm(phi, 2):
            raise ValueError('same-spin modulation tensors must be traceless and symmetric.')
        sops = [['T2,+2'], ['T2,+1'], ['T2,0'], ['T2,-1'], ['T2,-2']]
        sidx = [[ns], [ns], [ns], [ns], [ns]]
        scoeff = phi

    else:
        # Bilinear forms expand into raising, lowering, and z operator pairs
        # KEEP: 890637be432a7e12ff9fba
        wmat = np.array([[1 / 2, 1 / 2, 0], [-1j / 2, 1j / 2, 0], [0, 0, 1]])
        bmat = wmat.T @ block @ wmat
        base = ['L+', 'L-', 'Lz']
        sops = []
        sidx = []
        scoeff = np.zeros(9, dtype=complex)
        for p in range(3):
            for q in range(3):
                sops.append([base[p], base[q]])
                sidx.append([ns, ps])
                scoeff[3 * p + q] = bmat[p, q]

    return sops, sidx, scoeff


def _find_nonempty(cells: list) -> tuple[list[int], list[int]]:
    """Row and column indices of the non-empty entries, in column-major order."""

    # DIV: 24773044ba2473e0881e5d
    nrows = len(cells)
    ncols = len(cells[0]) if nrows > 0 else 0
    rows: list[int] = []
    cols: list[int] = []
    for col in range(ncols):
        for row in range(nrows):
            if not _mode_cell_empty(cells[row][col]):
                rows.append(row)
                cols.append(col)

    return rows, cols


def _find_nonempty_flat(cells: list) -> list[int]:
    """Indices of the non-empty entries of a list with one entry per spin."""

    return [p for p, entry in enumerate(cells) if not _mode_cell_empty(entry)]


def _mode_cell_empty(value: object) -> bool:
    """True for an empty entry of a bosonic mode list: None, an empty list or tuple, or an empty array."""

    # DIV: 9929dfcc1d449b9743b80f
    if value is None:
        return True
    if isinstance(value, (list, tuple)):
        return len(value) == 0

    return bool(np.size(value) == 0)


def _grumble(spin_system: dict, operator_type: str) -> None:
    """Input validation for hamiltonian."""

    if 'bas' not in spin_system:
        raise ValueError('basis set information is missing, run basis() before calling this function.')
    if 'strength' not in spin_system['inter']['coupling'] or 'strength' not in spin_system['inter']['zeeman']:
        raise ValueError('assumption information is missing, run assume() before calling this function.')

    # Catch operator type errors
    if not isinstance(operator_type, str) or operator_type not in ('left', 'right', 'comm', 'acomm'):
        raise ValueError('incorrect operator type specification.')


# IK's 2018 email to the European Research Council:
#
# Dear ERC,
#
# I appreciate the panel invitation, but I must decline - making over
# a hundred skilled, persistent, brilliant and motivated enemies in
# the space of one week is not something I would be willing to do for
# any amount of money!
#
# It is also ironic that I should receive this invitation from an
# organisation that keeps rejecting my own proposals. This looks to
# me like being repeatedly rejected for a date, and then asked by the
# same girl to share my views on the other guys she considers dating.
#
# I am afraid not, and I would make the same suggestion as the one I
# had always been making in such cases since I was twelve: go ask
# somebody who you are actually funding.
#
# Yours sincerely,
# Ilya Kuprov.
