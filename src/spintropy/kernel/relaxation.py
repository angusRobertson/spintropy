"""
Relaxation superoperator. A variety of relaxation
theories are supported, see the relaxation theory parameters
section of the online manual.

Syntax:

    R = relaxation(spin_system, euler_angles=None)

Parameters:

    euler_angles  - three Euler angles (ZYZ active convention
                    in radians) specifying system orientation
                    relative to the input orientation; requi-
                    red by those theories that support relaxation
                    rate anisotropy. It has no effect on tho-
                    se theories (e.g. Redfield) that do not.

Outputs:

    R             - relaxation superoperator

Note: a variety of relaxation theories are supported, see the relax-
      ation theory parameters section of the online manual.

Note: Nottingham theory requires a single substance with exactly
      two electrons. Segmented input is unsupported and is refused.

Note: dissipative bosonic modes declared in inter.modes receive
      thermalised GKSL dissipators from rlx_modes() in Liouville
      space formalisms; the euler_angles parameter refers to the
      spin subsystem only and has no effect on the mode terms.

Translated from relaxation.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de
    alexander.karabanov@nottingham.ac.uk
    walter.kockenberger@nottingham.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=relaxation.m

"""

from __future__ import annotations

import time
import copy

import numpy as np
import scipy.sparse as sps

from spintropy import (
    report,
    clean_up,
    unit_oper,
    operator,
    rlx_t1_t2,
    lin2lm,
    rlx_scalar,
    mprealloc,
    unit_state,
    state,
    equilibrium,
    hamiltonian,
    assume,
    thermalize,
    orientation,
    euler2dcm,
    redfield_integral_serial,
    cheap_norm,
    corrfun,
    expmint,
    num2str,
    rlx_modes,
)


def relaxation(spin_system: dict, euler_angles: np.ndarray | list[float] | None = None) -> np.ndarray | sps.spmatrix:
    """Relaxation superoperator."""

    # Set defaults
    spin_system = _defaults(spin_system)

    # Check consistency
    _grumble(spin_system)

    # Get the matrix going
    R = mprealloc(spin_system, 1)

    # Detect dissipative bosonic modes
    boson_terms = 'modes' in spin_system['inter'] and bool(
        np.any(np.concatenate((spin_system['inter']['modes']['damp'], spin_system['inter']['modes']['dephase'])) > 0)
    )

    # Warn when mode dissipation cannot be represented
    if boson_terms and spin_system['bas']['formalism'] not in ('zeeman-liouv', 'sphten-liouv'):
        report(spin_system, 'WARNING - bosonic mode dissipation requires Liouville space, not added.')
        boson_terms = False

    # Do nothing if none specified
    if (not spin_system['rlx']['theories'] or len(spin_system['rlx']['theories']) == 0) and not boson_terms:
        # Update the user
        report(spin_system, 'relaxation superoperator set to zero.')

        # Exit the function
        return R

    # Add extended T1/T2 model terms
    if 't1_t2' in spin_system['rlx']['theories']:
        # Inform the user
        report(spin_system, 'adding extended T1/T2 model terms...')

        # Call the extended T1/T2 model function
        if euler_angles is not None:
            # Relaxation rates may depend on the orientation
            R1, R2 = rlx_t1_t2(spin_system, euler_angles)

        else:
            # Orientation-independent relaxation rates
            R1, R2 = rlx_t1_t2(spin_system)

        # Add to the total
        R = R + R1 + R2

    # Add Redfield terms
    if 'redfield' in spin_system['rlx']['theories']:
        # Update the user and get the timer going
        report(spin_system, 'Redfield theory (rotational diffusion).')
        timer_redfield = time.time()

        # Catch zero correlation times
        for n in range(len(spin_system['rlx']['tau_c'])):
            if not np.any(spin_system['rlx']['tau_c'][n]):
                raise ValueError('zero rotational correlation times are not supported.')

        # Get the rotational basis, including the non-secular terms
        report(spin_system, 'computing the lab frame Hamiltonian superoperator...')
        L0, Q = hamiltonian(assume(spin_system, 'labframe'), compute_aniso=True)

        # Redfield theory is the on-shell kernel at zero shift
        rlx_onshell = True
        rlx_shift = 0.0

        # Compute Redfield integral
        report(spin_system, 'serial evaluation path...')
        R = redfield_integral_serial(
            spin_system, Q, L0, R, corrfun, expmint, rlx_onshell=rlx_onshell, rlx_shift=rlx_shift
        )

        # Deallocate variables
        # DIV: f3cbc492e1861702ea01d8
        del Q, L0

        # Catch abuse of Redfield theory
        if sps.issparse(R):
            max_rate = np.max(np.abs(R.diagonal()))
        else:
            max_rate = np.max(np.abs(np.diag(R)))

        for n in range(len(spin_system['rlx']['tau_c'])):
            tau_c_n = np.asarray(spin_system['rlx']['tau_c'][n])
            # Refuse only when every correlation time of the species breaks the condition, never when it has none
            # DIV: 8f804a7908aaee31015fff
            violation = (1.0 / max_rate) < tau_c_n
            if violation.size and np.all(violation):
                report(
                    spin_system,
                    '1/max(diag(R)) = '
                    + num2str(1.0 / max_rate)
                    + ', tau_c = '
                    + num2str(spin_system['rlx']['tau_c'][n]),
                )
                raise ValueError('T1,2>>tau_c validity condition violation in Redfield theory')

        # Report the wall clock time
        report(spin_system, 'Redfield superoperator build time: ' + num2str(time.time() - timer_redfield) + ' seconds')

    # Add Nakajima-Zwanzig terms
    if 'naka-zwan' in spin_system['rlx']['theories']:
        # Update the user and get the timer going
        report(spin_system, 'Nakajima-Zwanzig theory (rotational diffusion).')
        timer_nz = time.time()

        # Catch zero correlation times
        for n in range(len(spin_system['rlx']['tau_c'])):
            if not np.any(spin_system['rlx']['tau_c'][n]):
                raise ValueError('zero rotational correlation times are not supported.')

        # Resolve the kernel evaluation point from radical pair kinetics
        if isinstance(spin_system['rlx']['nz_shift'], str):
            rp_theory = spin_system['chem']['rp_theory']
            if rp_theory == 'exponential':
                rlx_shift = np.sum(np.asarray(spin_system['chem']['rp_rates']))
            elif rp_theory in ('haberkorn', 'jones-hore'):
                rlx_shift = np.sum(np.asarray(spin_system['chem']['rp_rates'])) / 2
                report(spin_system, 'scalar lifetime shift, state-selective recombination approximated')
            else:
                raise ValueError("nz_shift='chem' requires radical pair kinetics in inter['chem'].")
        else:
            rlx_shift = spin_system['rlx']['nz_shift']

        # Absorb the kernel form switch
        rlx_onshell = spin_system['rlx']['nz_onshell']

        # Report the kernel form and the evaluation point
        kern_form = 'on-shell' if rlx_onshell else 'off-shell'
        report(spin_system, 'NZ kernel form: ' + kern_form + ', evaluation point (Hz): ' + num2str(rlx_shift))

        # Recommend keeping the dynamic frequency shift
        if rlx_shift != 0 and spin_system['rlx']['dfs'] != 'keep':
            report(
                spin_system,
                "WARNING - imaginary parts are physical at a nonzero evaluation point, consider rlx_dfs='keep'.",
            )

        # Get the rotational basis, including the non-secular terms
        report(spin_system, 'computing the lab frame Hamiltonian superoperator...')
        L0, Q = hamiltonian(assume(spin_system, 'labframe'), compute_aniso=True)

        # Report the coherence damping caveat of the off-shell kernel
        if not rlx_onshell:
            for n in range(len(spin_system['rlx']['tau_c'])):
                omega_tau = cheap_norm(L0) * np.max(np.asarray(spin_system['rlx']['tau_c'][n]))
                report(
                    spin_system,
                    'off-shell kernel, species '
                    + num2str(n + 1)
                    + ', max|omega|*tau_c upper bound: '
                    + num2str(omega_tau),
                )
                if omega_tau > 1:
                    report(spin_system, 'WARNING - coherence damping differs from Redfield outside |omega|*tau_c<1.')

        # Compute the Nakajima-Zwanzig integral
        report(spin_system, 'serial evaluation path...')
        R = redfield_integral_serial(
            spin_system, Q, L0, R, corrfun, expmint, rlx_onshell=rlx_onshell, rlx_shift=rlx_shift
        )

        # Deallocate variables
        # DIV: ba8492819a5f0a76bc06f0
        del Q, L0

        # Catch abuse of the Born approximation
        if sps.issparse(R):
            max_rate = np.max(np.abs(R.diagonal()))
        else:
            max_rate = np.max(np.abs(np.diag(R)))

        for n in range(len(spin_system['rlx']['tau_c'])):
            tau_c_n = np.asarray(spin_system['rlx']['tau_c'][n])
            # DIV: 5a4c1f0e7b9d3a86021ecb
            violation = (1.0 / max_rate) < tau_c_n
            if violation.size and np.all(violation):
                report(
                    spin_system,
                    '1/max(diag(R)) = '
                    + num2str(1.0 / max_rate)
                    + ', tau_c = '
                    + num2str(spin_system['rlx']['tau_c'][n]),
                )
                raise ValueError('T1,2>>tau_c validity condition violation in Nakajima-Zwanzig theory')

        # Report the wall clock time
        report(
            spin_system,
            'Nakajima-Zwanzig superoperator build time: ' + num2str(time.time() - timer_nz) + ' seconds',
        )

    # Add Lindblad terms
    if 'lindblad' in spin_system['rlx']['theories']:
        # Update the user
        report(spin_system, 'Lindblad theory with user-supplied R1 and R2 rates.')

        # Loop over spins
        for n in range(spin_system['comp']['nspins']):
            # Get the basic superoperators
            Lp_left = operator(spin_system, ['L+'], [n], 'left')
            Lp_right = operator(spin_system, ['L+'], [n], 'right')
            Lm_left = operator(spin_system, ['L-'], [n], 'left')
            Lm_right = operator(spin_system, ['L-'], [n], 'right')
            Lz_left = operator(spin_system, ['Lz'], [n], 'left')
            Lz_right = operator(spin_system, ['Lz'], [n], 'right')

            # Get the rates
            Rpm = spin_system['rlx']['lind_r1_rates'][n] / 4
            Rmp = spin_system['rlx']['lind_r1_rates'][n] / 4
            Rzz = spin_system['rlx']['lind_r2_rates'][n] - spin_system['rlx']['lind_r1_rates'][n] / 2

            # Build the superoperator
            R = (
                R
                + Rpm * (2 * Lp_left @ Lm_right - Lm_left @ Lp_left - Lp_right @ Lm_right)
                + Rmp * (2 * Lm_left @ Lp_right - Lp_left @ Lm_left - Lm_right @ Lp_right)
                + Rzz * (2 * Lz_left @ Lz_right - Lz_left @ Lz_left - Lz_right @ Lz_right)
            )

        # Inform the user
        report(spin_system, 'Lindblad theory terms have been incorporated.')

    # Add Weizmann DNP theory terms
    if 'weizmann' in spin_system['rlx']['theories']:
        # Update the user
        report(spin_system, 'Weizmann DNP theory with user-supplied R1e, R2e, R1n, R2n, R1d and R2d rates.')

        # Get electron superoperators
        Ep_L = operator(spin_system, 'L+', 'electrons', 'left')
        Ep_R = operator(spin_system, 'L+', 'electrons', 'right')
        Em_L = operator(spin_system, 'L-', 'electrons', 'left')
        Em_R = operator(spin_system, 'L-', 'electrons', 'right')
        Ez_L = operator(spin_system, 'Lz', 'electrons', 'left')
        Ez_R = operator(spin_system, 'Lz', 'electrons', 'right')

        # Get electron rates
        Rpm = spin_system['rlx']['weiz_r1e'] / 4
        Rmp = spin_system['rlx']['weiz_r1e'] / 4
        Rzz = spin_system['rlx']['weiz_r2e'] - spin_system['rlx']['weiz_r1e'] / 2

        # Add Lindblad type terms
        R = (
            R
            + Rpm * (2 * Ep_L @ Em_R - Em_L @ Ep_L - Ep_R @ Em_R)
            + Rmp * (2 * Em_L @ Ep_R - Ep_L @ Em_L - Em_R @ Ep_R)
            + Rzz * (2 * Ez_L @ Ez_R - Ez_L @ Ez_L - Ez_R @ Ez_R)
        )

        # Get nuclear superoperators
        Np_L = operator(spin_system, 'L+', 'nuclei', 'left')
        Np_R = operator(spin_system, 'L+', 'nuclei', 'right')
        Nm_L = operator(spin_system, 'L-', 'nuclei', 'left')
        Nm_R = operator(spin_system, 'L-', 'nuclei', 'right')
        Nz_L = operator(spin_system, 'Lz', 'nuclei', 'left')
        Nz_R = operator(spin_system, 'Lz', 'nuclei', 'right')

        # Get nuclear rates
        Rpm = spin_system['rlx']['weiz_r1n'] / 4
        Rmp = spin_system['rlx']['weiz_r1n'] / 4
        Rzz = spin_system['rlx']['weiz_r2n'] - spin_system['rlx']['weiz_r1n'] / 2

        # Add Lindblad type terms
        R = (
            R
            + Rpm * (2 * Np_L @ Nm_R - Nm_L @ Np_L - Np_R @ Nm_R)
            + Rmp * (2 * Nm_L @ Np_R - Np_L @ Nm_L - Nm_R @ Np_R)
            + Rzz * (2 * Nz_L @ Nz_R - Nz_L @ Nz_L - Nz_R @ Nz_R)
        )

        # Add dipolar cross-relaxation terms
        nspins = spin_system['comp']['nspins']
        for n in range(nspins):
            for k in range(nspins):
                if n != k:
                    # Process longitudinal terms
                    if spin_system['rlx']['weiz_r1d'][n, k] != 0:
                        # Generate flip-flop superoperator
                        FF_L = operator(spin_system, ['L+', 'L-'], [n, k], 'left') + operator(
                            spin_system, ['L-', 'L+'], [n, k], 'left'
                        )
                        FF_R = operator(spin_system, ['L+', 'L-'], [n, k], 'right') + operator(
                            spin_system, ['L-', 'L+'], [n, k], 'right'
                        )

                        # Add Lindblad type term
                        R = R + (
                            spin_system['rlx']['weiz_r1d'][n, k] * (2 * FF_L @ FF_R - FF_L @ FF_L - FF_R @ FF_R) / 2
                        )

                    # Process transverse terms
                    if spin_system['rlx']['weiz_r2d'][n, k] != 0:
                        # Generate ZZ superoperator
                        ZZ_L = operator(spin_system, ['Lz', 'Lz'], [n, k], 'left')
                        ZZ_R = operator(spin_system, ['Lz', 'Lz'], [n, k], 'right')

                        # Add Lindblad type term
                        R = R + (
                            spin_system['rlx']['weiz_r2d'][n, k] * (2 * ZZ_L @ ZZ_R - ZZ_L @ ZZ_L - ZZ_R @ ZZ_R) / 2
                        )

        # Inform the user
        report(spin_system, 'Weizmann DNP relaxation theory terms have been incorporated.')

    # Add Nottingham DNP theory terms
    if 'nottingham' in spin_system['rlx']['theories']:
        # Update the user
        report(spin_system, 'Nottingham DNP theory with user-supplied R1e, R1n, R2e and R2n rates.')

        # Set shorthands
        r1e = spin_system['rlx']['nott_r1e']
        r2e = spin_system['rlx']['nott_r2e']
        r1n = spin_system['rlx']['nott_r1n']
        r2n = spin_system['rlx']['nott_r2n']

        # Find electrons
        electrons = [i for i, iso in enumerate(spin_system['comp']['isotopes']) if iso == 'E']

        # Get basic electron operators
        S1p = operator(spin_system, ['L+'], [electrons[0]])
        S1z = operator(spin_system, ['Lz'], [electrons[0]])
        S2p = operator(spin_system, ['L+'], [electrons[1]])
        S2z = operator(spin_system, ['Lz'], [electrons[1]])
        S1zS2z = operator(spin_system, ['Lz', 'Lz'], [electrons[0], electrons[1]])
        S1zS2p = operator(spin_system, ['Lz', 'L+'], [electrons[0], electrons[1]])
        S1pS2z = operator(spin_system, ['L+', 'Lz'], [electrons[0], electrons[1]])

        # Form component operators
        O11 = 0.5 * (S1z + S2z) + S1zS2z
        O12 = 0.5 * S2p + S1zS2p
        O22 = 0.5 * (S1z - S2z) - S1zS2z
        O13 = 0.5 * S1p + S1pS2z
        O33 = 0.5 * (-S1z + S2z) - S1zS2z
        O24 = 0.5 * S1p - S1pS2z
        O44 = 0.5 * (-S1z - S2z) + S1zS2z
        O34 = 0.5 * S2p - S1zS2p

        # Build the electron part of the relaxation superoperator
        R = (
            R
            - 0.25
            * r1e
            * (
                O12 @ O12.conj().T
                + O12.conj().T @ O12
                - O11 @ O11
                - O22 @ O22
                + O13 @ O13.conj().T
                + O13.conj().T @ O13
                - O11 @ O11
                - O33 @ O33
                + O24 @ O24.conj().T
                + O24.conj().T @ O24
                - O22 @ O22
                - O44 @ O44
                + O34 @ O34.conj().T
                + O34.conj().T @ O34
                - O33 @ O33
                - O44 @ O44
            )
            + 0.5
            * (
                r2e * (O11 @ O22 + O22 @ O11 + O11 @ O33 + O33 @ O11 + O44 @ O22 + O22 @ O44 + O33 @ O44 + O44 @ O33)
                + r2n * (O11 @ O44 + O44 @ O11 + O22 @ O33 + O33 @ O22)
            )
        )

        # Find nuclei
        nuclei = [i for i, iso in enumerate(spin_system['comp']['isotopes']) if not iso.startswith('E')]

        # Loop over nuclei
        for n in nuclei:
            # Get basic nuclear operators
            Iz = operator(spin_system, ['Lz'], [n])
            Ip = operator(spin_system, ['L+'], [n])

            # Build the nuclear part of the relaxation superoperator
            R = R - 0.25 * r1n * (Ip @ Ip.conj().T + Ip.conj().T @ Ip) - r2n * Iz @ Iz

        # Inform the user
        report(spin_system, 'Nottingham DNP relaxation theory terms have been incorporated.')

    # Add scalar relaxation of the first kind
    if 'SRFK' in spin_system['rlx']['theories']:
        # Inform the user
        report(spin_system, 'scalar relaxation of the first kind...')

        # Set local assumptions
        spin_system_local = assume(spin_system, 'labframe')

        # Get the background Hamiltonian
        H0, _ = hamiltonian(spin_system_local)

        # Set local assumptions
        spin_system_local = assume(spin_system, 'labframe', 'couplings')

        # Replace couplings with their modulation depths
        nspins = spin_system['comp']['nspins']
        srfk_mdepth = spin_system['rlx']['srfk_mdepth']

        # Find non-empty modulation depth entries
        rows_cols = []
        for i in range(nspins):
            for j in range(nspins):
                if srfk_mdepth[i][j] is not None:
                    rows_cols.append((i, j))

        # Replace coupling matrix entries
        spin_system_local['inter']['coupling']['matrix'] = [[None] * nspins for _ in range(nspins)]
        for row_idx, col_idx in rows_cols:
            spin_system_local['inter']['coupling']['matrix'][row_idx][col_idx] = (
                2 * np.pi * np.eye(3) * srfk_mdepth[row_idx][col_idx]
            )

        # Get the modulated coupling Hamiltonian
        H1, _ = hamiltonian(spin_system_local)

        # Eliminate numerical noise
        H0 = (H0 + H0.conj().T) / 2
        H1 = (H1 + H1.conj().T) / 2

        # Call the scalar relaxation superoperator
        report(spin_system, 'integrating the SRFK component...')
        RS = rlx_scalar(spin_system, H0, H1, spin_system['rlx']['srfk_tau_c'])

        # Catch abuse of Redfield theory
        if sps.issparse(RS):
            max_rate = np.max(np.abs(RS.diagonal()))
        else:
            max_rate = np.max(np.abs(np.diag(RS)))

        for n in range(len(spin_system['rlx']['srfk_tau_c'])):
            if (1.0 / max_rate) < spin_system['rlx']['srfk_tau_c'][n][1]:
                report(
                    spin_system,
                    '1/max(diag(R)) = '
                    + num2str(1.0 / max_rate)
                    + ', srfk_tau_c = '
                    + num2str(spin_system['rlx']['srfk_tau_c'][n][1]),
                )
                raise ValueError('T1,2>>srfk_tau_c validity condition violation in Redfield theory')

        # Add to total
        R = R + RS

        # Inform the user
        report(spin_system, 'SRFK terms have been incorporated.')

    # Add scalar relaxation of the second kind
    if 'SRSK' in spin_system['rlx']['theories']:
        # Inform the user
        report(spin_system, 'scalar relaxation of the second kind...')

        # Preallocate the answers
        nspins = spin_system['comp']['nspins']
        R1 = np.zeros(nspins)
        R2 = np.zeros(nspins)

        # Loop over sources
        # DIV: d392579178a64dc1829e8f
        srsk_sources = np.atleast_1d(spin_system['rlx']['srsk_sources']).tolist()
        for k in srsk_sources:
            # Relaxation rates of the source spin
            Lz_k = state(spin_system, ['Lz'], [k])
            if sps.issparse(Lz_k):
                Lz_k_dense = Lz_k.toarray().ravel()
            else:
                Lz_k_dense = np.asarray(Lz_k).ravel()
            Lz_k_norm = np.linalg.norm(Lz_k_dense, 2)
            Lz_k = Lz_k / Lz_k_norm

            Lp_k = state(spin_system, ['L+'], [k])
            if sps.issparse(Lp_k):
                Lp_k_dense = Lp_k.toarray().ravel()
            else:
                Lp_k_dense = np.asarray(Lp_k).ravel()
            Lp_k_norm = np.linalg.norm(Lp_k_dense, 2)
            Lp_k = Lp_k / Lp_k_norm

            # Compute T1k and T2k from R (sparse-compatible)
            if sps.issparse(Lz_k):
                Lz_k_vec = Lz_k.toarray().ravel()
            else:
                Lz_k_vec = np.asarray(Lz_k).ravel()

            if sps.issparse(Lp_k):
                Lp_k_vec = Lp_k.toarray().ravel()
            else:
                Lp_k_vec = np.asarray(Lp_k).ravel()

            T1k = -1.0 / np.real(Lz_k_vec.conj() @ (R @ Lz_k_vec))
            T2k = -1.0 / np.real(Lp_k_vec.conj() @ (R @ Lp_k_vec))

            # Source spin quantum number
            Sk = (spin_system['comp']['mults'][k] - 1) / 2

            # Inform the user
            report(
                spin_system,
                'SRSK from spin '
                + num2str(k + 1)
                + ' ('
                + spin_system['comp']['isotopes'][k]
                + ', T1='
                + num2str(T1k)
                + ' s, T2='
                + num2str(T2k)
                + ' s):',
            )

            # Loop over potential destinations
            destinations = [i for i in range(nspins) if i not in srsk_sources]
            for n in destinations:
                # Only process heteronuclear pairs
                if spin_system['comp']['isotopes'][n] != spin_system['comp']['isotopes'][k]:
                    # Determine the coupling (rad/s)
                    # DIV: fd6f644ab88ea25f0a08d8
                    M_nk = spin_system['inter']['coupling']['matrix'][n][k]
                    M_kn = spin_system['inter']['coupling']['matrix'][k][n]
                    A = (np.trace(M_nk) if M_nk is not None else 0.0) / 3 + (
                        np.trace(M_kn) if M_kn is not None else 0.0
                    ) / 3

                    # Catch out-of-scope situations
                    if ((2 * np.pi / T1k) < 10 * abs(A)) or ((2 * np.pi / T2k) < 10 * abs(A)):
                        raise ValueError('SRSK theory is not applicable: source spin relaxation is too slow')

                    # Find frequency difference
                    delta_omega = spin_system['inter']['basefrqs'][n] - spin_system['inter']['basefrqs'][k]

                    # Compute Abragam's expressions
                    R1add = (2.0 / 3) * (A**2) * Sk * (Sk + 1) * (T2k / (1 + delta_omega**2 * T2k**2))
                    R2add = (1.0 / 3) * (A**2) * Sk * (Sk + 1) * (T1k + T2k / (1 + delta_omega**2 * T2k**2))
                    R1[n] = R1[n] + R1add
                    R2[n] = R2[n] + R2add

                    # Inform the user of significant terms
                    if R1add > spin_system['tols']['liouv_zero'] or R2add > spin_system['tols']['liouv_zero']:
                        report(
                            spin_system,
                            '  > onto spin '
                            + num2str(n + 1)
                            + ' ('
                            + spin_system['comp']['isotopes'][n]
                            + '): +'
                            + num2str(R1add)
                            + ' Hz to R1, +'
                            + num2str(R2add)
                            + ' Hz to R2',
                        )

        # Clone the spin system structure
        # KEEP: fdda1b07466b10989cc57a
        spin_system_local = copy.deepcopy(spin_system)
        spin_system_local['rlx']['theories'] = ['t1_t2']
        spin_system_local['rlx']['r1_rates'] = list(R1)
        spin_system_local['rlx']['r2_rates'] = list(R2)

        # Leave thermalisation of the sum to the outer call
        spin_system_local['rlx']['equilibrium'] = 'zero'

        # Leave mode dissipation to the outer call
        if boson_terms:
            spin_system_local['inter']['modes']['damp'][:] = 0
            spin_system_local['inter']['modes']['dephase'][:] = 0

        # Issue a recursive call for SRSK
        report(spin_system, 'recursive call for SRSK relaxation terms...')
        R = R + relaxation(spin_system_local)

        # Inform the user
        report(spin_system, 'SRSK relaxation theory terms have been incorporated.')

    # Print matrix density statistics
    if sps.issparse(R):
        nnz_R = R.nnz
        numel_R = R.shape[0] * R.shape[1]
        is_sparse = True
    else:
        nnz_R = np.count_nonzero(R)
        numel_R = R.size
        is_sparse = False

    report(
        spin_system,
        'full relaxation superoperator density '
        + num2str(100 * nnz_R / numel_R)
        + '%, nnz '
        + num2str(nnz_R)
        + ', sparsity '
        + num2str(is_sparse),
    )

    # Decide the fate of dynamic frequency shifts
    if spin_system['rlx']['dfs'] == 'keep':
        # Do nothing and inform the user
        report(spin_system, 'dynamic frequency shifts have been kept.')

    elif spin_system['rlx']['dfs'] == 'ignore':
        # Kill the dynamic frequency shifts
        if sps.issparse(R):
            R = R.real
        else:
            R = np.real(R)

        # Inform the user
        report(spin_system, 'dynamic frequency shifts have been ignored.')

    else:
        # Complain and bomb out
        raise ValueError('invalid value of the inter.rlx_dfs parameter.')

    # Decide the fate of the off-diagonal components
    if spin_system['rlx']['keep'] == 'diagonal':
        # Pull out the diagonal
        if sps.issparse(R):
            R = sps.diags(R.diagonal(), 0, shape=R.shape, format='csc')
        else:
            R = np.diag(np.diag(R))

        # Still make sure the unit state is not damped
        U = unit_state(spin_system)
        if spin_system['bas']['formalism'] == 'zeeman-hilb':
            # The unit state is the unit matrix here, so both products are matrices
            R = R - (U.conj().T @ R @ U) @ (U @ U.conj().T)
        else:
            if sps.issparse(U):
                U_dense = U.toarray().ravel()
            else:
                U_dense = np.asarray(U).ravel()

            # Relaxation rate of the unit state, U^H R U, a scalar for sparse R too
            uru = U_dense.conj() @ (R @ U_dense)

            # Projector onto the unit state, U U^H
            U_sparse = sps.csc_matrix(U)
            UUt = U_sparse @ U_sparse.conj().T

            # Remove the unit state's relaxation
            if sps.issparse(R):
                R = R - uru * UUt
            else:
                R = R - uru * UUt.toarray()

        # Inform the user
        report(spin_system, 'all cross-relaxation terms have been ignored.')

    elif spin_system['rlx']['keep'] == 'kite':
        # Refuse to process inappropriate cases
        if spin_system['bas']['formalism'] != 'sphten-liouv':
            raise ValueError('kite option is only available for sphten-liouv formalism.')

        # Compile the index of all longitudinal spin orders
        _, M_mat = lin2lm(spin_system['bas']['basis'])
        long_states = np.where(np.sum(np.abs(M_mat), axis=1) == 0)[0]

        # Index the relaxation superoperator
        if sps.issparse(R):
            R_coo = R.tocoo()
            rows_r = R_coo.row
            cols_r = R_coo.col
            vals_r = R_coo.data.copy()
        else:
            rows_r, cols_r = np.nonzero(R)
            vals_r = np.asarray(R[rows_r, cols_r]).ravel().copy()

        # Keep self-relaxation and longitudinal cross-relaxation terms
        long_set = set(long_states.tolist())
        keep_mask = np.array([((r in long_set and c in long_set) or (r == c)) for r, c in zip(rows_r, cols_r)])
        vals_r = vals_r * keep_mask

        # Recompose the relaxation superoperator
        dim = R.shape[0]
        R = sps.csc_matrix((vals_r, (rows_r, cols_r)), shape=(dim, dim))

        # Inform the user
        report(spin_system, 'transverse cross-relaxation terms have been ignored.')

    elif spin_system['rlx']['keep'] == 'secular':
        # Refuse to process inappropriate cases
        if spin_system['bas']['formalism'] != 'sphten-liouv':
            raise ValueError('secular option is only available for sphten-liouv formalism.')

        # Compute base frequencies of basis states
        _, M_mat = lin2lm(spin_system['bas']['basis'])
        frequencies = np.sum(spin_system['inter']['basefrqs'] * M_mat, axis=1)

        # Index the relaxation superoperator
        if sps.issparse(R):
            R_coo = R.tocoo()
            rows_r = R_coo.row
            cols_r = R_coo.col
            vals_r = R_coo.data.copy()
        else:
            rows_r, cols_r = np.nonzero(R)
            vals_r = np.asarray(R[rows_r, cols_r]).ravel().copy()

        # Set the initial keep mask
        keep_mask = np.zeros(len(vals_r), dtype=bool)

        # Loop over unique frequencies
        for omega in np.unique(frequencies):
            # Find the states having the current frequency
            current_frq_group = np.where(frequencies == omega)[0]
            frq_set = set(current_frq_group.tolist())

            # Update the keep mask
            # KEEP: b7f1b0b1433450d2895e54
            keep_mask |= np.array([(r in frq_set and c in frq_set) for r, c in zip(rows_r, cols_r)], dtype=bool)

        # Recompose the relaxation superoperator
        dim = R.shape[0]
        R = sps.csc_matrix((vals_r * keep_mask, (rows_r, cols_r)), shape=(dim, dim))

        # Inform the user
        report(spin_system, 'secular approximation wrt Zeeman Hamiltonian...')
        report(spin_system, 'non-secular cross-relaxation terms have been ignored.')

    elif spin_system['rlx']['keep'] == 'labframe':
        # Inform the user
        report(spin_system, 'returning complete relaxation superoperator (lab frame simulations only).')

    # Add non-selective damping terms
    if 'damp' in spin_system['rlx']['theories']:
        # Anisotropic damping option
        if euler_angles is not None:
            # Update the user
            report(spin_system, 'adding anisotropic non-selective damping terms:')

            # Compute orientation ort (matches alphas=0 of two-angle grids)
            ort = np.array([0, 0, 1]) @ euler2dcm(euler_angles[0], euler_angles[1], euler_angles[2])

            # Get the rate at the current orientation
            damp_rate = spin_system['rlx']['damp_rate']
            if np.isscalar(damp_rate) or (isinstance(damp_rate, np.ndarray) and damp_rate.ndim == 0):
                rate = float(damp_rate)
            else:
                rate = ort @ damp_rate @ ort.conj()

        else:
            # Update the user
            report(spin_system, 'adding isotropic non-selective damping terms:')

            damp_rate = spin_system['rlx']['damp_rate']
            if not np.isscalar(damp_rate):
                report(spin_system, '   WARNING - damping rate anisotropy ignored')

            # Get the isotropic part of the rate
            if np.isscalar(damp_rate):
                rate = damp_rate
            else:
                rate = np.mean(np.diag(damp_rate))

        # Build the relaxation matrix
        formalism = spin_system['bas']['formalism']

        if formalism == 'zeeman-hilb':
            # Update the user
            report(spin_system, '   Hilbert space - unit state will be damped')

            # Damp everything
            R = R - (rate / 2) * unit_oper(spin_system)

        elif formalism in ('zeeman-liouv', 'sphten-liouv'):
            # Update the user
            report(spin_system, '   Liouville space - unit state will not be damped')

            # Damp everything except unit state
            RD = -rate * unit_oper(spin_system)
            U = unit_state(spin_system)

            if sps.issparse(U):
                U_dense = U.toarray().ravel()
            else:
                U_dense = np.asarray(U).ravel()

            # Damping rate of the unit state, U^H RD U, a scalar for sparse RD too
            uru = U_dense.conj() @ (RD @ U_dense)

            # Projector onto the unit state, U U^H
            U_sparse = sps.csc_matrix(U)
            UUt = U_sparse @ U_sparse.conj().T

            # Add the damping with the unit state's part removed
            if sps.issparse(R):
                R = R + RD - uru * UUt
            else:
                R = R + RD - uru * UUt.toarray()

    # Choose the thermalisation model
    if spin_system['rlx']['equilibrium'] == 'zero':
        # Do nothing and inform the user
        report(spin_system, 'thermalisation method: none, relaxation to unit state')

    elif spin_system['rlx']['equilibrium'] == 'IME':
        # Inform the user
        report(spin_system, 'thermalisation method: inhomogeneous master equation')

        # Get the equilibrium state
        if euler_angles is not None:
            # Get the Hamiltonian
            report(spin_system, 'getting lab frame Hamiltonian...')
            H, Q = hamiltonian(assume(spin_system, 'labframe'), 'left', compute_aniso=True)

            # Get the equilibrium state
            report(spin_system, 'getting the equilibrium state at Hamiltonian orientation:')
            report(
                spin_system,
                '  alpha='
                + num2str(euler_angles[0])
                + ', beta='
                + num2str(euler_angles[1])
                + ', gamma='
                + num2str(euler_angles[2])
                + '...',
            )
            rho_eq = equilibrium(spin_system, H, Q, euler_angles)

        else:
            # Get the Hamiltonian
            report(spin_system, 'getting lab frame Hamiltonian...')
            H, _ = hamiltonian(assume(spin_system, 'labframe'), 'left')

            # Get the equilibrium state
            report(spin_system, 'getting the equilibrium state using isotropic Hamiltonian...')
            rho_eq = equilibrium(spin_system, H)

        # Call the thermaliser
        R = thermalize(spin_system, R, None, None, rho_eq, 'IME')

    elif spin_system['rlx']['equilibrium'] == 'dibari':
        # Inform the user
        report(spin_system, 'thermalisation method: DiBari-Levitt')

        # Use DiBari-Levitt thermalization
        if euler_angles is not None:
            # Get the left side Hamiltonian product superoperator
            H, Q = hamiltonian(assume(spin_system, 'labframe'), 'left', compute_aniso=True)

            # Call the thermaliser
            R = thermalize(
                spin_system, R, H + orientation(Q, euler_angles), spin_system['rlx']['temperature'], None, 'dibari'
            )

            # Inform the user
            report(spin_system, 'equilibrium state was computed using anisotropic Hamiltonian at')
            report(
                spin_system,
                '  alpha='
                + num2str(euler_angles[0])
                + ', beta='
                + num2str(euler_angles[1])
                + ', gamma='
                + num2str(euler_angles[2]),
            )

        else:
            # Get the left side Hamiltonian product superoperator
            H, _ = hamiltonian(assume(spin_system, 'labframe'), 'left')

            # Call the thermaliser
            R = thermalize(spin_system, R, H, spin_system['rlx']['temperature'], None, 'dibari')

            # Inform the user
            report(spin_system, 'equilibrium state was computed using isotropic Hamiltonian.')

    else:
        # Complain and bomb out
        raise ValueError('unknown equilibrium specification.')

    # Add bosonic mode dissipators
    if boson_terms:
        # Update the user
        report(spin_system, 'adding bosonic mode dissipators...')

        # Add thermalised GKSL dissipators for the modes
        R = R + rlx_modes(spin_system)

    # Perform final clean-up and make array complex for later
    R = clean_up(spin_system, R, spin_system['tols']['rlx_zero'])

    # Ensure complex dtype
    if sps.issparse(R):
        R = R.astype(complex)
    else:
        R = np.asarray(R, dtype=complex)

    # Print matrix diagnostics
    if sps.issparse(R):
        nnz_R = R.nnz
        numel_R = R.shape[0] * R.shape[1]
        is_sparse = True
    else:
        nnz_R = np.count_nonzero(R)
        numel_R = R.size
        is_sparse = False

    report(
        spin_system,
        'final relaxation superoperator density '
        + num2str(100 * nnz_R / numel_R)
        + '%, nnz(R)='
        + num2str(nnz_R)
        + ', sparsity '
        + num2str(is_sparse),
    )

    # Estimate memory footprint
    if sps.issparse(R):
        # Count a complex sparse matrix with 64-bit indices: 16 bytes of data and a row index per
        # stored element, at least one, and a column pointer per column and one
        mem_bytes = 24 * max(R.nnz, 1) + 8 * (R.shape[1] + 1)
    else:
        mem_bytes = R.nbytes
    report(spin_system, 'memory footprint of the relaxation superoperator: ' + num2str(mem_bytes / (1024**3)) + ' GB')

    return R


def _defaults(spin_system: dict) -> dict:
    """Default option values."""

    # Make a shallow copy so we do not mutate the caller's dict
    spin_system = dict(spin_system)
    if 'rlx' not in spin_system:
        spin_system['rlx'] = {}
    else:
        spin_system['rlx'] = dict(spin_system['rlx'])

    if 'equilibrium' not in spin_system['rlx']:
        report(spin_system, 'relaxation destination not specified, assuming zero.')
        spin_system['rlx']['equilibrium'] = 'zero'

    if 'dfs' not in spin_system['rlx']:
        report(spin_system, 'dynamic frequency shift policy not specified, DFS will be ignored.')
        spin_system['rlx']['dfs'] = 'ignore'

    if 'keep' not in spin_system['rlx']:
        if 'modes' in spin_system['inter']:
            report(spin_system, 'retention policy not specified, complete superoperator will be returned.')
        spin_system['rlx']['keep'] = 'labframe'

    return spin_system


def _grumble(spin_system: dict) -> None:
    """Input validation for relaxation."""

    if 'rlx' not in spin_system:
        raise ValueError('relaxation data (rlx) is missing from the spin_system structure.')
    if 'theories' not in spin_system['rlx']:
        raise ValueError('relaxation data (rlx.theories) is missing from the spin_system structure.')
    if not isinstance(spin_system['rlx']['theories'], list):
        raise ValueError("spin_system['rlx']['theories'] must be a list of character strings.")
    for item in spin_system['rlx']['theories']:
        if not isinstance(item, str):
            raise ValueError("spin_system['rlx']['theories'] must be a list of character strings.")

    valid_theories = [
        'none',
        'damp',
        't1_t2',
        'SRSK',
        'SRFK',
        'redfield',
        'lindblad',
        'nottingham',
        'weizmann',
        'naka-zwan',
    ]
    for theory in spin_system['rlx']['theories']:
        if theory not in valid_theories:
            raise ValueError('unrecognised relaxation theory specification.')

    if 'SRSK' in spin_system['rlx']['theories'] and spin_system['bas']['formalism'] == 'zeeman-liouv':
        raise ValueError('SRSK relaxation theory is not implemented for zeeman-liouv formalism.')

    if 'redfield' in spin_system['rlx']['theories'] and 'naka-zwan' in spin_system['rlx']['theories']:
        raise ValueError('redfield and naka-zwan are alternative evaluations of the same kernel, specify one.')

    formalism = spin_system['bas']['formalism']

    if formalism == 'zeeman-liouv' and spin_system['rlx']['keep'] == 'diagonal':
        raise ValueError('diagonal relaxation retention is not implemented for zeeman-liouv formalism.')

    if 't1_t2' in spin_system['rlx']['theories'] and formalism != 'sphten-liouv':
        raise ValueError('extended T1,T2 relaxation theory is only available for sphten-liouv formalism.')
    if 'redfield' in spin_system['rlx']['theories'] and formalism != 'sphten-liouv':
        raise ValueError('Redfield relaxation theory is only available for sphten-liouv formalism.')
    if 'naka-zwan' in spin_system['rlx']['theories'] and formalism != 'sphten-liouv':
        raise ValueError('Nakajima-Zwanzig relaxation theory is only available for sphten-liouv formalism.')
    if 'naka-zwan' in spin_system['rlx']['theories'] and (
        'nz_shift' not in spin_system['rlx'] or 'nz_onshell' not in spin_system['rlx']
    ):
        raise ValueError("Nakajima-Zwanzig theory requires nz_shift and nz_onshell in spin_system['rlx'].")
    if 'lindblad' in spin_system['rlx']['theories'] and formalism not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('Lindblad relaxation theory is only available in Liouville space.')
    if 'nottingham' in spin_system['rlx']['theories'] and formalism not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('Nottingham relaxation theory is only available in Liouville space.')
    # DIV: 7f08917f319779d5cc0a77
    if 'nottingham' in spin_system['rlx']['theories'] and (
        len(spin_system['chem']['parts']) != 1 or sum(iso == 'E' for iso in spin_system['comp']['isotopes']) != 2
    ):
        raise ValueError('Nottingham relaxation requires a single substance with exactly two electrons.')
    if 'weizmann' in spin_system['rlx']['theories'] and formalism not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('Weizmann relaxation theory is only available in Liouville space.')
    if 'SRFK' in spin_system['rlx']['theories'] and formalism not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('SRFK relaxation theory is only available in Liouville space.')
    if 'SRSK' in spin_system['rlx']['theories'] and formalism not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('SRSK relaxation theory is only available in Liouville space.')
    if spin_system['rlx']['equilibrium'] == 'IME' and formalism not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('IME thermalisation is only available in Liouville space.')
    if spin_system['rlx']['equilibrium'] == 'dibari' and spin_system['rlx'].get('temperature', 0) == 0:
        raise ValueError('DiBari-Levitt thermalization cannot be used with the high-temperature approximation.')


# There are horrible people who, instead of solving a problem, tangle
# it up and make it harder to solve for anyone who wants to deal with
# it. Whoever does not know how to hit the nail on the head should be
# asked not to hit it at all.
#
# Friedrich Nietzsche
