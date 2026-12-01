"""
Sets case-specific assumptions for various simulation contexts. This
function determines the behaviour of the Hamiltonian generation func-
tion and should be called before the Hamiltonian is requested. The
function text is self-explanatory - interaction strength parameters
are set in each section according to the physical requirements of
each specific simulation context. Syntax:

    spin_system = assume(spin_system, assumptions, retention)

Parameters:

    assumptions - 'nmr'  for high-field NMR

                  'esr'  for electron rotating frame ESR

                  'deer' for DEER spectroscopy

                  'deer-zz' for DEER spectroscopy with electron
                            flip-flop terms removed

                  'labframe' for full laboratory frame simulation
                             with all Hamiltonian terms retained;
                             bosonic modes are allowed and stay in
                             the laboratory frame with all of their
                             interaction terms retained

                  'qnmr'     for quadrupolar NMR with numerical
                             rotating frames: spin-1/2 particles
                             will be in the rotating frame but
                             spin>1/2 particles initially in the
                             laboratory frame

                  'cavity'   for cavity QED: spins and bosonic
                             modes in a common rotating frame with
                             the rotating wave approximation, mode
                             energies to be built as detunings from
                             the carrier frequency, exchange terms
                             keeping flip-flop components only,
                             anharmonicity, Kerr, and dispersive
                             terms in full; longitudinal and modu-
                             lation terms are disallowed because
                             they average out

                  'spin-phonon' for spins in their usual rotating
                             frames with bosonic modes in the la-
                             boratory frame: electron and nuclear
                             terms as in the 'esr' set, electron-
                             mode exchange terms dropped as non-
                             secular, mode-mode and nucleus-mode
                             exchange terms retained in full,
                             longitudinal, dispersive, and modula-
                             tion terms and all diagonal mode
                             terms retained

    retention  -  'zeeman' drops all spin-spin interactions

                  'couplings' drops all Zeeman interactions

Outputs:

    the function returns an updated copy of the spin_system object;
    the caller's spin_system is not changed

Translated from assume.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=assume.m

"""

from __future__ import annotations

from spintropy import report


def assume(spin_system: dict, assumptions: str, retention: str | None = None) -> dict:
    """Sets physical assumptions for interaction processing."""

    # Check consistency
    _grumble(assumptions, retention)

    # Work on a copy to avoid mutating the caller's spin_system
    spin_system = dict(spin_system)
    spin_system['inter'] = dict(spin_system['inter'])
    spin_system['inter']['zeeman'] = dict(spin_system['inter']['zeeman'])
    spin_system['inter']['giant'] = dict(spin_system['inter']['giant'])
    spin_system['inter']['coupling'] = dict(spin_system['inter']['coupling'])
    # DIV: c8a8c85059c5448ad45c42
    if 'modes' in spin_system['inter']:
        spin_system['inter']['modes'] = dict(spin_system['inter']['modes'])

    # Store the assumption specification
    spin_system['inter']['assumptions'] = assumptions

    # Get the number of spins
    nspins = spin_system['comp']['nspins']

    # Preallocate the arrays
    spin_system['inter']['zeeman']['strength'] = [None] * nspins
    spin_system['inter']['giant']['strength'] = [None] * nspins
    spin_system['inter']['coupling']['strength'] = [[None] * nspins for _ in range(nspins)]

    # Get isotope list for convenience
    isotopes = spin_system['comp']['isotopes']

    # Set the approximations
    if assumptions == 'nmr':
        # Disallow particles that are not spins
        if any(t in spin_system['comp']['types'] for t in ('C', 'V', 'T')):
            raise ValueError('Cavities, phonons, and transmons are not allowed under this assumption set.')

        # Do the reporting
        report(spin_system, 'generic high-field NMR assumption set:')
        report(spin_system, '  rotating frame approximation for electrons,')
        report(spin_system, '  rotating frame approximation for nuclei,')
        report(spin_system, '  secular terms for electron Zeeman interactions,')
        report(spin_system, '  secular terms for nuclear Zeeman interactions,')
        report(spin_system, '  secular terms for giant spin model interactions,')
        report(spin_system, '  secular coupling terms for spins belonging to the same species,')
        report(spin_system, '  weak coupling terms for spins belonging to different species,')
        report(spin_system, '  secular coupling terms for quadratic couplings.')

        # Process Zeeman interactions
        for n in range(nspins):
            # All Zeeman interactions should be secular
            spin_system['inter']['zeeman']['strength'][n] = 'secular'

        # Process couplings
        for n in range(nspins):
            # Giant spin terms should be secular
            spin_system['inter']['giant']['strength'][n] = 'secular'

            # For spin-spin couplings, it depends
            for k in range(nspins):
                if isotopes[n] == isotopes[k]:
                    # Couplings between spins of the same type
                    # should be secular
                    spin_system['inter']['coupling']['strength'][n][k] = 'secular'

                else:
                    # Couplings between spins of different types
                    # should be weak
                    spin_system['inter']['coupling']['strength'][n][k] = 'zz'

    elif assumptions in ('esr', 'deer'):
        # Disallow particles that are not spins
        if any(t in spin_system['comp']['types'] for t in ('C', 'V', 'T')):
            raise ValueError('Cavities, phonons, and transmons are not allowed under this assumption set.')

        # Do the reporting
        report(spin_system, 'generic high-field EPR/DEER assumption set:')
        report(spin_system, '  rotating frame approximation for electrons,')
        report(spin_system, '  laboratory frame simulation for nuclei,')
        report(spin_system, '  secular terms for electron Zeeman interactions,')
        report(spin_system, '  all terms for nuclear Zeeman interactions,')
        report(spin_system, '  secular terms for inter-electron couplings,')
        report(spin_system, '  secular terms for electron zero-field splittings,')
        report(spin_system, '  secular terms for giant spin model interactions,')
        report(spin_system, '  weak and pseudosecular terms for hyperfine couplings,')
        report(spin_system, '  all terms for inter-nuclear couplings,')
        report(spin_system, '  all terms for nuclear quadrupolar couplings.')

        # Process Zeeman interactions
        for n in range(nspins):
            if isotopes[n].startswith('E'):
                # Electron Zeeman interactions should be secular
                spin_system['inter']['zeeman']['strength'][n] = 'secular'

            else:
                # Full Zeeman tensors should be used for nuclei
                spin_system['inter']['zeeman']['strength'][n] = 'full'

        # Process couplings
        for n in range(nspins):
            # Giant spin terms should be secular
            spin_system['inter']['giant']['strength'][n] = 'secular'

            # For spin-spin couplings, it depends
            for k in range(nspins):
                if isotopes[n].startswith('E') and not isotopes[k].startswith('E'):
                    # Couplings from electrons to nuclei should
                    # be left-secular
                    spin_system['inter']['coupling']['strength'][n][k] = 'z*'

                elif isotopes[k].startswith('E') and not isotopes[n].startswith('E'):
                    # Couplings from nuclei to electrons should
                    # be right-secular
                    spin_system['inter']['coupling']['strength'][n][k] = '*z'

                elif isotopes[n].startswith('E') and isotopes[k].startswith('E'):
                    # Couplings between electrons should be secular
                    spin_system['inter']['coupling']['strength'][n][k] = 'secular'

                else:
                    # Couplings between nuclei should be strong
                    spin_system['inter']['coupling']['strength'][n][k] = 'strong'

    elif assumptions == 'deer-zz':
        # Disallow particles that are not spins
        if any(t in spin_system['comp']['types'] for t in ('C', 'V', 'T')):
            raise ValueError('Cavities, phonons, and transmons are not allowed under this assumption set.')

        # Do the reporting
        report(spin_system, 'specialised (electron ZZ only) DEER assumption set:')
        report(spin_system, '  rotating frame approximation for electrons,')
        report(spin_system, '  laboratory frame simulation for nuclei,')
        report(spin_system, '  secular terms for electron Zeeman interactions,')
        report(spin_system, '  all terms for nuclear Zeeman interactions,')
        report(spin_system, '  weak terms for inter-electron couplings,')
        report(spin_system, '  secular terms for electron zero-field splittings,')
        report(spin_system, '  secular terms for giant spin model interactions,')
        report(spin_system, '  weak and pseudosecular terms for hyperfine couplings,')
        report(spin_system, '  all terms for inter-nuclear couplings,')
        report(spin_system, '  all terms for nuclear quadrupolar couplings.')

        # Process Zeeman interactions
        for n in range(nspins):
            if isotopes[n].startswith('E'):
                # Electron Zeeman interactions should be secular
                spin_system['inter']['zeeman']['strength'][n] = 'secular'

            else:
                # Full Zeeman tensors should be used for nuclei
                spin_system['inter']['zeeman']['strength'][n] = 'full'

        # Process couplings
        for n in range(nspins):
            # Giant spin terms should be secular
            spin_system['inter']['giant']['strength'][n] = 'secular'

            # For spin-spin couplings, it depends
            for k in range(nspins):
                if isotopes[n].startswith('E') and not isotopes[k].startswith('E'):
                    # Couplings from electron to nucleus should
                    # be left-secular
                    spin_system['inter']['coupling']['strength'][n][k] = 'z*'

                elif isotopes[k].startswith('E') and not isotopes[n].startswith('E'):
                    # Couplings from nucleus to electron should
                    # be right-secular
                    spin_system['inter']['coupling']['strength'][n][k] = '*z'

                elif isotopes[n].startswith('E') and isotopes[k].startswith('E') and n != k:
                    # Couplings between different electrons should
                    # be weak
                    spin_system['inter']['coupling']['strength'][n][k] = 'zz'

                elif isotopes[n].startswith('E') and isotopes[k].startswith('E') and n == k:
                    # Quadratic couplings on each electron should
                    # be secular
                    spin_system['inter']['coupling']['strength'][n][k] = 'secular'

                else:
                    # Couplings between nuclei should be strong
                    spin_system['inter']['coupling']['strength'][n][k] = 'strong'

    elif assumptions == 'labframe':
        # Do the reporting
        report(spin_system, 'lab frame assumption set - no assumptions:')
        report(spin_system, '  laboratory frame simulation for electrons,')
        report(spin_system, '  laboratory frame simulation for nuclei,')
        report(spin_system, '  all terms for electron Zeeman interactions,')
        report(spin_system, '  all terms for nuclear Zeeman interactions,')
        report(spin_system, '  all terms for giant spin model interactions,')
        report(spin_system, '  all terms for all couplings.')

        # Do the reporting for bosonic modes
        if any(t in spin_system['comp']['types'] for t in ('C', 'V', 'T')):
            report(spin_system, '  laboratory frame simulation for bosonic modes,')
            report(spin_system, '  exchange terms keep counter-rotating components,')
            report(spin_system, '  all anharmonicity, Kerr, longitudinal, and dispersive terms retained,')
            report(spin_system, '  all Hamiltonian modulation terms retained.')

        # Process Zeeman interactions
        for n in range(nspins):
            # Full Zeeman tensors should be used for all spins
            spin_system['inter']['zeeman']['strength'][n] = 'full'

        # Process couplings
        for n in range(nspins):
            # Giant spin terms should be full
            spin_system['inter']['giant']['strength'][n] = 'strong'

            # The same applies to all couplings
            for k in range(nspins):
                # Full coupling tensors should be used for all spins
                spin_system['inter']['coupling']['strength'][n][k] = 'strong'

        # Process bosonic mode terms
        if 'modes' in spin_system['inter']:
            # DIV: ecf65e4583363b7e898a4e
            spin_system['inter']['modes']['strength'] = {
                'frqs': 'full',
                'anharms': 'full',
                'exchange': 'strong',
                'kerr': 'full',
                'longitudinal': 'full',
                'dispersive': 'full',
                'coupling_mod': 'full',
                'zeeman_mod': 'full',
            }

    elif assumptions == 'se_dnp_h+':
        # Disallow particles that are not spins
        if any(t in spin_system['comp']['types'] for t in ('C', 'V', 'T')):
            raise ValueError('Cavities, phonons, and transmons are not allowed under this assumption set.')

        # Do the reporting
        report(spin_system, 'H+ part of the solid effect DNP Hamiltonian:')
        report(spin_system, '  EzNp parts of electron-nuclear couplings,')
        report(spin_system, '  T(L,+1) parts of inter-nuclear couplings,')
        report(spin_system, '  all inter-electron interactions ignored,')
        report(spin_system, '  all giant spin model interactions ignored,')
        report(spin_system, '  all quadratic interactions ignored,')
        report(spin_system, '  all Zeeman interactions ignored.')

        # Ignore all Zeeman interactions
        for n in range(nspins):
            spin_system['inter']['zeeman']['strength'][n] = 'ignore'

        # Process couplings
        for n in range(nspins):
            # Ignore all giant spin model terms
            spin_system['inter']['giant']['strength'][n] = 'ignore'

            # For spin-spin couplings, it depends
            for k in range(nspins):
                if n == k:
                    # Ignore quadratic couplings
                    spin_system['inter']['coupling']['strength'][n][k] = 'ignore'

                elif isotopes[n].startswith('E') and not isotopes[k].startswith('E'):
                    # Keep EzN+ for electron-nuclear couplings
                    spin_system['inter']['coupling']['strength'][n][k] = 'z+'

                elif isotopes[k].startswith('E') and not isotopes[n].startswith('E'):
                    # Keep N+Ez for nuclear-electron couplings
                    spin_system['inter']['coupling']['strength'][n][k] = '+z'

                elif isotopes[n].startswith('E') and isotopes[k].startswith('E'):
                    # Ignore couplings between electrons
                    spin_system['inter']['coupling']['strength'][n][k] = 'ignore'

                elif not isotopes[k].startswith('E') and not isotopes[n].startswith('E'):
                    # Keep the T(L,+1) component of
                    # inter-nuclear couplings
                    spin_system['inter']['coupling']['strength'][n][k] = 'T(L,+1)'

    elif assumptions == 'se_dnp_h-':
        # Disallow particles that are not spins
        if any(t in spin_system['comp']['types'] for t in ('C', 'V', 'T')):
            raise ValueError('Cavities, phonons, and transmons are not allowed under this assumption set.')

        # Do the reporting
        report(spin_system, 'H- part of the solid effect DNP Hamiltonian:')
        report(spin_system, '  EzNm parts of electron-nuclear couplings,')
        report(spin_system, '  T(L,-1) parts of inter-nuclear couplings,')
        report(spin_system, '  all inter-electron interactions ignored,')
        report(spin_system, '  all giant spin model interactions ignored,')
        report(spin_system, '  all quadratic interactions ignored,')
        report(spin_system, '  all Zeeman interactions ignored.')

        # Ignore all Zeeman interactions
        for n in range(nspins):
            spin_system['inter']['zeeman']['strength'][n] = 'ignore'

        # Process couplings
        for n in range(nspins):
            # Ignore all giant spin model terms
            spin_system['inter']['giant']['strength'][n] = 'ignore'

            # For spin-spin couplings, it depends
            for k in range(nspins):
                if n == k:
                    # Ignore quadratic couplings
                    spin_system['inter']['coupling']['strength'][n][k] = 'ignore'

                elif isotopes[n].startswith('E') and not isotopes[k].startswith('E'):
                    # Keep EzN- for electron-nuclear couplings
                    spin_system['inter']['coupling']['strength'][n][k] = 'z-'

                elif isotopes[k].startswith('E') and not isotopes[n].startswith('E'):
                    # Keep N-Ez for nuclear-electron couplings
                    spin_system['inter']['coupling']['strength'][n][k] = '-z'

                elif isotopes[n].startswith('E') and isotopes[k].startswith('E'):
                    # Ignore couplings between electrons
                    spin_system['inter']['coupling']['strength'][n][k] = 'ignore'

                elif not isotopes[k].startswith('E') and not isotopes[n].startswith('E'):
                    # Keep the T(L,-1) component of
                    # inter-nuclear couplings
                    spin_system['inter']['coupling']['strength'][n][k] = 'T(L,-1)'

    elif assumptions == 'se_dnp_h0':
        # Disallow particles that are not spins
        if any(t in spin_system['comp']['types'] for t in ('C', 'V', 'T')):
            raise ValueError('Cavities, phonons, and transmons are not allowed under this assumption set.')

        # Do the reporting
        report(spin_system, 'H0 part of the solid effect DNP Hamiltonian:')
        report(spin_system, '  EzNz parts of electron-nuclear couplings,')
        report(spin_system, '  secular parts of inter-nuclear couplings,')
        report(spin_system, '  all inter-electron interactions ignored,')
        report(spin_system, '  all giant spin model interactions ignored,')
        report(spin_system, '  all quadratic interactions ignored,')
        report(spin_system, '  all Zeeman interactions ignored.')

        # Ignore all Zeeman interactions
        for n in range(nspins):
            spin_system['inter']['zeeman']['strength'][n] = 'ignore'

        # Process couplings
        for n in range(nspins):
            # Ignore all giant spin model terms
            spin_system['inter']['giant']['strength'][n] = 'ignore'

            # For spin-spin couplings, it depends
            for k in range(nspins):
                if n == k:
                    # Ignore quadratic couplings
                    spin_system['inter']['coupling']['strength'][n][k] = 'ignore'

                elif isotopes[n].startswith('E') and not isotopes[k].startswith('E'):
                    # Keep EzNz for electron-nuclear couplings
                    spin_system['inter']['coupling']['strength'][n][k] = 'zz'

                elif isotopes[k].startswith('E') and not isotopes[n].startswith('E'):
                    # Keep NzEz for nuclear-electron couplings
                    spin_system['inter']['coupling']['strength'][n][k] = 'zz'

                elif isotopes[n].startswith('E') and isotopes[k].startswith('E'):
                    # Ignore couplings between electrons
                    spin_system['inter']['coupling']['strength'][n][k] = 'ignore'

                elif not isotopes[k].startswith('E') and not isotopes[n].startswith('E'):
                    # Keep the secular component of
                    # inter-nuclear couplings
                    spin_system['inter']['coupling']['strength'][n][k] = 'secular'

    elif assumptions == 'qnmr':
        # Disallow particles that are not spins
        if any(t in spin_system['comp']['types'] for t in ('C', 'V', 'T')):
            raise ValueError('Cavities, phonons, and transmons are not allowed under this assumption set.')

        # Do the reporting
        report(spin_system, 'generic quadrupolar NMR assumption set:')
        report(spin_system, '  rotating frame approximation for S=1/2 nuclei,')
        report(spin_system, '  laboratory frame simulation for S>1/2 nuclei,')
        report(spin_system, '  electrons disallowed by the approximation,')
        report(spin_system, '  secular Zeeman terms for S=1/2 nuclei,')
        report(spin_system, '  all Zeeman terms for S>1/2 nuclei,')
        report(spin_system, '  secular terms for couplings between S=1/2 nuclei,')
        report(spin_system, '  weak and pseudosecular terms for couplings between S=1/2 and S>1/2 nuclei,')
        report(spin_system, '  all terms for couplings between S>1/2 nuclei,')
        report(spin_system, '  all terms for nuclear quadrupolar couplings.')

        # Get multiplicities for convenience
        mults = spin_system['comp']['mults']

        # Process Zeeman interactions
        for n in range(nspins):
            # Check for electrons
            if isotopes[n].startswith('E'):
                # DIV: ac246a9fc09a458c057445
                raise ValueError('electrons are not permitted in overtone NMR simulations.')

            # Assign strength parameters
            if mults[n] == 2:
                # S=1/2 Zeeman interactions should be secular
                spin_system['inter']['zeeman']['strength'][n] = 'secular'

            else:
                # All other Zeeman interactions should be strong
                spin_system['inter']['zeeman']['strength'][n] = 'full'

        # Process couplings
        for n in range(nspins):
            # Ignore all giant spin model terms
            spin_system['inter']['giant']['strength'][n] = 'ignore'

            # For spin-spin couplings, it depends
            for k in range(nspins):
                # Assign strength parameters
                if mults[n] == 2 and mults[k] > 2:
                    # Couplings from S=1/2 to S>1/2 nuclei should
                    # be left-secular
                    spin_system['inter']['coupling']['strength'][n][k] = 'z*'

                elif mults[n] > 2 and mults[k] == 2:
                    # Couplings from S>1/2 to S=1/2 nuclei should
                    # be right-secular
                    spin_system['inter']['coupling']['strength'][n][k] = '*z'

                elif mults[n] == 2 and mults[k] == 2:
                    # Couplings between S=1/2 nuclei should be
                    # secular
                    spin_system['inter']['coupling']['strength'][n][k] = 'secular'

                else:
                    # Couplings between S>1/2 nuclei should be
                    # strong
                    spin_system['inter']['coupling']['strength'][n][k] = 'strong'

    elif assumptions == 'cavity':
        # Do the reporting
        report(spin_system, 'cavity QED assumption set - common rotating frame with RWA:')
        report(spin_system, '  rotating frame approximation for all spins,')
        report(spin_system, '  secular terms for all Zeeman interactions,')
        report(spin_system, '  secular terms for giant spin model interactions,')
        report(spin_system, '  secular terms for all spin-spin couplings,')
        report(spin_system, '  mode energies to be built as carrier detunings,')
        report(spin_system, '  exchange terms keep flip-flop components only,')
        report(spin_system, '  anharmonicity, Kerr, and dispersive terms retained in full.')

        # Process Zeeman interactions
        for n in range(nspins):
            # All Zeeman interactions should be secular
            spin_system['inter']['zeeman']['strength'][n] = 'secular'

        # Process couplings
        for n in range(nspins):
            # Giant spin terms should be secular
            spin_system['inter']['giant']['strength'][n] = 'secular'

            # All spin-spin couplings should be secular
            for k in range(nspins):
                spin_system['inter']['coupling']['strength'][n][k] = 'secular'

        # Process bosonic mode terms
        if 'modes' in spin_system['inter']:
            modes = spin_system['inter']['modes']

            # Disallow longitudinal terms that average out under the RWA
            # DIV: 2fae6b5b72edf0f5485284
            if any(entry is not None for row in modes['longitudinal'] for entry in row):
                raise ValueError('longitudinal couplings average to zero in this frame, use spin-phonon or labframe.')

            # Disallow modulation terms that average out under the RWA
            # DIV: 2fae6b5b72edf0f5485284
            if any(entry is not None for row in modes['coupling_mod'] for entry in row) or any(
                entry is not None for row in modes['zeeman_mod'] for entry in row
            ):
                raise ValueError(
                    'Hamiltonian modulation terms average to zero in this frame, use spin-phonon or labframe.'
                )

            # Set mode term strengths
            # DIV: ecf65e4583363b7e898a4e
            modes['strength'] = {
                'frqs': 'offset',
                'anharms': 'full',
                'exchange': 'rwa',
                'kerr': 'full',
                'longitudinal': 'ignore',
                'dispersive': 'full',
                'coupling_mod': 'ignore',
                'zeeman_mod': 'ignore',
            }

    elif assumptions == 'spin-phonon':
        # Do the reporting
        report(spin_system, 'spin-phonon assumption set - lab frame bosonic modes:')
        report(spin_system, '  rotating frame approximation for electrons,')
        report(spin_system, '  laboratory frame simulation for nuclei,')
        report(spin_system, '  laboratory frame simulation for bosonic modes,')
        report(spin_system, '  secular terms for electron Zeeman interactions,')
        report(spin_system, '  all terms for nuclear Zeeman interactions,')
        report(spin_system, '  secular terms for inter-electron couplings,')
        report(spin_system, '  secular terms for giant spin model interactions,')
        report(spin_system, '  weak and pseudosecular terms for hyperfine couplings,')
        report(spin_system, '  all terms for inter-nuclear couplings,')
        report(spin_system, '  electron-mode exchange terms dropped as non-secular in this frame,')
        report(spin_system, '  mode-mode and nucleus-mode exchange terms retained in full,')
        report(spin_system, '  all longitudinal, dispersive, and modulation terms retained.')

        # Process Zeeman interactions
        for n in range(nspins):
            if isotopes[n].startswith('E'):
                # Electron Zeeman interactions should be secular
                spin_system['inter']['zeeman']['strength'][n] = 'secular'

            else:
                # Full Zeeman tensors should be used for nuclei
                spin_system['inter']['zeeman']['strength'][n] = 'full'

        # Process couplings
        for n in range(nspins):
            # Giant spin terms should be secular
            spin_system['inter']['giant']['strength'][n] = 'secular'

            # For spin-spin couplings, it depends
            for k in range(nspins):
                if isotopes[n].startswith('E') and not isotopes[k].startswith('E'):
                    # Couplings from electrons to nuclei should
                    # be left-secular
                    spin_system['inter']['coupling']['strength'][n][k] = 'z*'

                elif isotopes[k].startswith('E') and not isotopes[n].startswith('E'):
                    # Couplings from nuclei to electrons should
                    # be right-secular
                    spin_system['inter']['coupling']['strength'][n][k] = '*z'

                elif isotopes[n].startswith('E') and isotopes[k].startswith('E'):
                    # Couplings between electrons should be secular
                    spin_system['inter']['coupling']['strength'][n][k] = 'secular'

                else:
                    # Couplings between nuclei should be strong
                    spin_system['inter']['coupling']['strength'][n][k] = 'strong'

        # Process bosonic mode terms
        if 'modes' in spin_system['inter']:
            # DIV: ecf65e4583363b7e898a4e
            spin_system['inter']['modes']['strength'] = {
                'frqs': 'full',
                'anharms': 'full',
                'exchange': 'nonelec',
                'kerr': 'full',
                'longitudinal': 'full',
                'dispersive': 'full',
                'coupling_mod': 'full',
                'zeeman_mod': 'full',
            }

    else:
        # Complain and bomb out
        raise ValueError('unrecognized assumption set.')

    # Refuse retention options when bosonic modes are present
    if retention in ('zeeman', 'couplings') and 'modes' in spin_system['inter']:
        raise ValueError('retention options are undefined for spin-boson systems.')

    # Choose the terms to retain
    if retention is not None and retention == 'couplings':
        for n in range(nspins):
            spin_system['inter']['zeeman']['strength'][n] = 'ignore'
        report(spin_system, 'WARNING - all Zeeman interactions will be ignored.')

    elif retention is not None and retention == 'zeeman':
        for n in range(nspins):
            spin_system['inter']['giant']['strength'][n] = 'ignore'
            for k in range(nspins):
                spin_system['inter']['coupling']['strength'][n][k] = 'ignore'
        report(spin_system, 'WARNING - only Zeeman interactions will be included.')

    return spin_system


def _grumble(assumptions: str, retention: str | None = None) -> None:
    """Input validation for assume."""

    if not isinstance(assumptions, str):
        # DIV: 583d7f84274ef0e6d129e9
        raise ValueError('assumptions argument must be a character string.')

    if retention is not None and not isinstance(retention, str):
        raise ValueError('retention argument must be a character string.')


# Humanity has advanced, when it has advanced, not because it has
# been sober, responsible, and cautious, but because it has been
# playful, rebellious, and immature.
#
# Tom Robbins
