"""
Makes Spinach data structures from parsed outputs of electronic
structure theory packages, such as Gaussian and ORCA. Syntax:

    sys, inter = g2spinach(props, particles, references, options)

Parameters:

    props      - the output of gparse() or oparse(); EPR import
                 requires props['isotopes'] for each nonempty HFC:
                 Gaussian mass numbers or ORCA isotope strings.
                 HFCs are scaled by target/source gyromagnetic
                 ratio before thresholding and purging.

    particles  - a list of the following form:

                         [['H','1H'],['N','15N'],...]

                 giving the list of elements and isotopes that
                 should be imported. If the isotope list contains
                 an electron, e.g. [['E','E'],['H','1H'],...],
                 then EPR mode is assumed - chemical shielding
                 and scalar couplings are ignored, but g-tensor
                 and hyperfine couplings are included.

    references - a vector of absolute shielding values for
                 the reference substances that are to be
                 placed at zero ppm chemical shift; you ne-
                 ed to run separate electronic structure
                 theory calculations for those substances
                 wuth the same method. Absolute isotropic
                 shielding values for tetramethylsilane in
                 vacuum are:

                  GIAO                  13C       1H
                  B3LYP/6-31G*        189.6621  32.1833
                  B3LYP/6-311+G(2d,p) 182.4485  31.8201
                  HF/6-31G*           199.9711  32.5957
                  HF/6-311+G(2d,p)    192.5828  32.0710

                  CSGT                  13C       1H
                  B3LYP/6-31G*        188.5603  29.1952
                  B3LYP/6-311+G(2d,p) 182.1386  31.7788
                  HF/6-31G*           196.8670  29.5517
                  HF/6-311+G(2d,p)    192.5701  31.5989

                 This setting is ignored when electrons are
                 present in the system.

    options['min_j']   -  scalar coupling threshold in Hz. J-coup-
                          lings smaller than this value will be
                          ignored in the NMR mode.

    options['min_hfc'] -  hyperfine coupling threshold in Hz. Hy-
                          perfine tensors with a Frobenius norm
                          smaller than this value will be ignored
                          in the EPR mode.

    options['purge']   -  if set to 'on' in EPR mode, removes the
                          spins with hyperfine coupling below
                          options['min_hfc'] from the spin system.

    options['no_xyz']  -  if set to 1, causes the function to ig-
                          nore the coordinate information and
                          only keep the interaction tensors

Outputs:

    sys['isotopes']              Nspins-element list of strings

    inter['coordinates']         Nspins x 3 nested list, Angstrom. Not
                                 returned if there is an electron in the
                                 isotope list (in the EPR case it is not
                                 a good idea to use the molecular
                                 coordinates for spins).

    inter['zeeman']['matrix']    Nspins-element list of 3x3 matrices,
                                 ppm for nuclei, g-tensor for electrons.
                                 Zero interactions have zero matrices.

    inter['coupling']['matrix']  Nspins x Nspins nested list of 3x3 mat-
                                 rices, all in Hz. Zero interactions have
                                 zero matrices.

    inter['coupling']['scalar']  Nspins x Nspins nested list of scalar
                                 couplings, all in Hz. Zero couplings are
                                 returned as zeros.

    inter['spinrot']['matrix']   spin-rotation coupling tensors for
                                 each nucleus

Translated from g2spinach.m

MATLAB implementation author(s):

    janm@umbc.edu
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=g2spinach.m

"""

from __future__ import annotations

import re

import numpy as np

from spintropy import spin, gauss2mhz


def _grumble(props: dict, particles: list, references: np.ndarray, options: dict | None) -> np.ndarray:
    """Consistency enforcement; returns the magnetogyric ratio of each atom's HFC source isotope."""
    if not isinstance(props, dict):
        raise ValueError('the first argument must be a structure returned by gparse().')
    if not isinstance(particles, list):
        raise ValueError("the second argument must have the form {{'H','1H'},{'C','13C'},...}")
    if not isinstance(references, (list, np.ndarray)) or len(particles) != len(references):
        raise ValueError('references must be a numerical array with the same number of entries as nuclei.')

    # Resolve the source isotope of every selected nonempty hyperfine tensor
    source_gammas = np.zeros(0)
    all_particle_elements = []
    for p in particles:
        all_particle_elements.extend(p)
    if 'E' in all_particle_elements:
        elements = [entry[0] for entry in particles]
        source_gammas = np.zeros(len(props['symbols']))
        for n in range(len(props['symbols'])):
            if props['symbols'][n] not in elements or _isempty(props['hfc']['full']['matrix'][n]):
                continue

            # Refuse source isotope metadata that does not align with the atoms
            # DIV: 699a25551b883ef15247c3
            if 'isotopes' in props and _numel(props['isotopes']) != len(props['symbols']):
                raise ValueError(
                    'EPR import requires an explicit HFC source isotope '
                    'for each atom: props.isotopes and props.symbols must '
                    'have the same length; subset both with the same indices.'
                )

            # Read the source isotope from the parser metadata
            source_iso: object = ''
            if 'isotopes' in props:
                # DIV: 1c945518db8e5b03eaeea1
                if _isnumeric(props['isotopes']) and np.size(props['isotopes']) > n:
                    mass_number = np.ravel(props['isotopes'], order='F')[n]
                    # DIV: 7f27295ff297106855a3f0
                    if np.imag(mass_number) == 0:
                        mass_number = np.real(mass_number)
                    if (
                        np.isrealobj(mass_number)
                        and np.isfinite(mass_number)
                        and (mass_number > 0)
                        and (mass_number % 1 == 0)
                    ):
                        source_iso = str(int(mass_number)) + props['symbols'][n]
                elif isinstance(props['isotopes'], list) and len(props['isotopes']) > n:
                    source_iso = props['isotopes'][n]

            # Refuse a missing or malformed source isotope
            # DIV: 213cad5f2278d0b9b01ecc
            if (
                not isinstance(source_iso, str)
                or source_iso == ''
                or re.search('^[1-9][0-9]*' + props['symbols'][n] + r'\Z', source_iso) is None
            ):
                raise ValueError('EPR import without an explicit HFC source isotope is not implemented.')

            # Name the atom and its metadata when spin() has no gamma for the source isotope
            # DIV: 219e371859adb1af41f6a0
            try:
                source_gammas[n] = spin(source_iso)[1]
            except ValueError as exception:
                if str(exception) == source_iso + ' - unknown isotope.':
                    raise ValueError(
                        'invalid HFC source isotope ' + source_iso + ' at atom ' + str(n + 1) + '; '
                        'check props.isotopes and props.symbols atom order.'
                    ) from exception
                if str(exception) == (
                    source_iso + " - confirmed spin or signed magnetogyric ratio unavailable; inspect spin('table')."
                ):
                    raise ValueError(
                        'no spin data for HFC source isotope ' + source_iso + ' at atom ' + str(n + 1) + '; '
                        'check props.isotopes and props.symbols atom order.'
                    ) from exception
                raise

            # Refuse a source isotope whose tensor cannot be rescaled
            if source_gammas[n] == 0:
                raise ValueError('EPR import with a zero-gamma HFC source isotope is not implemented.')
    return source_gammas


def g2spinach(
    props: dict, particles: list, references: np.ndarray | None = None, options: dict | None = None
) -> tuple[dict, dict]:
    """Make Spinach data structures from parsed outputs of electronic
    structure theory packages.

    Parameters
    ----------
    props : dict
        Output of gparse or oparse. EPR import requires props['isotopes']
        for each nonempty HFC: Gaussian mass numbers or ORCA isotope
        strings. HFCs are scaled by target/source gyromagnetic ratio
        before thresholding and purging.
    particles : list of list
        e.g. [['H','1H'],['N','15N'],...] giving the list of elements
        and isotopes to import.
    references : array-like or None
        Absolute shielding values for reference substances.
    options : dict or None
        Options dict with optional fields: min_j, min_hfc, purge, no_xyz.

    Returns
    -------
    sys : dict
        System specification dict.
    inter : dict
        Interaction specification dict.
    """

    # Set default options
    if options is None:
        options = {}
    if references is None:
        references = np.zeros(len(particles))
    references = np.atleast_1d(np.asarray(references, dtype=float))

    # Check consistency
    source_gammas = _grumble(props, particles, references, options)

    # Fundamental constants
    nuclear_magneton = 7.6225932291e6

    # Index the particles to include
    sys: dict = {'isotopes': []}
    index = []
    ref_index = []
    for n in range(len(props['symbols'])):
        for k in range(len(particles)):
            if props['symbols'][n] == particles[k][0]:
                sys['isotopes'].append(particles[k][1])
                index.append(n)
                ref_index.append(k)

    nspins = len(index)

    # Decide whether to include coordinates
    include_xyz = True
    if 'no_xyz' in options and options['no_xyz']:
        include_xyz = False

    inter = {}

    # Process coordinates
    if include_xyz:
        inter['coordinates'] = [props['std_geom'][i, :].tolist() for i in index]

    # Decide which magnetic parameters to return
    # Check if electron is in the particle list
    all_particle_elements = []
    for p in particles:
        all_particle_elements.extend(p)
    epr_mode = 'E' in all_particle_elements

    if epr_mode:
        # EPR parameterization

        # Add the electron as the last spin in the isotope list
        sys['isotopes'].append('E')
        nspins = nspins + 1

        # Electron coordinates should be treated as unknown
        if include_xyz:
            inter['coordinates'].append([])

        # All Zeeman tensors are zero except for the g-tensor of the electron
        inter['zeeman'] = {'matrix': [None] * nspins}
        inter['zeeman']['matrix'][nspins - 1] = props['g_tensor']['matrix']
        print('WARNING: nuclear chemical shifts were set to zero.')
        print('WARNING: offset specification has been ignored.')

        # All couplings are zero except for the hyperfine couplings to the electron
        inter['coupling'] = {'matrix': [[np.zeros((3, 3)) for _ in range(nspins)] for _ in range(nspins)]}
        for n in range(nspins - 1):
            # Scale the entire tensor before thresholding or purging
            # DIV: 7065f17e3e98ccaae1e36a
            source_hfc = props['hfc']['full']['matrix'][index[n]]
            if _isempty(source_hfc):
                source_hfc = np.zeros((0, 0))
            hfc = 1e6 * gauss2mhz(source_hfc / 2)
            if not _isempty(hfc):
                # KEEP: c1e17b4a4214be65f0dba3
                hfc = hfc * (spin(sys['isotopes'][n])[1] / source_gammas[index[n]])
            else:
                hfc = None

            # Preserve the symmetric-pair storage convention
            inter['coupling']['matrix'][n][nspins - 1] = hfc
            inter['coupling']['matrix'][nspins - 1][n] = hfc

        # Remove small hyperfine couplings
        if 'min_hfc' in options:
            for n in range(nspins):
                for k in range(nspins):
                    # DIV: 4f0eb65aad04370246696a
                    coupling = inter['coupling']['matrix'][n][k]
                    if coupling is not None and np.linalg.norm(coupling, 'fro') < options['min_hfc']:
                        inter['coupling']['matrix'][n][k] = None

        # Remove the nuclei that are not coupled to the electron
        if 'purge' in options and options['purge'] == 'on':
            killing_pattern = []
            for n in range(nspins):
                if n == nspins - 1:
                    killing_pattern.append(False)
                else:
                    killing_pattern.append(inter['coupling']['matrix'][n][nspins - 1] is None)

            # Remove killed spins from coupling matrix
            new_coupling = []
            for n in range(nspins):
                if not killing_pattern[n]:
                    row = []
                    for k in range(nspins):
                        if not killing_pattern[k]:
                            row.append(inter['coupling']['matrix'][n][k])
                    new_coupling.append(row)
            inter['coupling']['matrix'] = new_coupling

            # Remove killed spins from Zeeman matrix
            inter['zeeman']['matrix'] = [inter['zeeman']['matrix'][n] for n in range(nspins) if not killing_pattern[n]]

            # Remove killed spins from isotopes
            sys['isotopes'] = [sys['isotopes'][n] for n in range(nspins) if not killing_pattern[n]]

            # Remove killed spins from the coordinate list
            if include_xyz:
                inter['coordinates'] = [inter['coordinates'][n] for n in range(nspins) if not killing_pattern[n]]

    else:
        # NMR parameterization

        # Reference to bare nuclei if the user did not supply any reference values
        if not np.any(references):
            references = np.zeros(len(particles))

        # Absorb Zeeman tensors
        if 'cst' in props:
            inter['zeeman'] = {'matrix': [None] * nspins}
            for n in range(nspins):
                inter['zeeman']['matrix'][n] = -props['cst'][index[n]] + np.eye(3) * references[ref_index[n]]

        # Absorb quadrupolar couplings
        if 'nqi' in props:
            if 'coupling' not in inter:
                inter['coupling'] = {'matrix': [[None] * nspins for _ in range(nspins)]}
            for n in range(nspins):
                mult, gamma, _ = spin(sys['isotopes'][n])
                I = (mult - 1) / 2
                # TODO: 03b5b255b692282e08237a
                if mult > 2 and props['nqi'][index[n]] is not None:
                    inter['coupling']['matrix'][n][n] = props['nqi'][index[n]] / (2 * I * (2 * I - 1))

        # Absorb spin-rotation couplings
        # KEEP: 1f9c0451b218e7326a8069
        if 'srt' in props:
            inter['spinrot'] = {'matrix': [None] * nspins}
            for n in range(nspins):
                inter['spinrot']['matrix'][n] = props['srt'][index[n]]

        # Absorb and prune scalar couplings
        if 'k_couplings' in props:
            # Get conversion prefactor
            prefactor = 1 / (2 * np.pi * nuclear_magneton) ** 2

            # Compute isotope-specific J-couplings
            coupling_scalar = np.zeros((nspins, nspins))
            for n in range(nspins):
                gamma_a = spin(sys['isotopes'][n])[1]
                for m in range(nspins):
                    gamma_b = spin(sys['isotopes'][m])[1]
                    coupling_scalar[n, m] = prefactor * gamma_a * gamma_b * props['k_couplings'][index[n], index[m]] / 2

            # Drop insignificant J-couplings
            if 'min_j' in options:
                coupling_scalar = coupling_scalar * (np.abs(coupling_scalar) > options['min_j'])

            # Convert into a list of lists
            if 'coupling' not in inter:
                inter['coupling'] = {}
            inter['coupling']['scalar'] = coupling_scalar.tolist()

        elif 'j_couplings' in props:
            # Warn the user about isotope scaling
            print('g2spinach: WARNING - J-couplings are isotope-specific, make sure')
            print('g2spinach: your electronic structure theory package had assumed')
            print('g2spinach: correct isotopes; scale by gamma ratio if not.')

            # Absorb J-couplings and drop insignificant ones
            coupling_scalar = props['j_couplings'][np.ix_(index, index)] / 2
            if 'min_j' in options:
                coupling_scalar = coupling_scalar * (np.abs(coupling_scalar) > options['min_j'])

            # Convert into a list of lists
            if 'coupling' not in inter:
                inter['coupling'] = {}
            inter['coupling']['scalar'] = coupling_scalar.tolist()

    return sys, inter


def _isempty(value: object) -> bool:
    """True for an empty per-atom slot: None (an unfilled slot) or zero elements."""
    return value is None or np.size(value) == 0


def _numel(value: object) -> int:
    """Number of elements of props['isotopes'], whichever type it holds."""

    # An unfilled value has no elements
    if value is None:
        return 0

    # A list, a string and a tuple count their own entries, whatever each entry holds
    if isinstance(value, (list, str, tuple)):
        return len(value)

    # An array counts its elements, and a bare scalar or a dict is one element
    return int(np.size(value))


def _isnumeric(value: object) -> bool:
    """True for a numeric array or a bare numeric scalar; a boolean is not numeric."""

    # An array is numeric by its dtype, and np.bool_ is not a np.number
    if isinstance(value, np.ndarray):
        return bool(np.issubdtype(value.dtype, np.number))

    # A bare numeric scalar is numeric, and a bool is not
    return isinstance(value, (int, float, complex, np.number)) and not isinstance(value, bool)
