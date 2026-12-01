"""
A parser for ORCA text output logs, versions 2.6 to 6.1. Reads the
geometry and every magnetic parameter that ORCA prints in the main
output file. Syntax:

    props = oparse(file_name)

Parameters:

    file_name - a character string with the file path

Outputs:

    props['filename']          - log file name
    props['orca_version']      - ORCA version string
    props['symbols']           - atomic symbols, natoms list
    props['atomic_numbers']    - atomic numbers, natoms
    props['std_geom']          - atomic coordinates, natoms x 3, Angstrom
    props['natoms']            - number of atoms
    props['charge']            - total charge
    props['multiplicity']      - spin multiplicity
    props['energy']            - final single point energy, Hartree
    props['dip_moment']        - electric dipole moment, a.u.
    props['mulliken_chg']      - Mulliken atomic charges, natoms
    props['mulliken_spin']     - Mulliken spin populations, natoms
    props['g_tensor']['raw']     - g-matrix as printed by ORCA
    props['g_tensor']['matrix']  - symmetrised g-matrix
    props['g_tensor']['eigvals'] - eigenvalues of the symmetrised g-matrix
    props['g_tensor']['eigvecs'] - eigenvectors of the symmetrised g-matrix
    props['zfs']['matrix']       - zero-field splitting tensor, cm^-1
    props['zfs']['eigvals']      - ZFS tensor eigenvalues, cm^-1
    props['zfs']['eigvecs']      - ZFS tensor eigenvectors
    props['hfc']['full']['matrix']  - hyperfine tensors, Gauss, natoms list
    props['hfc']['full']['eigvals'] - hyperfine eigenvalues, Gauss, natoms list
    props['hfc']['full']['eigvecs'] - hyperfine eigenvectors, natoms list
    props['hfc']['iso']             - isotropic hyperfine couplings, Gauss, NaN if not printed
    props['efg']               - EFG tensors, a.u.^-3, natoms list
    props['nqi']               - quadrupolar tensors, Hz, natoms list
    props['isotopes']          - isotopes used by ORCA, natoms list
    props['cst']               - shielding tensors, ppm, natoms list
    props['j_couplings']       - isotropic J-couplings, Hz, natoms x natoms
    props['chi_temps']         - susceptibility temperatures, K
    props['chi_tensors']       - molar magnetic susceptibility tensors,
                                 cm^3*K/mol, one entry per temperature

Only the fields that ORCA has actually printed are returned; the
caller should test for their presence with the `in` operator.

Note: ORCA prints magnetic parameters only for the nuclei that were
      requested in the input, and labels each of them with the zero
      based index of the atom in the Cartesian coordinate table. All
      per-atom outputs above are therefore indexed by the position of
      the atom in props['std_geom'], and are left as None for atoms
      whose parameters were not printed.

      When a log contains multiple geometries or multiple property
      sections, for example a geometry optimisation or a relaxed
      surface scan, the last one printed is returned.

Translated from oparse.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=oparse.m

"""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np

from spintropy import castep2nqi, eig, mhz2gauss, num2str

# Property sections that list nuclei run past the banners of the
# sub-programs that ORCA calls while filling them in, and end only
# where the next property section or the final report begins
# fmt: off
_PROPERTY_BANNERS = (
    'CARTESIAN COORDINATES', 'ELECTRONIC G-MATRIX', 'ZERO-FIELD-SPLITTING',
    'ELECTRIC AND MAGNETIC HYPERFINE', 'CHEMICAL SHIFTS', 'CHEMICAL SHIELDINGS',
    'MULLIKEN ATOMIC CHARGES', 'LOEWDIN ATOMIC CHARGES', 'ORCA EULER ANGLE PROGRAM',
    'ORCA PROPERTY CALCULATIONS', 'TIMINGS', 'ORCA TERMINATED NORMALLY',
)

# Element symbols in atomic number order, ghost and dummy centres left at zero
_PERIODIC_TABLE = (
    'H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne', 'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 'Ar',
    'K', 'Ca', 'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn', 'Ga', 'Ge', 'As', 'Se', 'Br',
    'Kr', 'Rb', 'Sr', 'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn', 'Sb', 'Te',
    'I', 'Xe', 'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd', 'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm',
    'Yb', 'Lu', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg', 'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn',
    'Fr', 'Ra', 'Ac', 'Th', 'Pa', 'U', 'Np', 'Pu', 'Am', 'Cm', 'Bk', 'Cf', 'Es', 'Fm', 'Md', 'No', 'Lr',
    'Rf', 'Db', 'Sg', 'Bh', 'Hs', 'Mt', 'Ds', 'Rg',
)
# fmt: on

# Floating point literal as ORCA prints it, Fortran exponent markers included
_FLOAT_PATTERN = r'[-+]?\d+\.\d+(?:[eEdD][-+]?\d+)?'

# The longest prefix that sscanf's %f reads as a number
_SCANF_NUMBER_RX = re.compile(
    r'[-+]?(?:nan|inf|0x(?:[0-9a-f]+\.?[0-9a-f]*|\.[0-9a-f]+)(?:p[-+]?\d+)?|(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?)',
    re.IGNORECASE,
)


def oparse(file_name: str) -> dict:
    """Parse an ORCA log and return every magnetic parameter it prints.

    Parameters
    ----------
    file_name : str
        Path to the ORCA text output log.

    Returns
    -------
    props : dict
        Geometry and magnetic parameters, keyed as listed in the module
        docstring. Only the sections ORCA actually printed are present.
    """

    # Check consistency
    _grumble(file_name)

    # Read the file, preserving the leading whitespace
    with open(file_name, 'r') as file_id:
        raw_lines = file_id.read().split('\n')

    # Content matching is done on whitespace-trimmed lines
    log_lines = [line.strip() for line in raw_lines]
    nlines = len(log_lines)
    props: dict = {'filename': file_name}

    # ORCA rules its section banners from the first column, and indents
    # the rulers that separate the per-nucleus blocks inside a section
    ruler_rx = re.compile(r'^[-=]{5,}\s*$')
    ruler_mask = [ruler_rx.match(line) is not None for line in raw_lines]
    banner_idx = [n for n in range(1, nlines - 1) if ruler_mask[n - 1] and ruler_mask[n + 1] and log_lines[n] != '']
    banner_titles = [log_lines[n] for n in banner_idx]

    # Property sections that list nuclei run past the sub-program banners
    prop_idx = [banner_idx[n] for n, title in enumerate(banner_titles) if title.startswith(_PROPERTY_BANNERS)]

    # Read the ORCA version and refuse anything that is not an ORCA log
    version_idx = _find_lines(log_lines, r'^Program Version\s+\d', 0, nlines - 1)
    if not version_idx:
        raise ValueError('this file does not contain an ORCA version banner.')
    props['orca_version'] = _match_once(r'\d+(?:\.\d+)*', log_lines[version_idx[0]])
    version_major = int(_match_once(r'^\d+', props['orca_version']))

    # Select the parser branch: ORCA 6 renamed the hyperfine and EFG
    # blocks from "Raw" to "Total", and the shielding section from
    # CHEMICAL SHIFTS to CHEMICAL SHIELDINGS. The spelling used by the
    # other branch is retained as a fallback, so that patched builds
    # and pre-release versions are still parsed
    if version_major >= 6:
        hfc_hdr = r'^Total HFC matrix'
        hfc_alt = r'^Raw HFC matrix'
        efg_hdr = r'^Total EFG matrix'
        efg_alt = r'^Raw EFG matrix'
        shield_sect = 'CHEMICAL SHIELDINGS'
    else:
        hfc_hdr = r'^Raw HFC matrix'
        hfc_alt = r'^Total HFC matrix'
        efg_hdr = r'^Raw EFG matrix'
        efg_alt = r'^Total EFG matrix'
        shield_sect = 'CHEMICAL SHIFTS'

    # Read the last Cartesian coordinate table in the log
    sect = _find_last(banner_titles, lambda title: title.startswith('CARTESIAN COORDINATES (ANGSTROEM)'))
    if sect is None:
        raise ValueError(
            'no Cartesian coordinate table in the ORCA log; atom-resolved '
            'parsing is impossible, rerun ORCA without the miniprint option.'
        )
    first = banner_idx[sect]
    last = _sect_end(banner_idx, nlines, first)
    symbols: list[str] = []
    std_geom: list[list[float]] = []
    n = first + 2
    while (n <= last) and (log_lines[n] == ''):
        n = n + 1
    atom_rx = re.compile(r'^(\S+)\s+(\S+)\s+(\S+)\s+(\S+)$')
    while n <= last:
        atom_line = atom_rx.match(log_lines[n])
        if (atom_line is None) or np.isnan(_str2double(atom_line.group(2))):
            break
        symbols.append(atom_line.group(1))
        std_geom.append(
            [_str2double(atom_line.group(2)), _str2double(atom_line.group(3)), _str2double(atom_line.group(4))]
        )
        n = n + 1
    props['symbols'] = symbols
    props['std_geom'] = np.array(std_geom, dtype=float).reshape(len(symbols), 3)
    props['natoms'] = len(symbols)
    natoms = props['natoms']
    print('ORCA import: found atomic coordinates.')

    # ORCA decorates ghost, dummy, and capped ECP centres with punctuation
    # that the per-nucleus property headers do not repeat
    bare_symbols = [re.sub(r'[^A-Za-z]', '', symbol) for symbol in symbols]

    # Assign atomic numbers, leaving ghost and dummy centres at zero
    atomic_numbers = np.zeros(natoms, dtype=int)
    for n in range(natoms):
        for element, name in enumerate(_PERIODIC_TABLE):
            if name.lower() == symbols[n].lower():
                atomic_numbers[n] = element + 1
                break
    props['atomic_numbers'] = atomic_numbers

    # Read the charge and the spin multiplicity from the calculation
    # settings block; later parts of the log reprint both quantities in
    # formats that do not always refer to the system as a whole
    charge_idx = _find_lines(log_lines, r'^Total Charge\s+Charge\s+\.+\s+-?\d+$', 0, nlines - 1)
    if charge_idx:
        props['charge'] = _str2double(_match_once(r'-?\d+$', log_lines[charge_idx[-1]]))
    mult_idx = _find_lines(log_lines, r'^Multiplicity\s+Mult\s+\.+\s+-?\d+$', 0, nlines - 1)
    if mult_idx:
        props['multiplicity'] = _str2double(_match_once(r'-?\d+$', log_lines[mult_idx[-1]]))

    # Read the final single point energy
    energy_idx = _find_lines(log_lines, r'^FINAL SINGLE POINT ENERGY', 0, nlines - 1)
    if energy_idx:
        props['energy'] = _str2double(_match_once(_FLOAT_PATTERN, log_lines[energy_idx[-1]]))
        print('ORCA import: found the total energy.')

    # Read the electric dipole moment
    dipole_idx = _find_lines(log_lines, r'^Total Dipole Moment', 0, nlines - 1)
    if dipole_idx:
        numbers = [_str2double(text) for text in re.findall(_FLOAT_PATTERN, log_lines[dipole_idx[-1]])]
        if len(numbers) >= 3:
            props['dip_moment'] = np.array(numbers[-3:], dtype=float)
            print('ORCA import: found electric dipole moment.')

    # Read the last Mulliken population analysis
    sect = _find_last(banner_titles, lambda title: title.startswith('MULLIKEN ATOMIC CHARGES'))
    if sect is not None:
        first = banner_idx[sect]
        last = _sect_end(banner_idx, nlines, first)
        mulliken_chg = np.full(natoms, np.nan)
        spin_pop = np.full(natoms, np.nan)
        mulliken_rx = re.compile(r'^(\d+)\s+\S+\s*:\s*(\S+)\s*(\S*)')
        for n in range(first + 2, last + 1):
            atom_line = mulliken_rx.match(log_lines[n])
            if atom_line is None:
                continue
            atom = int(atom_line.group(1))
            if atom >= natoms:
                continue
            mulliken_chg[atom] = _str2double(atom_line.group(2))
            spin_pop[atom] = _str2double(atom_line.group(3))
        props['mulliken_chg'] = mulliken_chg
        print('ORCA import: found Mulliken population analysis.')

        # Spin populations are only printed for open-shell systems
        if not np.all(np.isnan(spin_pop)):
            props['mulliken_spin'] = spin_pop

    # Read the last electronic g-matrix, avoiding the individual
    # contribution sections that ORCA prints after the total
    sect = _find_last(
        banner_titles,
        lambda title: title in ('ELECTRONIC G-MATRIX', 'ELECTRONIC G-MATRIX FROM EFFECTIVE HAMILTONIAN'),
    )
    if sect is not None:
        first = banner_idx[sect]
        last = _sect_end(banner_idx, nlines, first)
        matrix_idx = _find_lines(log_lines, r'^(?:The\s+)?g-matrix:', first, last)
        if matrix_idx:
            g_matrix, found = _read_tensor(log_lines, matrix_idx[0] + 1, last)
            if found:
                symmetrised = (g_matrix + g_matrix.T) / 2
                eigvals, eigvecs = _eig(symmetrised)
                props['g_tensor'] = {
                    'raw': g_matrix,
                    'matrix': symmetrised,
                    'eigvals': eigvals,
                    'eigvecs': eigvecs,
                }
                print('ORCA import: found the g-tensor.')

    # Read the last zero-field splitting tensor
    sect = _find_last(banner_titles, lambda title: title.startswith('ZERO-FIELD-SPLITTING TENSOR'))
    if sect is not None:
        first = banner_idx[sect]
        last = _sect_end(banner_idx, nlines, first)
        matrix_idx = _find_lines(log_lines, r'^raw-matrix', first, last)
        if matrix_idx:
            zfs_matrix, found = _read_tensor(log_lines, matrix_idx[0] + 1, last)
            if found:
                eigvals, eigvecs = _eig((zfs_matrix + zfs_matrix.T) / 2)
                props['zfs'] = {'matrix': zfs_matrix, 'eigvals': eigvals, 'eigvecs': eigvecs}
                print('ORCA import: found the zero-field splitting tensor.')

    # Read the last hyperfine and electric field gradient section
    sect = _find_last(banner_titles, lambda title: title.startswith('ELECTRIC AND MAGNETIC HYPERFINE STRUCTURE'))
    if sect is not None:
        first = banner_idx[sect]
        last = _sect_end(prop_idx, nlines, first)
        nucleus_idx = _find_lines(log_lines, r'^Nucleus\s+\d+', first, last)
        hfc_found = False
        efg_found = False
        hfc_matrix: list = [None] * natoms
        hfc_eigvals: list = [None] * natoms
        hfc_eigvecs: list = [None] * natoms
        hfc_iso = np.full(natoms, np.nan)
        efg_matrix: list = [None] * natoms
        nqi_matrix: list = [None] * natoms
        isotopes: list = [None] * natoms
        for n in range(len(nucleus_idx)):
            # Each nucleus owns the lines up to the next nucleus header
            block_top = nucleus_idx[n]
            block_bot = nucleus_idx[n + 1] - 1 if n < len(nucleus_idx) - 1 else last

            # ORCA labels the nucleus by its zero-based position in the
            # coordinate table, and only prints the requested ones
            header = re.match(r'^Nucleus\s+(\d+)\s*([A-Za-z]{1,2})', log_lines[block_top])
            if header is None:
                continue
            atom = int(header.group(1))
            if (atom < 0) or (atom >= natoms):
                raise ValueError('ORCA import: nucleus index ' + header.group(1) + ' is outside the coordinate table.')
            if header.group(2).lower() != bare_symbols[atom].lower():
                raise ValueError('ORCA import: element mismatch for atom ' + num2str(atom) + '.')

            # The isotope, the spin, and the quadrupole moment are printed
            # in the two header lines of the nucleus block
            istp = re.search(r'(?:ISTP|Isotope)=\s*(\d+)', log_lines[block_top])
            if istp is not None:
                isotopes[atom] = istp.group(1) + symbols[atom]
            spin_qm = np.nan
            quad_mom = np.nan
            if block_top < block_bot:
                quad_line = re.search(r'I=\s*(\S+)\s+Q=\s*(\S+)\s+barn', log_lines[block_top + 1])
                if quad_line is not None:
                    spin_qm = _str2double(quad_line.group(1))
                    quad_mom = _str2double(quad_line.group(2))

            # Read the hyperfine coupling tensor and convert it to Gauss
            header_idx = _find_lines(log_lines, hfc_hdr, block_top, block_bot)
            if not header_idx:
                header_idx = _find_lines(log_lines, hfc_alt, block_top, block_bot)
            if header_idx:
                tensor, found = _read_tensor(log_lines, header_idx[0] + 1, block_bot)
                if found:
                    tensor = mhz2gauss(tensor)
                    hfc_matrix[atom] = tensor
                    eigvals, eigvecs = _eig(tensor)
                    hfc_eigvals[atom] = eigvals
                    hfc_eigvecs[atom] = eigvecs
                    hfc_iso[atom] = np.trace(tensor) / 3
                    hfc_found = True

            # Read the electric field gradient tensor
            header_idx = _find_lines(log_lines, efg_hdr, block_top, block_bot)
            if not header_idx:
                header_idx = _find_lines(log_lines, efg_alt, block_top, block_bot)
            if header_idx:
                tensor, found = _read_tensor(log_lines, header_idx[0] + 1, block_bot)
                if found:
                    efg_matrix[atom] = tensor
                    efg_found = True

                    # Quadrupolar tensors follow the gparse convention, in
                    # which the spin-dependent denominator is not applied
                    if (spin_qm >= 1) and (not np.isnan(quad_mom)):
                        nqi = castep2nqi(tensor, quad_mom, spin_qm) * 2 * spin_qm * (2 * spin_qm - 1)
                        nqi_matrix[atom] = nqi - np.eye(3) * np.trace(nqi) / 3

        if hfc_found:
            props['hfc'] = {
                'full': {'matrix': hfc_matrix, 'eigvals': hfc_eigvals, 'eigvecs': hfc_eigvecs},
                'iso': hfc_iso,
            }
            print('ORCA import: found hyperfine couplings.')
        if efg_found:
            props['efg'] = efg_matrix
            print('ORCA import: found electric field gradients.')
            if any(tensor is not None for tensor in nqi_matrix):
                props['nqi'] = nqi_matrix
                print('ORCA import: found nuclear quadrupole tensors.')
        if any(isotope is not None for isotope in isotopes):
            props['isotopes'] = isotopes

    # Read the last nuclear shielding section
    sect = _find_last(banner_titles, lambda title: title.startswith(shield_sect))
    if sect is not None:
        first = banner_idx[sect]
        last = _sect_end(prop_idx, nlines, first)
        nucleus_idx = _find_lines(log_lines, r'^Nucleus\s+\d+', first, last)
        cst_matrix: list = [None] * natoms
        cst_found = False
        for n in range(len(nucleus_idx)):
            # Each nucleus owns the lines up to the next nucleus header
            block_top = nucleus_idx[n]
            block_bot = nucleus_idx[n + 1] - 1 if n < len(nucleus_idx) - 1 else last

            # ORCA labels the nucleus by its zero-based position in the
            # coordinate table, and only prints the requested ones
            header = re.match(r'^Nucleus\s+(\d+)\s*([A-Za-z]{1,2})', log_lines[block_top])
            if header is None:
                continue
            atom = int(header.group(1))
            if (atom < 0) or (atom >= natoms):
                raise ValueError('ORCA import: nucleus index ' + header.group(1) + ' is outside the coordinate table.')
            if header.group(2).lower() != bare_symbols[atom].lower():
                raise ValueError('ORCA import: element mismatch for atom ' + num2str(atom) + '.')

            # Read the total shielding tensor
            header_idx = _find_lines(log_lines, r'^Total shielding tensor', block_top, block_bot)
            if header_idx:
                tensor, found = _read_tensor(log_lines, header_idx[0] + 1, block_bot)
                if found:
                    cst_matrix[atom] = tensor
                    cst_found = True

        if cst_found:
            props['cst'] = cst_matrix
            print('ORCA import: found nuclear shielding tensors.')

    # Read the last spin-spin coupling section, the banner of which
    # ORCA centres on the page rather than ruling from the first column
    sect_idx = _find_lines(log_lines, r'^NMR SPIN-SPIN COUPLING CONSTANTS', 0, nlines - 1)
    if sect_idx:
        first = sect_idx[-1]
        last = _sect_end(prop_idx, nlines, first)
        pair_idx = _find_lines(log_lines, r'^NUCLEUS A =', first, last)
        j_couplings = np.zeros((natoms, natoms))
        j_found = False
        for n in range(len(pair_idx)):
            # Each nuclear pair owns the lines up to the next pair header
            block_top = pair_idx[n]
            block_bot = pair_idx[n + 1] - 1 if n < len(pair_idx) - 1 else last

            # Both nuclei are labelled by their zero-based coordinate index
            header = re.match(r'^NUCLEUS A =\s*\S+\s+(\d+)\s+NUCLEUS B =\s*\S+\s+(\d+)', log_lines[block_top])
            if header is None:
                continue
            atom_a = int(header.group(1))
            atom_b = int(header.group(2))
            if (atom_a >= natoms) or (atom_b >= natoms):
                raise ValueError('ORCA import: coupled nucleus index is outside the coordinate table.')

            # The isotropic coupling is one third of the tensor trace
            header_idx = _find_lines(log_lines, r'^Total spin-spin coupling tensor', block_top, block_bot)
            if header_idx:
                tensor, found = _read_tensor(log_lines, header_idx[0] + 1, block_bot)
                if found:
                    j_couplings[atom_a, atom_b] = np.trace(tensor) / 3
                    j_couplings[atom_b, atom_a] = np.trace(tensor) / 3
                    j_found = True

        if j_found:
            props['j_couplings'] = j_couplings
            print('ORCA import: found J-couplings.')

    # Read the last molar magnetic susceptibility section, the banner
    # of which ORCA also centres on the page
    sect_idx = _find_lines(log_lines, r'^TEMPERATURE DEPENDENT MOLAR MAGNETIC SUSCEPTIBILITY', 0, nlines - 1)
    if sect_idx:
        first = sect_idx[-1]
        last = _sect_end(prop_idx, nlines, first)
        temp_idx = _find_lines(log_lines, r'^TEMPERATURE/K:', first, last)
        chi_temps = np.zeros(len(temp_idx))
        chi_tensors: list = [None] * len(temp_idx)
        for n in range(len(temp_idx)):
            chi_temps[n] = _str2double(_match_once(_FLOAT_PATTERN, log_lines[temp_idx[n]]))
            chi_tensors[n], found = _read_tensor(log_lines, temp_idx[n] + 1, last)
            if not found:
                raise ValueError('ORCA import: malformed magnetic susceptibility tensor.')
        if temp_idx:
            props['chi_temps'] = chi_temps
            props['chi_tensors'] = chi_tensors
            print('ORCA import: found magnetic susceptibility tensors.')

    return props


def _find_lines(log_lines: list[str], pattern: str, first: int, last: int) -> list[int]:
    """Indices of the lines in the specified inclusive range that match a pattern.

    Parameters
    ----------
    log_lines : list of str
        Whitespace-trimmed log lines.

    pattern : str
        Regular expression to search each line for.

    first, last : int
        Inclusive zero-based bounds of the search range.

    Returns
    -------
    idx : list of int
        Zero-based indices of the matching lines, in order.
    """

    # An empty range matches nothing
    if first > last:
        return []

    # Search every line of the range
    line_rx = re.compile(pattern)
    return [n for n in range(first, last + 1) if line_rx.search(log_lines[n]) is not None]


def _sect_end(banner_idx: list[int], nlines: int, first: int) -> int:
    """Last line of the section that starts at the given line.

    Parameters
    ----------
    banner_idx : list of int
        Zero-based indices of the banners that terminate a section.

    nlines : int
        Number of lines in the log.

    first : int
        Zero-based index of the line the section starts at.

    Returns
    -------
    last : int
        Zero-based index of the line just above the next banner, or of
        the last line of the log when no banner follows.
    """

    # The section ends just above the next banner in the supplied index
    next_banner = [n for n in banner_idx if n > first]
    return next_banner[0] - 1 if next_banner else nlines - 1


def _read_tensor(log_lines: list[str], first: int, last: int) -> tuple[np.ndarray, bool]:
    """First 3x3 matrix printed within the specified range of lines.

    The matrix is located as three consecutive lines that contain nothing
    but three numbers each; ORCA inserts rulers, blank lines, and comments
    between a block header and its matrix in a version-dependent way.

    Parameters
    ----------
    log_lines : list of str
        Whitespace-trimmed log lines.

    first, last : int
        Inclusive zero-based bounds of the search range.

    Returns
    -------
    tensor : ndarray, shape (3, 3)
        The matrix that was read, all zeros when none was found.

    found : bool
        True when three consecutive numeric rows were read.
    """

    # Accumulate consecutive three-number rows, resetting on any other line
    tensor = np.zeros((3, 3))
    nrows = 0
    for n in range(first, min(last, first + 15) + 1):
        numbers = _scan_row(log_lines[n])
        if numbers is not None:
            tensor[nrows, :] = numbers
            nrows = nrows + 1
            if nrows == 3:
                return tensor, True
        elif nrows > 0:
            nrows = 0

    # Nothing was found, and the partial rows are discarded
    return np.zeros((3, 3)), False


def _scan_row(line: str) -> list[float] | None:
    """Three numbers occupying the whole of a line, or None.

    The row must hold exactly three numbers and the scan must consume the
    entire line, so a row of four numbers and a row of three numbers
    followed by a word are both rejected. A number ends at the first
    character that cannot extend it, so ``1.0-2.0 3`` is three numbers, and
    NaN and Inf are numbers.

    Parameters
    ----------
    line : str
        One whitespace-trimmed log line.

    Returns
    -------
    numbers : list of float or None
        The three numbers, or None when the line is not a matrix row.
    """

    # Read numbers until the line ends or stops being one
    numbers: list[float] = []
    position = len(line) - len(line.lstrip())
    while position < len(line):
        number = _SCANF_NUMBER_RX.match(line, position)
        if number is None:
            return None
        text = number.group(0)
        numbers.append(float.fromhex(text) if 'x' in text.lower() else float(text))
        position = number.end()
        position = position + len(line[position:]) - len(line[position:].lstrip())

    # The whole line was read, and it must have held exactly three numbers
    return numbers if len(numbers) == 3 else None


def _eig(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues and eigenvectors, by the symmetric solver when the matrix is exactly symmetric.

    Parameters
    ----------
    matrix : ndarray, shape (3, 3)
        The matrix to diagonalise.

    Returns
    -------
    eigvals : ndarray
        Eigenvalues, ascending for a symmetric input.

    eigvecs : ndarray
        Eigenvectors as columns.
    """

    # A matrix holding NaN or Inf is answered with NaN throughout
    if not np.all(np.isfinite(matrix)):
        return np.full(matrix.shape[0], np.nan), np.full(matrix.shape, np.nan)

    # Symmetry is tested exactly, and a symmetric matrix takes the symmetric branch
    # DIV: 7e35a5cb1e2eb27ce41e00
    if np.array_equal(matrix, matrix.T):
        return np.linalg.eigh(matrix)

    return eig(matrix)


def _str2double(text: str) -> float:
    """MATLAB str2double for one token, NaN when the token is not a number.

    Parameters
    ----------
    text : str
        The token to convert.

    Returns
    -------
    value : float
        The number, or NaN when the token does not parse.
    """

    # Fortran exponent markers are accepted, as the source patterns admit them
    try:
        return float(text.replace('D', 'E').replace('d', 'e'))
    except ValueError:
        return float('nan')


def _match_once(pattern: str, text: str) -> str:
    """First match of a pattern in a string, empty when there is none.

    Parameters
    ----------
    pattern : str
        Regular expression to search for.

    text : str
        The string to search.

    Returns
    -------
    match : str
        The matched substring, or an empty string.
    """

    # regexp(...,'match','once') returns the first match or nothing
    hit = re.search(pattern, text)
    return hit.group(0) if hit is not None else ''


def _find_last(items: list[str], predicate: Callable[[str], bool]) -> int | None:
    """Index of the last item satisfying a predicate, or None.

    Parameters
    ----------
    items : list of str
        The banner titles to test.

    predicate : callable
        Test applied to each title.

    Returns
    -------
    index : int or None
        Index of the last satisfying item, or None when there is none.
    """

    # find(...,1,'last') scans from the end
    for n in range(len(items) - 1, -1, -1):
        if predicate(items[n]):
            return n

    return None


def _grumble(file_name: str) -> None:
    """Consistency enforcement for oparse.

    Parameters
    ----------
    file_name : str
        Must be a character string.
    """

    # file_name must be a character string
    if not isinstance(file_name, str):
        raise ValueError('file_name must be a character string.')
