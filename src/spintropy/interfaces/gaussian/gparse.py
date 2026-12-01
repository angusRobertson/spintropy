"""
A parser for Gaussian (03, 09, 16) calculation logs. Extracts
all potentially useful information. Syntax:

    props = gparse(filename, options)

Parameters:

    filename  - a character strong with a file name

    options   - symmetrisation of the interaction tensors. By default
                all tensors are symmetrised. The symmetrisation may be
                turned off by adding the following strings to the
                options list:

                      'g_nosymm', 'cst_nosymm', 'hfc_nosymm'

Outputs:

   props['inp_geom']               - input geometry (Angstrom)
   props['std_geom']               - standard geometry (Angstrom)
   props['natoms']                 - number of atoms
   props['method']                 - energy method
   props['energy']                 - SCF energy (Hartree)
   props['hfc']['iso']             - isotropic hyperfines (Gauss)
   props['hfc']['full']['eigvals'] - HFC eigenvalues (Gauss)
   props['hfc']['full']['eigvecs'] - HFC eigenvectors
   props['hfc']['full']['matrix']  - HFC tensors (Gauss)
   props['g_tensor']['eigvecs']    - g-tensor eigenvectors
   props['g_tensor']['eigvals']    - g-tensor eigenvalues
   props['g_tensor']['matrix']     - g-tensor
   props['cst']                    - absolute shielding tensors
   props['k_couplings']            - isotropic K-couplings (Hz)
   props['j_couplings']            - isotropic J-couplings (Hz)
   props['srt']                    - spin-rotation tensors (Hz)
   props['nqi']                    - nuclear quadrupolar tensors (Hz)
   props['chi']                    - susceptibility tensor
   props['gibbs']                  - Gibbs free energy (Hartree)
   props['symbols']                - atomic symbols; 'Bq' for ghost atoms, 'X'
                                     for dummy atoms, 'TV' for translation
                                     vectors
   props['isotopes']               - mass numbers of the isotopes for which
                                     hyperfine couplings are reported
   props['mass_numbers']           - mass numbers of the isotopes used by
                                     Gaussian for atomic masses
   props['atom_masses']            - atomic masses used by Gaussian (atomic
                                     mass units)
   props['nuc_spins']              - spin quantum numbers of the mass isotopes
   props['nuc_qmom']               - quadrupole moments of the mass isotopes
                                     (fm^2)
   props['nuc_mmom']               - magnetic moments of the mass isotopes
                                     (nuclear magnetons)
   props['atomic_numbers']         - atomic numbers
   props['charge']                 - overall charge
   props['el_dip_std']             - electric dipole moment, Debye
   props['multiplicity']           - overall multiplicity
   props['filename']               - log file name
   props['error']                  - true if the calculation contains an error
                                     of any type

Notes: the following keywords must be added to the route section of
       the Gaussian input file to produce a useful log:

         #p nmr=(giao,spinspin,susceptibility)
            output=pickett pop=minimal IOp(6/82=1)

       Gaussian divides its isotropic Fermi contact couplings by
       2S=multiplicity-1, but prints the anisotropic spin dipole
       couplings without that normalisation; the two blocks therefore
       disagree by 2S for anything above a doublet. This is corrected
       here, and the hyperfine tensors returned are the ones that
       enter the spin Hamiltonian as S*A*I, in agreement with oparse.m

       Gaussian prints the spin-rotation and quadrupole tensors of the
       output=pickett block in the principal axis frame of the inertia
       tensor, not in the standard orientation used for everything
       else. They are rotated here into the standard orientation using
       a rotation fitted between the principal axis coordinates that
       Gaussian prints before them and the current orientation. The
       rotation matrix Gaussian prints is not used because it is an
       identity matrix in some logs where the principal axis
       coordinates are visibly permuted.

       When the calculation is run with NoSymm, Gaussian does not
       reorient the molecule and prints no standard orientation; the
       input orientation is then returned as the standard one because
       all tensors refer to it.

       In multi-job (Link1) logs, the last occurrence of each quantity
       is returned. A warning is printed when the number of atoms
       changes between jobs.

       Parsed g-tensors, shielding tensors, and hyperfine couplings
       are checked against the principal g-shifts, isotropic
       shieldings, and unit conversions that Gaussian prints alongside
       them; a disagreement is an error.

Translated from gparse.m

MATLAB implementation author(s):

    gareth.charnock@oerc.ox.ac.uk
    jennifer.handsel@stx.ox.ac.uk
    janm@umbc.edu
    luke.ward@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=gparse.m

"""

from __future__ import annotations


import re
import os
import warnings
import numpy as np

from spintropy import cgsppm2ang, eig


def _fortran_float(s: str) -> float:
    """Convert a string to float, handling Fortran 'D' exponent notation.

    Gaussian log files sometimes use Fortran-style double-precision
    notation where the exponent marker is 'D' or 'd' instead of 'E'
    or 'e' (e.g. ``1.234D+05`` instead of ``1.234E+05``).

    Parameters
    ----------
    s : str
        String representation of a floating-point number, possibly
        containing Fortran 'D'/'d' exponent markers.

    Returns
    -------
    float
        The parsed floating-point value.
    """
    return float(
        s.replace('D+', 'E+')
        .replace('D-', 'E-')
        .replace('d+', 'e+')
        .replace('d-', 'e-')
        .replace('D', 'E')
        .replace('d', 'e')
    )


# Regex pattern that matches floating-point numbers including Fortran
# 'D'/'d' exponent notation (e.g. 1.234D+05, -0.567d-03).
_FORTRAN_FLOAT_RE = r'[-+]?\d*\.?\d+(?:[DEde][-+]?\d+)?'


# One field of sscanf(...,'%f'), which _sscanf_floats reproduces: a signed decimal with an
# optional 'E' exponent, or NaN or Inf. A Fortran 'D' exponent is refused, as sscanf refuses it
_SSCANF_FLOAT_RE = re.compile(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[Ee][-+]?\d+)?|[-+]?(?:[Nn][Aa][Nn]|[Ii][Nn][Ff])')


# The SCF Done line: the method inside E(...), then the energy, with digits on
# either side of the point and an exponent marked by E, e, D or d
_SCF_DONE_RE = re.compile(r'E\((\S+)\)\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[DEde][-+]?\d+)?)')


# One row of the Isotropic Fermi Contact Couplings table. The closing
# bracket is optional because Gaussian forgets it for Ab(123).
_HFC_ISO_ROW_RE = re.compile(r'^(\d+)\s+[A-Za-z]+\((\d+)\)?\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)$')


def _sscanf_floats(text: str) -> list[float]:
    """MATLAB ``sscanf(text,'%f')``: read numbers from the start of the string.

    Whitespace between fields is skipped; scanning stops at the first field
    that is not a number, and everything after it is discarded. This is not
    the same as scanning the whole line for numbers, and the difference is
    load-bearing: it is what terminates the coordinate and coupling walks.

    Parameters
    ----------
    text : str
        The string to scan.

    Returns
    -------
    values : list of float
        The leading run of numeric fields, empty if the first field is not one.
    """
    values: list[float] = []
    pos = 0
    while pos < len(text):
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text):
            break
        match = _SSCANF_FLOAT_RE.match(text, pos)
        if match is None:
            break
        values.append(float(match.group(0)))
        pos = match.end()
    return values


def _str2double(s: str) -> float:
    """MATLAB ``str2double``: the numeric value of the string, NaN if it is not one.

    Parameters
    ----------
    s : str
        The string to convert.

    Returns
    -------
    float
        The value, or NaN when the string does not name a number.
    """
    try:
        return _fortran_float(s)
    except ValueError:
        return float('nan')


def _scatter_by_atom(target: np.ndarray, atom_index: list[int], values: list[float]) -> np.ndarray:
    """Assign values at printed 1-based atom numbers, growing the array with zeros.

    An out-of-range atom number extends the array and fills the gap with
    zeros.

    Parameters
    ----------
    target : np.ndarray
        The array being filled, possibly shorter than the largest atom number.
    atom_index : list of int
        Atom numbers exactly as Gaussian printed them, 1-based.
    values : list of float
        One value per entry of atom_index.

    Returns
    -------
    np.ndarray
        The array, grown with zeros if it had to be, with the values in place.
    """
    if not atom_index:
        return target
    needed = max(atom_index)
    if target.size < needed:
        target = np.concatenate([target, np.zeros(needed - target.size)])
    target[np.asarray(atom_index, dtype=int) - 1] = values
    return target


# Periodic table of element symbols, including translation vectors,
# dummies, and ghosts
# fmt: off
_PERIODIC_TABLE = [
    'TV', 'X', 'Bq',
    'H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne',
    'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 'Ar',
    'K', 'Ca', 'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
    'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr',
    'Rb', 'Sr', 'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd',
    'In', 'Sn', 'Sb', 'Te', 'I', 'Xe',
    'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd', 'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy',
    'Ho', 'Er', 'Tm', 'Yb', 'Lu',
    'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg',
    'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn',
    'Fr', 'Ra', 'Ac', 'Th', 'Pa', 'U', 'Np', 'Pu', 'Am', 'Cm', 'Bk', 'Cf',
    'Es', 'Fm', 'Md', 'No', 'Lr',
    'Rf', 'Db', 'Sg', 'Bh', 'Hs', 'Mt', 'Ds', 'Rg'
]
# fmt: on


def _grumble(filename: str, options: list) -> None:
    """Consistency enforcement."""
    if not isinstance(filename, str) or not filename:
        raise ValueError('filename must be a non-empty character string.')
    if not os.path.isfile(filename):
        raise ValueError('the file specified was not found.')
    if not isinstance(options, list) or not all(isinstance(o, str) for o in options):
        raise ValueError('options must be a list of character strings.')
    valid_options = {'hfc_nosymm', 'g_nosymm', 'cst_nosymm'}
    if not all(o in valid_options for o in options):
        raise ValueError('invalid option specification.')


def gparse(filename: str, options: list | None = None) -> dict:
    """Parse a Gaussian (03/09/16) calculation log.

    Parameters
    ----------
    filename : str
        Path to the Gaussian log file.
    options : list or None
        List of option strings controlling symmetrization:
        'g_nosymm', 'cst_nosymm', 'hfc_nosymm'.

    Returns
    -------
    props : dict
        Parsed properties dictionary with fields as documented
        in the module docstring.
    """

    # Default options
    if options is None:
        options = []

    # Check consistency
    _grumble(filename, options)

    # Read the file, with leading and trailing whitespace stripped from every line
    with open(filename, 'r') as f:
        g03_output = [line.strip() for line in f.readlines()]

    # Locate the route echo lines that start each job and warn about jobs without #p option
    route_lines = [False] * len(g03_output)
    for n in range(1, len(g03_output)):
        current_line = g03_output[n]
        previous_line = g03_output[n - 1]
        route_lines[n] = (
            bool(current_line)
            and current_line[0] == '#'
            and bool(previous_line)
            and all(character == '-' for character in previous_line)
        )
        if route_lines[n] and current_line[:2].lower() != '#p':
            warnings.warn(
                'Gaussian import: detailed printing (#p) is off, some blocks may be missing from this log.',
                stacklevel=2,
            )

    # Set the default flags
    props: dict = {'error': 0, 'complete': 0}

    # Tracking variables
    atoms: list[list[float]] = []
    atomic_numbers: list[int] = []
    atom_index: list[int] = []
    natoms = 0
    charge_read = False
    new_job = False

    # Parse the file
    for n in range(len(g03_output)):
        # Note the start of each job
        current_line = g03_output[n]
        if route_lines[n]:
            new_job = True
            charge_read = False

        # Read the charge and multiplicity of the whole system, printed first in each job
        if current_line[:8] == 'Charge =' and (not charge_read):
            tokens = re.search(r'Charge =\s*(-?\d+)\s+Multiplicity =\s*(-?\d+)', current_line)
            if tokens is None:
                raise ValueError(f'gparse: cannot read the charge and multiplicity from: {current_line!r}')
            props['charge'] = float(tokens.group(1))
            props['multiplicity'] = float(tokens.group(2))
            charge_read = True
            print('Gaussian import: found charge and multiplicity.')

        # Read the input or standard orientation and atomic numbers
        if current_line in ('Input orientation:', 'Z-Matrix orientation:', 'Standard orientation:'):
            if new_job:
                atoms = []
                atomic_numbers = []
                new_job = False
            k = n + 5
            m = 0
            S = _sscanf_floats(g03_output[k])
            while len(S) >= 4:
                if m == len(atoms):
                    atoms.append([0.0, 0.0, 0.0])
                    atomic_numbers.append(0)
                atoms[m] = S[-3:]
                atomic_numbers[m] = int(S[1])
                m = m + 1
                k = k + 1
                S = _sscanf_floats(g03_output[k])
            if ('natoms' in props) and (props['natoms'] != m):
                warnings.warn(
                    'Gaussian import: atom count changed between jobs, tensors may refer to different molecules.',
                    stacklevel=2,
                )
            natoms = m
            props['natoms'] = natoms
            if current_line != 'Standard orientation:':
                props['inp_geom'] = np.array(atoms, dtype=float).reshape(-1, 3)
                print('Gaussian import: found input orientation.')
            else:
                props['std_geom'] = np.array(atoms, dtype=float).reshape(-1, 3)
                print('Gaussian import: found standard orientation.')

        # Read the SCF energy
        if len(current_line) > 10 and current_line[:9] == 'SCF Done:':
            match = _SCF_DONE_RE.search(current_line)
            if match:
                props['method'] = match.group(1)
                props['energy'] = _fortran_float(match.group(2))
                print('Gaussian import: found SCF energy.')

        # Read the total electron spin
        # Use a format-aware parser to avoid picking up the '2' from '<S**2>'
        if len(current_line) > 4 and current_line[:4] == '<Sx>':
            spin_match = re.match(
                r'<Sx>=\s*([-+]?\d*\.?\d+)\s+'
                r'<Sy>=\s*([-+]?\d*\.?\d+)\s+'
                r'<Sz>=\s*([-+]?\d*\.?\d+)\s+'
                r'<S\*\*2>=\s*([-+]?\d*\.?\d+)\s+'
                r'S=\s*([-+]?\d*\.?\d+)',
                current_line,
            )
            if spin_match:
                sx_val = _fortran_float(spin_match.group(1))
                sy_val = _fortran_float(spin_match.group(2))
                sz_val = _fortran_float(spin_match.group(3))
                s_sq_val = _fortran_float(spin_match.group(4))
                props['spin'] = np.array([sx_val, sy_val, sz_val])
                props['s_sq'] = s_sq_val
                print('Gaussian import: found total electron spin.')

        # Read the isotope table
        if current_line == 'Isotopes and Nuclear Properties:':
            props['mass_numbers'] = np.zeros(0)
            props['atom_masses'] = np.zeros(0)
            props['nuc_spins'] = np.zeros(0)
            props['nuc_qmom'] = np.zeros(0)
            props['nuc_mmom'] = np.zeros(0)
            k = n + 1
            while g03_output[k][:4] != 'Atom':
                k = k + 1
            while True:
                table_line = g03_output[k]
                k = k + 1
                if not table_line:
                    continue
                table_values = _sscanf_floats(re.sub(r'^[A-Za-z]+=?', '', table_line))
                if (table_line[:4] != 'Atom') and (len(table_values) != len(atom_index)):
                    table_values = [float('nan')] * len(atom_index)
                label_match = re.match(r'^[A-Za-z]+', table_line)
                label = label_match.group(0) if label_match else ''
                if label == 'Atom':
                    atom_index = [int(value) for value in table_values]
                elif label == 'IAtWgt':
                    props['mass_numbers'] = _scatter_by_atom(props['mass_numbers'], atom_index, table_values)
                elif label == 'AtmWgt':
                    props['atom_masses'] = _scatter_by_atom(props['atom_masses'], atom_index, table_values)
                elif label == 'NucSpn':
                    props['nuc_spins'] = _scatter_by_atom(
                        props['nuc_spins'], atom_index, [value / 2 for value in table_values]
                    )
                elif label == 'NQMom':
                    props['nuc_qmom'] = _scatter_by_atom(props['nuc_qmom'], atom_index, table_values)
                elif label == 'NMagM':
                    props['nuc_mmom'] = _scatter_by_atom(props['nuc_mmom'], atom_index, table_values)
                elif label in ('AtZEff', 'AtZNuc'):
                    pass
                else:
                    break
            print('Gaussian import: found isotope table.')

        # Read isotropic hyperfine couplings and check the unit columns
        if current_line == 'Isotropic Fermi Contact Couplings':
            props['hfc'] = props.get('hfc', {})
            props['hfc']['iso'] = np.zeros(natoms)
            props['isotopes'] = np.zeros(natoms)
            k = n + 2
            while True:
                row_match = _HFC_ISO_ROW_RE.match(g03_output[k])
                if row_match is None:
                    break
                tokens = [_str2double(field) for field in row_match.groups()]
                k = k + 1
                if abs(tokens[3] - 2.802495 * tokens[4]) > (1e-3 * abs(tokens[3]) + 1e-3):
                    raise ValueError('Gaussian import: hyperfine coupling unit columns disagree.')
                props['isotopes'][int(tokens[0]) - 1] = int(tokens[1])
                props['hfc']['iso'][int(tokens[0]) - 1] = tokens[4]
            print('Gaussian import: found isotropic hyperfine couplings.')
            print('Gaussian import: found isotope numbers.')

        # Read, renormalise, and symmetrize anisotropic hyperfine couplings
        if current_line == 'Anisotropic Spin Dipole Couplings in Principal Axis System' and 'multiplicity' not in props:
            raise ValueError(
                'Gaussian import: hyperfine normalisation needs the multiplicity, which this log does not print.'
            )
        elif (
            current_line == 'Anisotropic Spin Dipole Couplings in Principal Axis System' and props['multiplicity'] == 1
        ):
            props.pop('hfc', None)
            warnings.warn('Gaussian import: hyperfine couplings of a closed-shell system ignored.', stacklevel=2)
        elif current_line == 'Anisotropic Spin Dipole Couplings in Principal Axis System':
            props['hfc'] = props.get('hfc', {})
            props['hfc']['full'] = {'eigvals': [None] * natoms, 'eigvecs': [None] * natoms, 'matrix': [None] * natoms}
            k = n + 1
            while g03_output[k][:3] != 'Baa':
                k = k + 1
            while g03_output[k][:3] == 'Baa':
                baa = _sscanf_floats(re.sub(r'^.*B[abc][abc]', '', g03_output[k]))
                bbb = _sscanf_floats(re.sub(r'^.*B[abc][abc]', '', g03_output[k + 1]))
                bcc = _sscanf_floats(re.sub(r'^.*B[abc][abc]', '', g03_output[k + 2]))
                atom_num = int(_sscanf_floats(g03_output[k + 1])[0])
                mhz = np.array([baa[1], bbb[1], bcc[1]])
                gauss = np.array([baa[2], bbb[2], bcc[2]])
                if np.any(np.abs(mhz - 2.802495 * gauss) > (1e-2 * np.abs(mhz) + 1e-2)):
                    raise ValueError('Gaussian import: hyperfine coupling unit columns disagree.')

                # Renormalise the dipolar part and add the isotropic part in the
                # laboratory basis, where it stays exactly isotropic even though
                # Gaussian's four-decimal eigenvectors are not exactly orthonormal
                dip_part = gauss / (props['multiplicity'] - 1)
                iso_val = props['hfc']['iso'][atom_num - 1]
                eigvecs = np.column_stack([baa[4:7], bbb[4:7], bcc[4:7]])
                matrix = eigvecs @ np.diag(dip_part) @ eigvecs.T + iso_val * np.eye(3)
                if 'hfc_nosymm' not in options:
                    matrix = (matrix + matrix.T) / 2
                props['hfc']['full']['eigvals'][atom_num - 1] = dip_part + iso_val
                props['hfc']['full']['eigvecs'][atom_num - 1] = eigvecs
                props['hfc']['full']['matrix'][atom_num - 1] = matrix
                k = k + 3
                while not g03_output[k]:
                    k = k + 1
            print('Gaussian import: found anisotropic hyperfine couplings.')

        # Read the g-tensor and check it against the printed g-shifts
        if current_line in ('g tensor [g = g_e + g_RMC + g_DC + g_OZ/SOC]:', 'g tensor (ppm):'):
            print('Gaussian import: found g-tensor.')
            g = np.zeros((3, 3))
            for k in range(1, 4):
                g[k - 1, :] = _sscanf_floats(re.sub(r'[A-Za-z]+=', ' ', g03_output[n + k].replace('D', 'E')))
            if g03_output[n + 4] == 'g shifts relative to the free electron (ppm):':
                g_shifts = np.array(_sscanf_floats(re.sub(r'[a-z]+=', ' ', g03_output[n + 5])))
                if (
                    np.max(np.abs(np.sort(np.linalg.eigvalsh((g + g.T) / 2)) - np.sort(2.0023193043 + 1e-6 * g_shifts)))
                    > 1e-6
                ):
                    raise ValueError('Gaussian import: parsed g-tensor disagrees with the printed g-shifts.')
            if 'g_nosymm' not in options:
                g = (g + g.T) / 2
                print('Gaussian import: g-tensor symmetrized.')
            else:
                print('Gaussian import: g-tensor not symmetrized.')
            if np.array_equal(g, g.T):
                D, V = np.linalg.eigh(g)
            else:
                D, V = eig(g)
            props['g_tensor'] = {'eigvecs': V, 'eigvals': D, 'matrix': g}

        # Read chemical shielding tensors and check them against the printed isotropic values
        if current_line in (
            'SCF GIAO Magnetic shielding tensor (ppm):',
            'MP2 GIAO Magnetic shielding tensor (ppm):',
            'Magnetic shielding (ppm):',
        ):
            print('Gaussian import: found chemical shielding tensors.')
            cst: list = [None] * natoms
            k = n + 1
            while re.match(r'^\d+\s+\S+\s+Isotropic =', g03_output[k]):
                atom_num = int(_sscanf_floats(g03_output[k])[0])
                cst[atom_num - 1] = np.zeros((3, 3))
                for m in range(1, 4):
                    row = re.sub(r'\*+', ' NaN ', re.sub(r'[A-Za-z]+=', ' ', g03_output[k + m]))
                    cst[atom_num - 1][m - 1, :] = _sscanf_floats(row)
                iso_value = _sscanf_floats(re.sub(r'\*+', ' NaN ', re.sub(r'^.*Isotropic =', '', g03_output[k])))
                if abs(np.trace(cst[atom_num - 1]) / 3 - iso_value[0]) > 1e-3:
                    raise ValueError(
                        'Gaussian import: parsed shielding tensor disagrees with the printed isotropic value.'
                    )
                k = k + 5 + 4 * (g03_output[k + 5] == 'Eigenvectors:')
            if 'cst_nosymm' not in options:
                print('Gaussian import: shielding tensors symmetrized.')
                for k in range(natoms):
                    if cst[k] is not None:
                        cst[k] = (cst[k] + cst[k].T) / 2
            else:
                print('Gaussian import: shielding tensors not symmetrized.')
            props['cst'] = cst

        # Read reduced K-couplings or isotope-specific J-couplings using the printed atom indices
        if current_line in (
            'Total nuclear spin-spin coupling K (Hz):',
            'Total nuclear spin-spin coupling J (Hz):',
        ):
            couplings = _read_coupling_block(g03_output, n, natoms)
            if 'K (Hz)' in current_line:
                props['k_couplings'] = couplings
                print('Gaussian import: found isotropic K-couplings.')
            else:
                props['j_couplings'] = couplings
                print('Gaussian import: found isotropic J-couplings.')

        # Fit the rotation from the inertial frame into the current orientation using the printed coordinates
        if current_line == 'Principal axis orientation:':
            k = n + 5
            abc_geom_rows: list[list[float]] = []
            S = _sscanf_floats(g03_output[k])
            while len(S) >= 4:
                abc_geom_rows.append(S[-3:])
                k = k + 1
                S = _sscanf_floats(g03_output[k])
            abc_geom = np.array(abc_geom_rows, dtype=float).reshape(-1, 3)
            cur_geom = np.array(atoms, dtype=float).reshape(-1, 3)
            if abc_geom.shape[0] != cur_geom.shape[0]:
                cur_geom = cur_geom[np.array(atomic_numbers, dtype=int) > 0, :]
            cur_geom = cur_geom - cur_geom.mean(axis=0)
            abc_geom = abc_geom - abc_geom.mean(axis=0)
            U, _, Vh = np.linalg.svd(abc_geom.T @ cur_geom)
            V = Vh.T
            abc_rot = V @ np.diag([1.0, 1.0, np.linalg.det(V @ U.T)]) @ U.T
            if np.linalg.norm(cur_geom - abc_geom @ abc_rot.T, 'fro') > (1e-3 * np.linalg.norm(cur_geom, 'fro') + 1e-3):
                raise ValueError('Gaussian import: inertial frame coordinates do not match the molecule.')
            print('Gaussian import: found the inertial frame orientation.')

        # Read spin-rotation or quadrupole tensors and rotate them into the standard orientation
        if current_line in (
            'nuclear spin - molecular rotation tensor [C] (MHz):',
            'Nuclear quadrupole coupling constants [Chi] (MHz):',
        ):
            tensors: list = [None] * natoms
            k = n + 1
            while re.match(r'^\d+\s+[A-Za-z]', g03_output[k]):
                atom_num = int(_sscanf_floats(g03_output[k])[0])
                T = np.zeros((3, 3))
                for m in range(3):
                    T[m, :] = _sscanf_floats(re.sub(r'[a-c]{2}=', ' ', g03_output[k + m + 1]))
                tensors[atom_num - 1] = 1e6 * abc_rot @ T @ abc_rot.T
                k = k + 4
            if '[C]' in current_line:
                props['srt'] = tensors
                print('Gaussian import: found nuclear spin-rotation tensors.')
            else:
                for k in range(natoms):
                    if tensors[k] is not None:
                        tensors[k] = tensors[k] - np.eye(3) * np.trace(tensors[k]) / 3
                props['nqi'] = tensors
                print('Gaussian import: found nuclear quadrupole tensors.')

        # Read the magnetic susceptibility tensor (GIAO or CSGT)
        if current_line in (
            'Magnetic susceptibility tensor (cgs-ppm):',
            'Magnetic susceptibility (cgs-ppm):',
        ):
            k = n + int(current_line == 'Magnetic susceptibility (cgs-ppm):')
            chi = np.zeros((3, 3))
            for m in range(3):
                chi[m, :] = _sscanf_floats(re.sub(r'[A-Za-z]+=', ' ', g03_output[k + m + 1]))
            props['chi'] = cgsppm2ang(chi)
            props['chi'] = (props['chi'] + props['chi'].T) / 2
            print('Gaussian import: found and symmetrised magnetic susceptibility tensor.')

        # Read Gibbs free energy
        if current_line[:43] == 'Sum of electronic and thermal Free Energies':
            eq_pos = current_line.find('=')
            if eq_pos < 0:
                raise ValueError(f'gparse: no "=" in the Gibbs free energy line: {current_line!r}')
            props['gibbs'] = _sscanf_floats(current_line[eq_pos + 1 :])[0]
            print('Gaussian import: found Gibbs free energy.')

        # Read electric dipole moment
        if current_line == 'Dipole moment (field-independent basis, Debye):':
            dip_values = re.findall(_FORTRAN_FLOAT_RE, g03_output[n + 1])
            dip_values = [_fortran_float(v) for v in dip_values]
            props['el_dip_std'] = np.array(dip_values[:3])
            print('Gaussian import: found electric dipole moment.')

        # Check for error flags
        if current_line[:17] == 'Error termination' or current_line[:16] == 'Erroneous write.':
            props['error'] = 1
            warnings.warn('Gaussian import: error message detected.')

        # Check for incomplete calculations
        if current_line[:18] == 'Normal termination':
            props['complete'] = 1
        if current_line[:24] == 'Entering Gaussian System':
            props['complete'] = 0

    # Warn about incomplete logs
    if (not props['error']) and (not props['complete']):
        warnings.warn('Gaussian import: incomplete log detected.', stacklevel=2)

    # Use the input orientation when Gaussian did not reorient the molecule
    if ('std_geom' not in props) and ('inp_geom' in props):
        props['std_geom'] = props['inp_geom'].copy()
        print('Gaussian import: no standard orientation found, using the input orientation.')

    # Assign atomic symbols, including translation vectors, dummies, and ghosts
    if atomic_numbers:
        props['symbols'] = [_PERIODIC_TABLE[z + 2] for z in atomic_numbers]
        props['atomic_numbers'] = np.array(atomic_numbers, dtype=int)

    # Assign source information
    props['filename'] = filename

    return props


def _read_coupling_block(g03_output: list, n: int, natoms: int) -> np.ndarray:
    """Read a coupling matrix, using the column indices Gaussian prints above each block.

    A line carrying a Fortran 'D' exponent is a data row and is scattered at
    the printed row and column indices; a line without one is the column-index
    header of the next block; the first line yielding no numbers ends the walk.

    Parameters
    ----------
    g03_output : list
        List of stripped lines from the Gaussian log.
    n : int
        Line index of the coupling header.
    natoms : int
        Number of atoms.

    Returns
    -------
    couplings : np.ndarray
        Symmetric natoms x natoms coupling matrix, with the diagonal doubled
        because Gaussian prints the lower triangle including it.
    """
    couplings = np.zeros((natoms, natoms))
    columns: list[float] = []
    k = n + 1
    while True:
        block_line = g03_output[k]
        k = k + 1
        block_values = _sscanf_floats(block_line.replace('D', 'E'))
        if not block_values:
            break
        if 'D' in block_line:
            cols = [int(c) - 1 for c in columns[: len(block_values) - 1]]
            couplings[int(block_values[0]) - 1, cols] = block_values[1:]
        else:
            columns = block_values
    return couplings + couplings.T
