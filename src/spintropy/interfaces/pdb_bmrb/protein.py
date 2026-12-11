"""
Protein data import function. Parses PDB and BMRB data, runs
a J-coupling guess, a CSA guess and outputs Spinach data structures.
Syntax:

    sys, inter, aux = protein(pdb_file, bmrb_file, options)

Parameters:

    pdb_file          - string containing the name of the PDB file

    bmrb_file         - string containing the name of the BMRB file

    options['select'] - 'backbone' imports protein backbone up to
                        CB and HB, 'backbone-minimal' only imports
                        the backbone, 'backbone-hsqc' is the same
                        as backbone, but with GLN and ASN side chain
                        amide groups included, 'all' imports every-
                        thing that is assigned in BMRB. If a list of
                        numbers is supplied, atoms with those serial
                        numbers in the PDB file are imported; every
                        number must be present in the file, atoms of
                        unsupported types (oxygen, sulphur, OH pro-
                        tons) are dropped with a warning, and those
                        without a BMRB assignment are kept or dele-
                        ted according to options['noshift'].

    options['pdb_mol'] - the number of molecule if there are multiple
                         molecules in the pdb file

    options['noshift'] - 'keep' places unassigned atoms between -1 and
                         0 ppm, 'delete' removes them from the system

    options['deuterate'] - a list of strings, replaces protons with the
                           specified PDB identifiers with deuterons;
                           'non-Me' deuterates everything except methyl
                           groups

    options['nh_csa']    - peptide bond CSAs differ across literature,
                           the following options are available:

             'bax' for H:[6.00 0.00 -6.00], N:[-108.0 62.0 46.0] ppm
             'tcb' for H:[7.00 0.00 -7.00], N:[-125.0 45.0 80.0] ppm
             'pol' for H:[6.66 0.66 -7.33], N:[ -92.4 34.7 57.7] ppm

                           the default is 'tcb' without csa_file. When
                           explicitly set with csa_file, guessed amide
                           N/H tensors override imported anisotropy,
                           with a warning.

    options['csa_file']  - character string naming a canonical AFNMR CSA
                           table in ppm: five # comment lines, followed
                           by four-line blocks (serial name resname
                           resnum, then three rows of three numbers).
                           Tensors must be finite and traceless within
                           four-decimal rounding. Full non-symmetric
                           Gaussian printed rows are kept as supplied,
                           without transposition or symmetrisation.
                           Every retained atom must match its PDB serial
                           and labels; unretained table atoms are
                           allowed. BMRB isotropic shifts are unchanged;
                           CSA guessing is disabled unless nh_csa is
                           explicitly specified.

Outputs:

    sys['isotopes']          - list of isotope strings

    sys['labels']            - list of strings containing standard
                               IUPAC protein atom labels

    inter['coordinates']     - list of 3-element numpy arrays, Angstrom

    inter['zeeman']['iso']   - list of isotropic chemical shifts, ppm

    inter['zeeman']['matrix'] - list of 3x3 matrices, ppm (CSAs)

    inter['coupling']['scalar'] - n_spins x n_spins list of scalar
                                  couplings, all in Hz

    aux['pdb_aa_num']        - pdb amino acid number for each spin

    aux['pdb_aa_typ']        - pdb amino acid type for each spin

Translated from protein.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    zenawi.welderufael@soton.ac.uk
    andras_boeszoermenyi@hms.harvard.edu
    matt.walker@soton.ac.uk
    mariagrazia.concilio@sjtu.edu.cn

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=protein.m

"""

from __future__ import annotations

import math
import os
import re
import sys as _sys
import warnings

import numpy as np

from spintropy import guess_csa_pro, guess_j_pro, mlinspace, num2str, read_bmrb, read_pdb_pro, spin as spin_func

# The characters strtrim removes from the ends of the table and of each of its lines
# KEEP: c13434cedbf8e4ab3e791f
_TRIMMED_CHARS = (
    '\t\n\v\f\r\x1c\x1d\x1e\x1f '
    '\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2008\u2009\u200a'
    '\u2028\u2029\u205f\u3000'
)

# The line ends splitlines breaks the table at
# KEEP: 57cb6736b89ce14b15e9dd
_LINE_END_RX = re.compile(r'\r\n|[\n\r]')

# The characters strsplit breaks a line at, a run of them counting once
# KEEP: 6ed7053fd4dd39d6fe0e43
_FIELD_GAP_RX = re.compile(r'[\t\n\v\f\r \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+')

# The decimal and the hexadecimal spellings of a real number that str2double reads
# DIV: f2da11c60539505a704ca0
_DECIMAL_RX = re.compile(r'[-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?')
_HEXADECIMAL_RX = re.compile(r'([-+]?0[xX](?:[0-9a-fA-F]+\.?[0-9a-fA-F]*|\.[0-9a-fA-F]+))(?:[pP]([-+]?)([0-9]*))?')


def protein(pdb_file: str, bmrb_file: str, options: dict | None = None) -> tuple[dict, dict, dict]:
    """Protein data import from PDB and BMRB files."""

    # Set defaults
    if options is None:
        options = {'select': 'all', 'pdb_mol': 1, 'noshift': 'keep', 'deuterate': []}

    # Work on a copy so that the caller's options are never written to
    options = dict(options)
    if 'deuterate' not in options:
        options['deuterate'] = []

    # A single serial number or a tuple of them becomes a numeric array
    select = options.get('select')
    if isinstance(select, (int, float, np.number, tuple)) and not isinstance(select, (bool, np.bool_)):
        options['select'] = np.atleast_1d(select)

    # Check consistency
    _grumble(pdb_file, bmrb_file, options)

    # Parse the PDB file
    pdb_aa_num, pdb_aa_typ, pdb_atom_id, pdb_coords, pdb_ser = read_pdb_pro(pdb_file, options['pdb_mol'])

    # Refuse serial numbers absent from the PDB model
    if isinstance(options['select'], (list, np.ndarray)):
        missing_ser = sorted(set(int(s) for s in np.ravel(options['select'], order='F')) - set(pdb_ser))
        if missing_ser:
            raise ValueError('PDB serial numbers not found in the model: ' + num2str(missing_ser))

    # Parse the BMRB file
    bmrb_aa_num, bmrb_aa_typ, bmrb_atom_id, bmrb_chemsh = read_bmrb(bmrb_file)

    # Remove oxygens, sulphurs and terminal atoms
    kill_atoms = {
        'O',
        'OE',
        'OE1',
        'OE2',
        'OD1',
        'OD2',
        'OG',
        'OG1',
        'HG1',
        'OG2',
        'OH',
        'HH',
        'SD',
        'SG',
        'OXT',
        "O'",
        "O''",
    }
    kill_mask = [atom_id in kill_atoms for atom_id in pdb_atom_id]

    # Apply kill mask
    pdb_aa_num = np.array([v for v, k in zip(pdb_aa_num, kill_mask) if not k])
    pdb_aa_typ = [v for v, k in zip(pdb_aa_typ, kill_mask) if not k]
    pdb_atom_id = [v for v, k in zip(pdb_atom_id, kill_mask) if not k]
    pdb_coords = [v for v, k in zip(pdb_coords, kill_mask) if not k]
    pdb_ser = [v for v, k in zip(pdb_ser, kill_mask) if not k]
    print('WARNING: oxygen, sulphur, and OH protons will not appear in the simulation.')

    # Warn about selected atoms of unsupported types
    if isinstance(options['select'], (list, np.ndarray)):
        killed_ser = sorted(set(int(s) for s in np.ravel(options['select'], order='F')) - set(pdb_ser))
        if killed_ser:
            print('WARNING: serial numbers refer to unsupported atom types, dropped: ' + num2str(killed_ser))

    # Match chemical shifts
    n_atoms = len(pdb_atom_id)
    pdb_chemsh = [None] * n_atoms
    print()
    print('############# CHEMICAL SHIFT IMPORT SUMMARY ###############')

    for n in range(n_atoms):
        # Pull the current amino acid from BMRB
        select_mask = [aa == pdb_aa_num[n] for aa in bmrb_aa_num]
        bmrb_atoms = [bmrb_atom_id[s] for s, m in enumerate(select_mask) if m]
        bmrb_shifts = [bmrb_chemsh[s] for s, m in enumerate(select_mask) if m]
        bmrb_types = [bmrb_aa_typ[s] for s, m in enumerate(select_mask) if m]

        # Make sure amino acid types match
        if bmrb_types and not all(t == pdb_aa_typ[n] for t in bmrb_types):
            print(f'Amino acid residue {num2str(n + 1)}')
            print(f'PDB file says  {pdb_aa_typ[n]}')
            print('BMRB file says:')
            print(bmrb_types)
            raise ValueError('Amino acid type mismatch between PDB and BMRB files.')

        # Ugly heuristics (sorry!) to match PDB and BMRB data
        if pdb_atom_id[n] in bmrb_atoms:
            # If the atom is found, just import the shift
            idx = bmrb_atoms.index(pdb_atom_id[n])
            pdb_chemsh[n] = bmrb_shifts[idx]
            label = f'{pdb_aa_typ[n]}({num2str(pdb_aa_num[n])})-{pdb_atom_id[n]}:'
            print(f'Imported chemical shift for {label:<15s}{pdb_chemsh[n]:>6.3f} ppm')

        elif pdb_atom_id[n] == 'N' and pdb_aa_num[n] == 1:
            # Ignore the N-terminal amino group nitrogen
            print(f'WARNING: N-terminal NH2 group of {pdb_aa_typ[n]}({num2str(pdb_aa_num[n])}) ignored.')

        elif pdb_atom_id[n] in {'HG'} and pdb_aa_typ[n] in {'SER'}:
            # Ignore OH protons in serine
            print(f'WARNING: OH group of {pdb_aa_typ[n]}({num2str(pdb_aa_num[n])}) ignored.')

        elif pdb_atom_id[n] in {'HG1'} and pdb_aa_typ[n] in {'THR'}:
            # Ignore OH protons in threonine
            print(f'WARNING: OH group of {pdb_aa_typ[n]}({num2str(pdb_aa_num[n])}) ignored.')

        elif (
            pdb_atom_id[n] in {'HB3'}
            and 'HB2' in bmrb_atoms
            and pdb_aa_typ[n] in {'MET', 'GLU', 'GLN', 'LYS', 'LEU', 'SER', 'HIS', 'ARG'}
        ):
            # Use the shift reported for one methyl group proton for all three
            idx = bmrb_atoms.index('HB2')
            pdb_chemsh[n] = bmrb_shifts[idx]
            label = f'{pdb_aa_typ[n]}({num2str(pdb_aa_num[n])})-{pdb_atom_id[n]}:'
            print(f'WARNING: replicated chemical shift for {label:<15s}{pdb_chemsh[n]:>6.3f} ppm')

        elif pdb_atom_id[n] in {'HB1', 'HB2', 'HB3'} and 'HB' in bmrb_atoms and pdb_aa_typ[n] in {'ALA'}:
            # Use the shift reported for one methyl group proton for all three
            idx = bmrb_atoms.index('HB')
            pdb_chemsh[n] = bmrb_shifts[idx]
            label = f'{pdb_aa_typ[n]}({num2str(pdb_aa_num[n])})-{pdb_atom_id[n]}:'
            print(f'WARNING: replicated chemical shift for {label:<15s}{pdb_chemsh[n]:>6.3f} ppm')

        elif (
            pdb_atom_id[n] in {'HG21', 'HG22', 'HG23', 'HG1', 'HG3'}
            and 'HG2' in bmrb_atoms
            and pdb_aa_typ[n] in {'ILE', 'THR', 'VAL', 'GLU', 'LYS', 'PRO', 'GLN', 'ARG'}
        ):
            # Use the shift reported for one methyl group proton for all three
            idx = bmrb_atoms.index('HG2')
            pdb_chemsh[n] = bmrb_shifts[idx]
            label = f'{pdb_aa_typ[n]}({num2str(pdb_aa_num[n])})-{pdb_atom_id[n]}:'
            print(f'WARNING: replicated chemical shift for {label:<15s}{pdb_chemsh[n]:>6.3f} ppm')

        elif (
            pdb_atom_id[n] in {'HG11', 'HG12', 'HG13', 'HG2', 'HG3'}
            and 'HG1' in bmrb_atoms
            and pdb_aa_typ[n] in {'VAL'}
        ):
            # Use the shift reported for one methyl group proton for all three
            idx = bmrb_atoms.index('HG1')
            pdb_chemsh[n] = bmrb_shifts[idx]
            label = f'{pdb_aa_typ[n]}({num2str(pdb_aa_num[n])})-{pdb_atom_id[n]}:'
            print(f'WARNING: replicated chemical shift for {label:<15s}{pdb_chemsh[n]:>6.3f} ppm')

        elif pdb_atom_id[n] in {'HG13'} and 'HG12' in bmrb_atoms and pdb_aa_typ[n] in {'ILE'}:
            # Use the shift reported for one methyl group proton for all three
            idx = bmrb_atoms.index('HG12')
            pdb_chemsh[n] = bmrb_shifts[idx]
            label = f'{pdb_aa_typ[n]}({num2str(pdb_aa_num[n])})-{pdb_atom_id[n]}:'
            print(f'WARNING: replicated chemical shift for {label:<15s}{pdb_chemsh[n]:>6.3f} ppm')

        elif (
            pdb_atom_id[n] in {'HD11', 'HD12', 'HD13', 'HD2', 'HD3'}
            and 'HD1' in bmrb_atoms
            and pdb_aa_typ[n] in {'ILE', 'LEU'}
        ):
            # Use the shift reported for one methyl group proton for all three
            idx = bmrb_atoms.index('HD1')
            pdb_chemsh[n] = bmrb_shifts[idx]
            label = f'{pdb_aa_typ[n]}({num2str(pdb_aa_num[n])})-{pdb_atom_id[n]}:'
            print(f'WARNING: replicated chemical shift for {label:<15s}{pdb_chemsh[n]:>6.3f} ppm')

        elif (
            pdb_atom_id[n] in {'HD21', 'HD22', 'HD23', 'HD1', 'HD3'}
            and 'HD2' in bmrb_atoms
            and pdb_aa_typ[n] in {'LYS', 'LEU', 'PRO', 'ARG'}
        ):
            # Use the shift reported for one methyl group proton for all three
            idx = bmrb_atoms.index('HD2')
            pdb_chemsh[n] = bmrb_shifts[idx]
            label = f'{pdb_aa_typ[n]}({num2str(pdb_aa_num[n])})-{pdb_atom_id[n]}:'
            print(f'WARNING: replicated chemical shift for {label:<15s}{pdb_chemsh[n]:>6.3f} ppm')

        elif pdb_atom_id[n] in {'HE3'} and 'HE2' in bmrb_atoms and pdb_aa_typ[n] in {'LYS'}:
            # Use the shift reported for one methyl group proton for all three
            idx = bmrb_atoms.index('HE2')
            pdb_chemsh[n] = bmrb_shifts[idx]
            label = f'{pdb_aa_typ[n]}({num2str(pdb_aa_num[n])})-{pdb_atom_id[n]}:'
            print(f'WARNING: replicated chemical shift for {label:<15s}{pdb_chemsh[n]:>6.3f} ppm')

        elif pdb_atom_id[n] in {'HE1', 'HE2', 'HE3'} and 'HE' in bmrb_atoms and pdb_aa_typ[n] in {'MET'}:
            # Use the shift reported for one methyl group proton for all three
            idx = bmrb_atoms.index('HE')
            pdb_chemsh[n] = bmrb_shifts[idx]
            label = f'{pdb_aa_typ[n]}({num2str(pdb_aa_num[n])})-{pdb_atom_id[n]}:'
            print(f'WARNING: replicated chemical shift for {label:<15s}{pdb_chemsh[n]:>6.3f} ppm')

        elif pdb_atom_id[n] in {'CD2'} and 'CD1' in bmrb_atoms and pdb_aa_typ[n] in {'PHE', 'TYR'}:
            # Use the shift reported for one symmetric aromatic ring position for the other
            idx = bmrb_atoms.index('CD1')
            pdb_chemsh[n] = bmrb_shifts[idx]
            label = f'{pdb_aa_typ[n]}({num2str(pdb_aa_num[n])})-{pdb_atom_id[n]}:'
            print(f'WARNING: replicated chemical shift for {label:<15s}{pdb_chemsh[n]:>6.3f} ppm')

        elif pdb_atom_id[n] in {'CE2'} and 'CE1' in bmrb_atoms and pdb_aa_typ[n] in {'PHE', 'TYR'}:
            # Use the shift reported for one symmetric aromatic ring position for the other
            idx = bmrb_atoms.index('CE1')
            pdb_chemsh[n] = bmrb_shifts[idx]
            label = f'{pdb_aa_typ[n]}({num2str(pdb_aa_num[n])})-{pdb_atom_id[n]}:'
            print(f'WARNING: replicated chemical shift for {label:<15s}{pdb_chemsh[n]:>6.3f} ppm')

        elif pdb_atom_id[n] in {'HD2'} and 'HD1' in bmrb_atoms and pdb_aa_typ[n] in {'PHE', 'TYR'}:
            # Use the shift reported for one symmetric aromatic ring position for the other
            idx = bmrb_atoms.index('HD1')
            pdb_chemsh[n] = bmrb_shifts[idx]
            label = f'{pdb_aa_typ[n]}({num2str(pdb_aa_num[n])})-{pdb_atom_id[n]}:'
            print(f'WARNING: replicated chemical shift for {label:<15s}{pdb_chemsh[n]:>6.3f} ppm')

        elif pdb_atom_id[n] in {'HE2'} and 'HE1' in bmrb_atoms and pdb_aa_typ[n] in {'PHE', 'TYR'}:
            # Use the shift reported for one symmetric aromatic ring position for the other
            idx = bmrb_atoms.index('HE1')
            pdb_chemsh[n] = bmrb_shifts[idx]
            label = f'{pdb_aa_typ[n]}({num2str(pdb_aa_num[n])})-{pdb_atom_id[n]}:'
            print(f'WARNING: replicated chemical shift for {label:<15s}{pdb_chemsh[n]:>6.3f} ppm')

        elif pdb_atom_id[n] in {'HH'} and pdb_aa_typ[n] in {'TYR'}:
            # Ignore OH protons of tyrosines
            print(f'WARNING: OH group of {pdb_aa_typ[n]}({num2str(pdb_aa_num[n])}) ignored.')

        elif pdb_atom_id[n] in {'HD1'} and pdb_aa_typ[n] in {'HIS'}:
            # Ignore ring NH protons of histidines
            print(f'WARNING: ring NH group of {pdb_aa_typ[n]}({num2str(pdb_aa_num[n])}) ignored.')

        elif pdb_atom_id[n] in {'NZ', 'HZ1', 'HZ2', 'HZ3'} and pdb_aa_typ[n] in {'LYS'}:
            # Ignore side chain amino protons of lysines
            print(f'WARNING: side chain NH3+ group of {pdb_aa_typ[n]}({num2str(pdb_aa_num[n])}) ignored.')

        elif pdb_atom_id[n] in {'NE', 'CZ', 'NH1', 'NH2', 'HE', 'HH11', 'HH12', 'HH21', 'HH22'} and pdb_aa_typ[n] in {
            'ARG'
        }:
            # Ignore side chain amino protons of arginines
            print(f'WARNING: side chain nitrogen block of {pdb_aa_typ[n]}({num2str(pdb_aa_num[n])}) ignored.')

    # Estimate J-couplings
    scalar_couplings = guess_j_pro(pdb_aa_num, pdb_aa_typ, pdb_atom_id, pdb_coords)

    # Estimate chemical shielding anisotropies only when requested
    if 'csa_file' not in options:
        csas = guess_csa_pro(pdb_aa_num, pdb_atom_id, pdb_coords, options)
    else:
        csas = [None] * n_atoms

    # Assign isotopes and labels
    isotopes = [None] * n_atoms
    for n in range(n_atoms):
        # Determine isotope from first character
        first_char = pdb_atom_id[n][0]
        if first_char == 'H':
            isotopes[n] = '1H'
        elif first_char == 'C':
            isotopes[n] = '13C'
        elif first_char == 'N':
            isotopes[n] = '15N'
        else:
            raise ValueError('unknown atom type.')

    # Process atom selection specification
    if isinstance(options['select'], (list, np.ndarray)):
        # Import atoms with user-specified PDB serial numbers
        selected_ser = set(int(s) for s in np.ravel(options['select'], order='F'))
        subset = [ser in selected_ser for ser in pdb_ser]

    elif options['select'] == 'backbone':
        # Import backbone up to CB and HB
        backbone_atoms = {'H', 'N', 'C', 'CA', 'HA', 'HA2', 'HA3', 'CB', 'HB', 'HB1', 'HB2', 'HB3'}
        subset = [atom_id in backbone_atoms for atom_id in pdb_atom_id]

    elif options['select'] == 'backbone-minimal':
        # Import minimal backbone
        minimal_atoms = {'H', 'N', 'C', 'CA', 'HA', 'HA2', 'HA3'}
        subset = [atom_id in minimal_atoms for atom_id in pdb_atom_id]

    elif options['select'] == 'backbone-hsqc':
        # Import backbone up to CB and HB and ASN/GLN amide groups
        hsqc_atoms = {
            'H',
            'N',
            'C',
            'CA',
            'HA',
            'HA2',
            'HA3',
            'NE2',
            'HE21',
            'HE22',
            'CD',
            'CG',
            'ND2',
            'HD21',
            'HD22',
            'CB',
            'HB',
            'HB1',
            'HB2',
            'HB3',
        }
        subset = [atom_id in hsqc_atoms for atom_id in pdb_atom_id]

    elif options['select'] == 'all':
        # Import everything
        subset = [True] * n_atoms

    else:
        # Complain and bomb out
        raise ValueError('incorrect subset selection specification.')

    # Find missing chemical shifts
    missing_shifts = [n for n in range(n_atoms) if pdb_chemsh[n] is None]
    print()
    print('############# SUMMARY OF MISSING ASSIGNMENTS ###############', file=_sys.stderr)

    # Process unassigned chemical shifts
    if options['noshift'] == 'keep':
        # Put unassigned spins between -1.0 and 0.0 ppm
        if len(missing_shifts) > 0:
            erzatz_shifts = mlinspace(-1, 0, len(missing_shifts))
        else:
            erzatz_shifts = []
        for n_idx in range(len(missing_shifts)):
            s = missing_shifts[n_idx]
            print(
                f'Missing assignment of {pdb_aa_typ[s]}'
                f'({num2str(pdb_aa_num[s])})-{pdb_atom_id[s]}'
                f': the spin is placed at {num2str(erzatz_shifts[n_idx])} ppm.',
                file=_sys.stderr,
            )
            pdb_chemsh[s] = erzatz_shifts[n_idx]

    elif options['noshift'] == 'delete':
        # Delete unassigned spins
        for s in missing_shifts:
            print(
                f'Missing assignment of {pdb_aa_typ[s]}'
                f'({num2str(pdb_aa_num[s])})-{pdb_atom_id[s]}'
                f': the atom will not appear in the simulation.',
                file=_sys.stderr,
            )
        subset = [subset[n] and (pdb_chemsh[n] is not None) for n in range(n_atoms)]

    else:
        # Complain and bomb out
        raise ValueError('incorrect value of options.noshift parameter.')

    # Import CSA tensors for retained atoms without changing isotropic shifts
    if 'csa_file' in options:
        # Check the canonical five-line header and four-line block layout
        csa_lines = _read_csa_lines(options['csa_file'])
        if (
            (len(csa_lines) < 9)
            or (not all(line.startswith('#') for line in csa_lines[:5]))
            or ((len(csa_lines) - 5) % 4 != 0)
        ):
            raise ValueError('CSA file must have five # comment lines and four-line atom blocks.')

        # Allocate identifiers and full Gaussian-row tensors
        nblocks = (len(csa_lines) - 5) // 4
        csa_ser = [0.0] * nblocks
        csa_num = [0.0] * nblocks
        csa_id = [''] * nblocks
        csa_typ = [''] * nblocks
        csa_mat = [np.zeros((3, 3)) for _ in range(nblocks)]
        for n in range(nblocks):
            # Read the serial number and original PDB labels
            tokens = _split_fields(csa_lines[4 * n + 5])
            if len(tokens) != 4:
                raise ValueError('CSA atom header must contain serial name resname resnum.')
            csa_ser[n] = _str2double(tokens[0])
            csa_num[n] = _str2double(tokens[3])
            csa_id[n] = tokens[1]
            csa_typ[n] = tokens[2]
            if (
                (not np.isfinite(csa_ser[n]))
                or (csa_ser[n] <= 0)
                or (csa_ser[n] % 1 != 0)
                or (not np.isfinite(csa_num[n]))
                or (csa_num[n] % 1 != 0)
            ):
                raise ValueError('CSA atom serial and residue numbers must be finite integers, with positive serials.')

            # Read three complete finite rows without transposition
            for k in range(3):
                tokens = _split_fields(csa_lines[4 * n + 6 + k])
                values = [_str2double(token) for token in tokens]
                if (len(values) != 3) or (not all(np.isfinite(value) for value in values)):
                    raise ValueError('CSA tensor rows must contain three finite real numbers.')
                csa_mat[n][k, :] = values

            # Allow only the trace residual from four-decimal rounding
            if abs(np.trace(csa_mat[n])) > 1.5e-4 + 3 * np.spacing(np.max(np.abs(np.diag(csa_mat[n])))):
                raise ValueError('CSA tensors must be traceless within four-decimal rounding.')

        # Reject ambiguous serial numbers rather than merging atoms
        if len(set(csa_ser)) != nblocks:
            raise ValueError('CSA file contains duplicate atom serial numbers.')
        retained = [n for n in range(n_atoms) if subset[n]]
        if len(set(pdb_ser[n] for n in retained)) != len(retained):
            raise ValueError('Retained PDB atoms have ambiguous duplicate serial numbers.')

        # Match serials and labels after selection and missing-shift deletion
        for n in retained:
            atoms = [block for block in range(nblocks) if csa_ser[block] == pdb_ser[n]]
            if not atoms:
                raise ValueError('CSA tensor missing for retained PDB atom ' + num2str(pdb_ser[n]) + '.')
            atom = atoms[0]
            if (csa_num[atom] != pdb_aa_num[n]) or (csa_id[atom] != pdb_atom_id[n]) or (csa_typ[atom] != pdb_aa_typ[n]):
                raise ValueError('CSA labels do not match PDB atom ' + num2str(pdb_ser[n]) + '.')
            csas[n] = csa_mat[atom]

        # Override only amide N/H tensors that the existing estimator supplies
        if 'nh_csa' in options:
            # DIV: 96a68ff9ceee0cb16fd409
            warnings.warn(
                "options['nh_csa'] overrides imported amide N/H anisotropy; isotropic shifts are unchanged.",
                stacklevel=2,
            )
            guessed_csa = guess_csa_pro(pdb_aa_num, pdb_atom_id, pdb_coords, options)
            for n in range(n_atoms):
                if (pdb_atom_id[n] in {'N', 'H'}) and (guessed_csa[n] is not None):
                    csas[n] = guessed_csa[n]

    # Deuterate specified protons
    if options['deuterate']:
        # Get the gamma ratio
        _, gamma_2h, _ = spin_func('2H')
        _, gamma_1h, _ = spin_func('1H')
        gamma_ratio = gamma_2h / gamma_1h

        # Deuteration by PDB ID list
        if isinstance(options['deuterate'], list):
            # Convert specified protons into deuterons
            for n in range(n_atoms):
                if isotopes[n] == '1H' and pdb_atom_id[n] in options['deuterate']:
                    # Assign the isotope
                    isotopes[n] = '2H'

                    # Scale the J-couplings
                    for k in range(n_atoms):
                        if scalar_couplings[k][n] is not None:
                            scalar_couplings[k][n] *= gamma_ratio
                        if scalar_couplings[n][k] is not None:
                            scalar_couplings[n][k] *= gamma_ratio

                    # Inform the user
                    label = f'{pdb_aa_typ[n]}({num2str(pdb_aa_num[n])})-{pdb_atom_id[n]}:'
                    print(f'Proton {label:<15s} replaced by deuterium. Shifts kept, J-couplings scaled down.')

                    # Update the label
                    pdb_atom_id[n] = 'D' + pdb_atom_id[n][1:]

        # Non-methyl deuteration option
        elif isinstance(options['deuterate'], str) and options['deuterate'] == 'non-Me':
            # Convert non-methyl protons into deuterons
            for n in range(n_atoms):
                # Find methyl protons
                this_be_methyl_proton = (
                    (pdb_aa_typ[n] == 'ALA' and pdb_atom_id[n] in {'HB1', 'HB2', 'HB3'})
                    or (pdb_aa_typ[n] == 'ILE' and pdb_atom_id[n] in {'HD11', 'HD12', 'HD13', 'HG21', 'HG22', 'HG23'})
                    or (pdb_aa_typ[n] == 'LEU' and pdb_atom_id[n] in {'HD11', 'HD12', 'HD13', 'HD21', 'HD22', 'HD23'})
                    or (pdb_aa_typ[n] == 'MET' and pdb_atom_id[n] in {'HE1', 'HE2', 'HE3'})
                    or (pdb_aa_typ[n] == 'THR' and pdb_atom_id[n] in {'HG21', 'HG22', 'HG23'})
                    or (pdb_aa_typ[n] == 'VAL' and pdb_atom_id[n] in {'HG11', 'HG12', 'HG13', 'HG21', 'HG22', 'HG23'})
                )

                # Deuterate all other protons
                if pdb_atom_id[n][0] == 'H' and not this_be_methyl_proton:
                    # Assign the isotope
                    isotopes[n] = '2H'

                    # Scale the J-couplings
                    for k in range(n_atoms):
                        if scalar_couplings[k][n] is not None:
                            scalar_couplings[k][n] *= gamma_ratio
                        if scalar_couplings[n][k] is not None:
                            scalar_couplings[n][k] *= gamma_ratio

                    # Inform the user
                    label = f'{pdb_aa_typ[n]}({num2str(pdb_aa_num[n])})-{pdb_atom_id[n]}:'
                    print(f'Proton {label:<15s} replaced by deuterium. Shifts kept, J-couplings scaled down.')

                    # Update the label
                    pdb_atom_id[n] = 'D' + pdb_atom_id[n][1:]

        else:
            # Complain and bomb out
            raise ValueError('unknown deuteration pattern specification.')

    # Get subset indices
    subset_idx = [n for n in range(n_atoms) if subset[n]]

    # Apply the selection: system
    sys = {'isotopes': [isotopes[n] for n in subset_idx], 'labels': [pdb_atom_id[n] for n in subset_idx]}

    # Apply the selection: interactions
    inter = {
        'zeeman': {'scalar': [pdb_chemsh[n] for n in subset_idx], 'matrix': [csas[n] for n in subset_idx]},
        'coupling': {'scalar': [[scalar_couplings[r][c] for c in subset_idx] for r in subset_idx]},
        'coordinates': [pdb_coords[n] for n in subset_idx],
    }

    # Apply the selection: auxiliaries
    aux = {'pdb_aa_num': [pdb_aa_num[n] for n in subset_idx], 'pdb_aa_typ': [pdb_aa_typ[n] for n in subset_idx]}

    return sys, inter, aux


def _read_csa_lines(csa_file: str) -> list[str]:
    """The lines of a CSA table, less the white space at the two ends of the table."""

    # Read the table as text, keeping its line ends as they are in the file
    with open(csa_file, 'r', encoding='utf-8', errors='replace', newline='') as file_handle:
        csa_text = file_handle.read()

    # Trim the table and break it into lines
    return _LINE_END_RX.split(csa_text.strip(_TRIMMED_CHARS))


def _split_fields(csa_line: str) -> list[str]:
    """The fields of one line of a CSA table; a blank line has one empty field."""
    return _FIELD_GAP_RX.split(csa_line.strip(_TRIMMED_CHARS))


def _str2double(field: str) -> float:
    """The finite real number MATLAB's str2double reads from a field, NaN where it reads none."""

    # Commas are dropped wherever they stand, and so are white space at the two ends and nulls at the far end
    plain_field = field.replace(',', '').strip(_TRIMMED_CHARS).rstrip('\x00')

    # A decimal number, which may overflow to infinity
    if _DECIMAL_RX.fullmatch(plain_field) is not None:
        value = float(plain_field)
        return value if math.isfinite(value) else math.nan

    # A hexadecimal number, with or without a binary exponent
    hex_match = _HEXADECIMAL_RX.fullmatch(plain_field)
    if hex_match is not None:
        try:
            return float.fromhex(hex_match.group(1) + 'p' + (hex_match.group(2) or '') + (hex_match.group(3) or '0'))
        except OverflowError:
            return math.nan

    # Anything else is not a finite real number
    return math.nan


def _grumble(pdb_file: str, bmrb_file: str, options: dict) -> None:
    """Input validation for protein."""
    if not isinstance(pdb_file, str):
        raise ValueError('pdb_file must be a character string specifying a file name.')
    if not isinstance(bmrb_file, str):
        raise ValueError('bmrb_file must be a character string specifying a file name.')
    if 'select' not in options:
        raise ValueError("options['select'] switch must be specified.")
    if isinstance(options['select'], (list, np.ndarray)):
        select = np.asarray(options['select'])
        if (
            select.size == 0
            or not np.issubdtype(select.dtype, np.number)
            or np.issubdtype(select.dtype, np.complexfloating)
            or not np.all(np.isfinite(select))
            or not np.all(np.mod(select, 1) == 0)
            or not np.all(select > 0)
        ):
            raise ValueError(
                "numeric options['select'] must be a non-empty array of positive integer PDB atom serial numbers."
            )
    elif not isinstance(options['select'], str) or options['select'] not in {
        'all',
        'backbone',
        'backbone-hsqc',
        'backbone-minimal',
    }:
        raise ValueError("invalid value for options['select'], please refer to the manual.")
    if 'pdb_mol' not in options:
        raise ValueError("options['pdb_mol'] switch must be specified.")
    elif (
        isinstance(options['pdb_mol'], bool)
        or not isinstance(options['pdb_mol'], (int, np.integer, float, np.floating))
        or not np.isfinite(options['pdb_mol'])
        or options['pdb_mol'] < 1
        or options['pdb_mol'] % 1 != 0
    ):
        raise ValueError("options['pdb_mol'] must be a positive integer.")
    if 'noshift' not in options:
        raise ValueError("options['noshift'] switch must be specified.")
    elif not isinstance(options['noshift'], str) or options['noshift'] not in {'keep', 'delete'}:
        raise ValueError("options['noshift'] must be 'keep' or 'delete'.")
    if 'csa_file' in options:
        if (
            (not isinstance(options['csa_file'], str))
            or (len(options['csa_file']) == 0)
            or (not os.path.isfile(options['csa_file']))
        ):
            raise ValueError("options['csa_file'] must name an existing file as a non-empty character string.")
    if ('nh_csa' in options) and (
        (not isinstance(options['nh_csa'], str)) or (options['nh_csa'] not in {'tcb', 'bax', 'pol'})
    ):
        raise ValueError("options['nh_csa'] must be 'tcb', 'bax', or 'pol'.")
    if isinstance(options['deuterate'], list):
        if not all(isinstance(item, str) for item in options['deuterate']):
            raise ValueError("options['deuterate'] list must contain character strings.")
    elif not isinstance(options['deuterate'], str) or options['deuterate'] != 'non-Me':
        raise ValueError("options['deuterate'] must be a list of PDB atom identifiers or 'non-Me'.")
