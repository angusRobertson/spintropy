"""
Nucleic acid data import function. Parses PDB and chemical
shift data, runs a J-coupling guess using guess_j_nuc() and outputs
sys and inter data structures that are required by the create()
gateway function in Spinach. Syntax:

    sys, inter = nuclacid(pdb_file, shift_file, options)

Parameters:

    pdb_file             - a string containing the name of the
                           PDB file

    shift_file           - a string containing the name of the
                           chemical shift file, ASCII formatted
                           as [residue_number atom_id shift], see
                           example.txt in examples/nmr_nucleic

    options['deut_list'] - a list of strings specifying which atoms
                           should be assumed to be deuterated, for
                           example ['ADE:H2pp']. When an atom is
                           deuterated, J-couplings are reduced
                           appropriately.

    options['noshift']   - 'keep' places unassigned atoms between
                           -1 and 0 ppm, 'delete' removes them from
                           the system

Outputs:

    sys['isotopes']             - Nspins-element list of strings

    sys['labels']               - Nspins-element list of strings
                                  containing standard IUPAC DNA/RNA
                                  atom labels

    inter['coordinates']        - Nspins-element list of [x, y, z]
                                  coordinate triples, Angstrom

    inter['zeeman']['scalar']   - Nspins-element list of numbers,
                                  ppm; isotropic chemical shifts go
                                  here

    inter['coupling']['scalar'] - Nspins x Nspins nested list of
                                  scalar couplings, all in Hz

Translated from nuclacid.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=Nuclacid.m

"""

from __future__ import annotations

import re

import numpy as np

from spintropy import read_pdb_nuc, guess_j_nuc, mlinspace, num2str, spin


def _grumble(pdb_file: str, shift_file: str, options: dict) -> None:
    """Consistency enforcement."""
    if not isinstance(pdb_file, str):
        raise ValueError('pdb_file must be a character string specifying a file name.')
    if not isinstance(shift_file, str):
        raise ValueError('shift_file must be a character string specifying a file name.')
    if 'noshift' not in options:
        raise ValueError('options["noshift"] switch must be specified.')
    elif not isinstance(options['noshift'], str):
        raise ValueError('options["noshift"] must be a character string.')
    elif options['noshift'] not in ('keep', 'delete'):
        raise ValueError('invalid value for options["noshift"], please refer to the manual.')
    if 'deut_list' not in options:
        raise ValueError('options["deut_list"] must be supplied.')
    elif not isinstance(options['deut_list'], list):
        raise ValueError('options["deut_list"] must be a list of strings.')


# What textscan's %f reads from the front of a field
_TEXTSCAN_FLOAT_RE = re.compile(r'[-+]?(?:(?:\d+\.?\d*|\.\d+)(?:[eEdD][-+]?\d+)?|inf|nan)', re.IGNORECASE)


def _textscan_float(number_text: str) -> float:
    """The double that a match of ``_TEXTSCAN_FLOAT_RE`` stands for."""
    return float(number_text.lower().replace('d', 'e'))


def _textscan_line(data_line: str) -> tuple[float, str, float] | None:
    """The .m's textscan(data_line,'%f %s %f','delimiter','\\t','MultipleDelimsAsOne',1).

    Returns the three fields, or None when one is empty, which is the .m's
    test for skipping a line. A second number after the shift reads as a
    second row, which the .m cannot assign to one element, and an i or a j
    after it reads as a complex shift: both raise.
    """

    # The residue number, then the atom, which runs to the next tab
    res_num = _TEXTSCAN_FLOAT_RE.match(data_line)
    if res_num is None:
        return None
    fields = data_line[res_num.end() :].lstrip(' \t').split('\t', 1)
    if len(fields) < 2:
        return None

    # The shift, which is the front of whatever comes after the tabs
    shift_text = fields[1].lstrip(' \t')
    chemsh = _TEXTSCAN_FLOAT_RE.match(shift_text)
    if chemsh is None:
        return None

    # What is left of the line must not read as another number
    remainder = shift_text[chemsh.end() :]
    if remainder.startswith(('i', 'j')) or _TEXTSCAN_FLOAT_RE.match(remainder.lstrip(' \t')):
        raise ValueError('could not read a single chemical shift from: ' + data_line)
    return _textscan_float(res_num.group(0)), fields[0], _textscan_float(chemsh.group(0))


def nuclacid(pdb_file: str, shift_file: str, options: dict) -> tuple[dict, dict]:
    """Nucleic acid data import function.

    Parameters
    ----------
    pdb_file : str
        Name of the PDB file.
    shift_file : str
        Name of the chemical shift file, ASCII formatted as
        [residue_number atom_id shift].
    options : dict
        Options dictionary with keys:
        - 'deut_list': list of strings specifying which atoms should
          be assumed to be deuterated, e.g. ['ADE:H2pp'].
        - 'noshift': 'keep' places unassigned atoms between -1 and
          0 ppm, 'delete' removes them from the system.

    Returns
    -------
    sys : dict
        System specification with 'isotopes' and 'labels'.
    inter : dict
        Interaction specification with 'coordinates',
        'zeeman' (with 'scalar'), and 'coupling' (with 'scalar').
    """

    # Check consistency
    _grumble(pdb_file, shift_file, options)

    # Parse the PDB file
    pdb_res_num, pdb_res_typ, pdb_atom_id, pdb_coords = read_pdb_nuc(pdb_file)

    # Parse the shift file
    bmrb_res_num: list = []
    bmrb_atom_id: list = []
    bmrb_chemsh = []
    with open(shift_file, 'r') as f:
        for data_line in f:
            data_line = data_line.strip()
            if data_line:
                parts = data_line.split()
                if len(parts) >= 3:
                    parsed_row: tuple[float, str, float] | None
                    try:
                        parsed_row = (int(float(parts[0])), parts[1], float(parts[2]))
                    except (ValueError, OverflowError):
                        parsed_row = _textscan_line(data_line)

                    # A line with an empty field is not imported
                    if parsed_row is not None:
                        bmrb_res_num.append(parsed_row[0])
                        bmrb_atom_id.append(parsed_row[1])
                        bmrb_chemsh.append(parsed_row[2])

    bmrb_res_num_arr = np.array(bmrb_res_num)
    bmrb_chemsh_arr = np.array(bmrb_chemsh)

    # Remove oxygen, phosphorus and the exchangeable protons
    kill_atoms = {"O5'", "O4'", 'O4', 'O6', 'O2', "O2'", "O3'", 'O1P', 'O2P', 'P', "H2'", 'H5T', "HO'2"}
    kill_mask = [pid in kill_atoms for pid in pdb_atom_id]
    pdb_res_num = np.array([v for v, m in zip(pdb_res_num, kill_mask) if not m])
    pdb_atom_id = [v for v, m in zip(pdb_atom_id, kill_mask) if not m]
    pdb_res_typ = [v for v, m in zip(pdb_res_typ, kill_mask) if not m]
    pdb_coords = [v for v, m in zip(pdb_coords, kill_mask) if not m]
    print('WARNING: oxygen atoms will not appear in the simulation.')

    # Match chemical shifts
    n_atoms = len(pdb_atom_id)
    pdb_chemsh: list = [None] * n_atoms
    print('')
    print('############# CHEMICAL SHIFT IMPORT SUMMARY ###############')
    for n in range(n_atoms):
        # Pull the current nucleotide from shift data
        select_mask = bmrb_res_num_arr == pdb_res_num[n]
        bmrb_atoms = [bmrb_atom_id[i] for i, m in enumerate(select_mask) if m]
        bmrb_shifts = bmrb_chemsh_arr[select_mask]

        # Match PDB and shift data
        if pdb_atom_id[n] in bmrb_atoms:
            match_idx = bmrb_atoms.index(pdb_atom_id[n])
            pdb_chemsh[n] = float(bmrb_shifts[match_idx])
            label = f'{pdb_res_typ[n]}({num2str(pdb_res_num[n])}):{pdb_atom_id[n]}:'
            print(f'Imported chemical shift for {label:<15s}{pdb_chemsh[n]:6.3f} ppm')

    # Replace primes with 'p' symbols for convenience
    pdb_atom_id = [pid.replace("'", 'p') for pid in pdb_atom_id]

    # Estimate J-couplings
    scalar_couplings = guess_j_nuc(
        pdb_res_num,
        pdb_res_typ,
        pdb_atom_id,
        pdb_coords,
    )

    # Assign isotopes and labels
    isotopes = [None] * n_atoms
    for n in range(n_atoms):
        first_char = pdb_atom_id[n][0]
        if first_char == 'H':
            isotopes[n] = '1H'
        elif first_char == 'C':
            isotopes[n] = '13C'
        elif first_char == 'N':
            isotopes[n] = '15N'
        elif first_char == 'P':
            isotopes[n] = '31P'
        else:
            raise ValueError('unknown atom type.')

    # Find missing chemical shifts
    missing_shifts = [n for n in range(n_atoms) if pdb_chemsh[n] is None]
    print('')
    print('############# SUMMARY OF MISSING ASSIGNMENTS ###############')

    # Process unassigned chemical shifts
    subset = [True] * n_atoms
    if options['noshift'] == 'keep':
        # Put unassigned spins between -1.0 and 0.0 ppm
        if len(missing_shifts) > 0:
            erzatz_shifts = mlinspace(-1, 0, len(missing_shifts))
        else:
            erzatz_shifts = np.array([])
        for i, n in enumerate(missing_shifts):
            print(
                f'Missing assignment of {pdb_res_typ[n]}({num2str(pdb_res_num[n])})'
                f'-{pdb_atom_id[n]}: the spin is placed at {num2str(erzatz_shifts[i])} ppm.'
            )
            pdb_chemsh[n] = float(erzatz_shifts[i])

    elif options['noshift'] == 'delete':
        # Delete unassigned spins
        for n in missing_shifts:
            print(
                f'Missing assignment of {pdb_res_typ[n]}({num2str(pdb_res_num[n])})'
                f'-{pdb_atom_id[n]}: the atom will not appear in the simulation.'
            )
        for n in missing_shifts:
            subset[n] = False

    else:
        # Complain and bomb out
        raise ValueError('incorrect value of options["noshift"] parameter.')

    # Apply the selection
    sel_indices = [n for n in range(n_atoms) if subset[n]]
    sys_out: dict = {'isotopes': [isotopes[n] for n in sel_indices]}
    inter: dict = {
        'zeeman': {'scalar': [pdb_chemsh[n] for n in sel_indices]},
        'coupling': {'scalar': [[scalar_couplings[i][j] for j in sel_indices] for i in sel_indices]},
        'coordinates': [pdb_coords[n] for n in sel_indices],
    }

    # Write detailed labels
    sel_atom_id = [pdb_atom_id[n] for n in sel_indices]
    sel_res_num = [pdb_res_num[n] for n in sel_indices]
    sel_res_typ = [pdb_res_typ[n] for n in sel_indices]
    sys_out['labels'] = [
        f'{sel_res_typ[n]}({num2str(sel_res_num[n])}):{sel_atom_id[n]}' for n in range(len(sel_indices))
    ]

    # Deuterate the atoms from the list supplied
    print('')
    print('############# SUMMARY OF ISOTOPE REASSIGNMENTS ###############')

    # Get gamma ratio for deuteration
    gamma_2H = spin('2H')[1]
    gamma_1H = spin('1H')[1]
    gamma_ratio = gamma_2H / gamma_1H

    for n in range(len(sel_indices)):
        deut_key = f'{sel_res_typ[n]}:{sel_atom_id[n]}'
        if deut_key in options['deut_list']:
            if sys_out['isotopes'][n] != '1H':
                raise ValueError('the particle you are trying to deuterate is not a proton.')
            else:
                sys_out['isotopes'][n] = '2H'
                print(
                    f'Isotope type for {sys_out["labels"][n]} changed to '
                    f'deuterium, J-coupling guess modified accordingly.'
                )

                # Scale J-couplings for deuteration
                n_sel = len(sel_indices)
                for k in range(n_sel):
                    if inter['coupling']['scalar'][n][k] is not None:
                        inter['coupling']['scalar'][n][k] *= gamma_ratio
                    if inter['coupling']['scalar'][k][n] is not None:
                        inter['coupling']['scalar'][k][n] *= gamma_ratio

    return sys_out, inter
