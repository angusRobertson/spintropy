"""
Parser for .magres files written by CASTEP and other codes in the
CCP-NC magres v1.0 format. Reads the [atoms] and [magres] blocks
and returns the geometry and the magnetic resonance tensors, keyed
to the atoms in the order in which the atom records appear in the
file. Syntax:

    props = c2spinach(file_name)

Parameters:

    file_name  - the name of the *.magres file, a
                 character string

Outputs:

   props['filename']      - log file name

   props['symbols']       - atomic symbols, a list of natoms entries

   props['std_geom']      - atomic coordinates, natoms x 3, Angstrom

   props['natoms']        - number of atoms

   props['cst']           - chemical shielding tensors relative to
                            the bare nucleus in vacuum, ppm, a list
                            of natoms entries, printed component
                            order: xx xy xz yx yy yz zx zy zz

   props['efg']           - EFG tensors, a.u., a list of natoms
                            entries

   props['k_couplings']   - isotropic reduced spin-spin couplings,
                            natoms x natoms, in the units used by
                            gparse.m (magres K times mu_N^2/h, Hz);
                            g2spinach.m converts them into J-coup-
                            lings for the isotopes it is given

Only the tensors that the file contains are returned; the caller
should test for their keys with the in operator. An atom for which
a tensor is not printed gets None. Self-coupling records are
skipped, so that the diagonal of props['k_couplings'] is zero as
in gparse.m; when a file has both K(A,B) and K(B,A) records, their
isotropic parts are averaged.

Notes: CASTEP glues the atom label and the atom index into one
       token when the index has three or more digits, for example
       "ms O100"; such records are resolved against the atom list,
       and a record that matches no atom or several atoms is an
       error. Units records are checked against the standard ones
       (Angstrom, ppm, au, 10^19.T^2.J^-1) and anything else is
       an error.

Translated from c2spinach.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=c2spinach.m

"""

from __future__ import annotations


import re

import numpy as np

from spintropy import num2str


def c2spinach(file_name: str) -> dict:
    """Read the [atoms] and [magres] blocks of a CCP-NC magres v1.0 file.

    Parameters
    ----------
    file_name : str
        The name of the *.magres file.

    Returns
    -------
    props : dict
        Dictionary with the fields of the module docstring, in this order:
        - 'filename': the file name as given
        - 'symbols': list of natoms atomic symbols, the species column
        - 'std_geom': atomic coordinates in Angstrom, ndarray (natoms, 3)
        - 'natoms': number of atoms, int
        - 'cst': list of natoms entries, each a (3, 3) ndarray in ppm or
          None; present only when the file has at least one ms record
        - 'efg': list of natoms entries, each a (3, 3) ndarray in a.u. or
          None; present only when the file has at least one efg record
        - 'k_couplings': ndarray (natoms, natoms) in gparse units, zero
          diagonal; present only when the file has at least one isc record
    """

    # Check consistency
    _grumble(file_name)

    # Read the file, drop the comments, and trim the lines
    with open(file_name, 'r') as file_id:
        magres_log = file_id.read().split('\n')
    magres_log = [re.sub(r'#.*$', '', line, flags=re.ASCII).strip() for line in magres_log]
    props: dict = {'filename': file_name}

    # Locate the block tags and refuse nested or unbalanced blocks
    tag_tokens = [re.match(r'^[\[<](/?)([A-Za-z_]\w*)[\]>]$', line, flags=re.ASCII) for line in magres_log]
    open_line: int | None = None
    open_name = ''
    block_names: list[str] = []
    block_first: list[int] = []
    block_last: list[int] = []
    for n, tag in enumerate(tag_tokens):
        if tag is None:
            continue
        if tag.group(1) == '' and open_line is None:
            open_line = n
            open_name = tag.group(2)
        elif open_line is not None and tag.group(2) == open_name:
            block_names.append(tag.group(2))
            block_first.append(open_line + 1)
            block_last.append(n - 1)
            open_line = None
        else:
            raise ValueError('unexpected block tag in line ' + num2str(n + 1) + ': ' + magres_log[n])
    if open_line is not None:
        raise ValueError('block [' + open_name + '] is never closed.')

    # Extract the one [atoms] block and the one [magres] block
    atoms_idx = [k for k, name in enumerate(block_names) if name == 'atoms']
    magres_idx = [k for k, name in enumerate(block_names) if name == 'magres']
    if len(atoms_idx) != 1:
        raise ValueError('the file must contain exactly one [atoms] block.')
    if len(magres_idx) != 1:
        raise ValueError('the file must contain exactly one [magres] block.')
    atoms_block = magres_log[block_first[atoms_idx[0]] : block_last[atoms_idx[0]] + 1]
    magres_block = magres_log[block_first[magres_idx[0]] : block_last[magres_idx[0]] + 1]

    # Check the units of the records that are read below
    units_matches = [re.match(r'^units\s+(\S+)\s+(\S+)$', line, flags=re.ASCII) for line in atoms_block + magres_block]
    units_tokens = [tokens.groups() for tokens in units_matches if tokens is not None]
    unit_tags = ['atom', 'ms', 'efg', 'isc']
    unit_vals = ['Angstrom', 'ppm', 'au', '10^19.T^2.J^-1']
    for unit_tag, unit_val in units_tokens:
        tag_idx = [k for k, known_tag in enumerate(unit_tags) if known_tag == unit_tag]
        if tag_idx and unit_val != unit_vals[tag_idx[0]]:
            raise ValueError('unsupported units for ' + unit_tag + ' records: ' + unit_val)

    # Regular expressions for a number and for a 3x3 tensor
    num_pat = r'([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)'
    ten_pat = (r'\s+' + num_pat) * 9

    # Atom records: species, label, index in label, and coordinates
    # DIV: d64d2f0570273939fa2185
    atom_lines = [n for n, line in enumerate(atoms_block) if re.match(r'^atom\s', line, flags=re.ASCII)]
    atom_pattern = r'^atom\s+(\S+)\s+(\S+)\s+(\d+)' + (r'\s+' + num_pat) * 3 + r'$'
    atom_matches = [re.match(atom_pattern, atoms_block[n], flags=re.ASCII) for n in atom_lines]
    bad_line = [k for k, tokens in enumerate(atom_matches) if tokens is None]
    if bad_line:
        raise ValueError('malformed atom record: ' + atoms_block[atom_lines[bad_line[0]]])
    atom_tokens = [tokens.groups() for tokens in atom_matches if tokens is not None]
    natoms = len(atom_tokens)
    if natoms == 0:
        raise ValueError('the [atoms] block contains no atom records.')
    props['symbols'] = [tokens[0] for tokens in atom_tokens]
    props['std_geom'] = np.array([[float(x) for x in tokens[3:6]] for tokens in atom_tokens])
    props['natoms'] = natoms

    # Atom keys, delimited and glued, with canonical indices
    atom_index = [num2str(float(tokens[2])) for tokens in atom_tokens]
    atom_keys = [atom_tokens[n][1] + ' ' + atom_index[n] for n in range(natoms)]
    glued_keys = [atom_tokens[n][1] + atom_index[n] for n in range(natoms)]
    if len(set(atom_keys)) != natoms:
        raise ValueError('duplicate atom label and index pairs in the [atoms] block.')

    # Shielding and EFG records, matched to the atoms by label and index
    # DIV: bb9bc9dad6516dd58f927e
    cst: list = [None] * natoms
    efg: list = [None] * natoms
    site_lines = [n for n, line in enumerate(magres_block) if re.match(r'^(ms|efg)\s', line, flags=re.ASCII)]
    site_pattern = r'^(ms|efg)\s+(\S+(?:\s+\S+)?)' + ten_pat + r'$'
    site_tokens = [re.match(site_pattern, magres_block[n], flags=re.ASCII) for n in site_lines]
    for n in range(len(site_lines)):
        record_tokens = site_tokens[n]
        if record_tokens is None:
            raise ValueError('malformed tensor record: ' + magres_block[site_lines[n]])
        atom_idx = _key_atoms(re.split(r'\s+', record_tokens.group(2), flags=re.ASCII), atom_keys, glued_keys, 1)
        if atom_idx.shape[0] != 1:
            raise ValueError('tensor record does not match exactly one atom: ' + magres_block[site_lines[n]])
        # KEEP: b681326384f28b3f0c0144
        tensor = np.array([float(x) for x in record_tokens.groups()[2:11]]).reshape(3, 3)
        atom = int(atom_idx[0, 0])
        if record_tokens.group(1) == 'ms':
            if cst[atom] is not None:
                raise ValueError('repeated ms record: ' + magres_block[site_lines[n]])
            cst[atom] = tensor
        else:
            if efg[atom] is not None:
                raise ValueError('repeated efg record: ' + magres_block[site_lines[n]])
            efg[atom] = tensor
    if any(slot is not None for slot in cst):
        props['cst'] = cst
    if any(slot is not None for slot in efg):
        props['efg'] = efg

    # Reduced spin-spin coupling records, isotropic parts in gparse units
    isc_lines = [n for n, line in enumerate(magres_block) if re.match(r'^isc\s', line, flags=re.ASCII)]
    isc_pattern = r'^isc\s+(\S+(?:\s+\S+){1,3})' + ten_pat + r'$'
    isc_tokens = [re.match(isc_pattern, magres_block[n], flags=re.ASCII) for n in isc_lines]
    if isc_lines:
        k_sum = np.zeros((natoms, natoms))
        k_count = np.zeros((natoms, natoms))
        k_factor = 1e19 * (5.0507837461e-27) ** 2 / 6.62607015e-34
        for n in range(len(isc_lines)):
            record_tokens = isc_tokens[n]
            if record_tokens is None:
                raise ValueError('malformed isc record: ' + magres_block[isc_lines[n]])
            atom_pair = _key_atoms(re.split(r'\s+', record_tokens.group(1), flags=re.ASCII), atom_keys, glued_keys, 2)
            if atom_pair.shape[0] != 1:
                raise ValueError('isc record does not match exactly one atom pair: ' + magres_block[isc_lines[n]])
            atom_a = int(atom_pair[0, 0])
            atom_b = int(atom_pair[0, 1])
            if atom_a == atom_b:
                continue
            k_iso = (
                k_factor
                * (float(record_tokens.group(2)) + float(record_tokens.group(6)) + float(record_tokens.group(10)))
                / 3
            )
            k_sum[atom_a, atom_b] = k_sum[atom_a, atom_b] + k_iso
            k_sum[atom_b, atom_a] = k_sum[atom_b, atom_a] + k_iso
            k_count[atom_a, atom_b] = k_count[atom_a, atom_b] + 1
            k_count[atom_b, atom_a] = k_count[atom_b, atom_a] + 1
        props['k_couplings'] = k_sum / np.maximum(k_count, 1)

    return props


def _key_atoms(id_tokens: list[str], atom_keys: list[str], glued_keys: list[str], natoms_needed: int) -> np.ndarray:
    """Resolves record label and index tokens into atom numbers.

    Returns one row per viable split of the tokens into delimited and glued
    keys, each row holding 0-based atom numbers; zero rows when none fits.
    """

    # Keep the splits of the tokens into atoms that use every token
    splits = [[1], [2], [1, 1], [1, 2], [2, 1], [2, 2]]
    splits = [split for split in splits if len(split) == natoms_needed and sum(split) == len(id_tokens)]

    # Each split yields a row when every atom in it matches exactly one key
    atoms: list[list[int]] = []
    for n in range(len(splits)):
        candidate = [0] * natoms_needed
        pos = 0
        for k in range(natoms_needed):
            if splits[n][k] == 1:
                match = [m for m, key in enumerate(glued_keys) if key == id_tokens[pos]]
            elif id_tokens[pos + 1].isascii() and id_tokens[pos + 1].isdigit():
                delimited_key = id_tokens[pos] + ' ' + num2str(float(id_tokens[pos + 1]))
                match = [m for m, key in enumerate(atom_keys) if key == delimited_key]
            else:
                match = []
            if len(match) != 1:
                candidate = []
                break
            candidate[k] = match[0]
            pos = pos + splits[n][k]
        if candidate:
            atoms.append(candidate)
    return np.array(atoms, dtype=int).reshape(len(atoms), natoms_needed)


def _grumble(file_name: str) -> None:
    """Consistency enforcement."""
    if not isinstance(file_name, str):
        raise ValueError('file_name must be a character string.')
