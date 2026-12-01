"""
Reads the coordinates of all atoms from the user-specified PDB file
and returns, for each atom, the residue number, the residue type, the
PDB label and the Cartesian coordinates. Syntax:

    res_num, res_typ, pdb_id, coords = read_pdb_nuc(pdb_file_name)

Parameters:

    pdb_file_name - a character string

Outputs:

    res_num  - list giving the number of the nucleotide to which
               each spin belongs

    res_typ  - list of strings giving the PDB identifier of the
               nucleotide to which each spin belongs (e.g. 'GUA')

    pdb_id   - list of strings giving the PDB identifier of the
               nucleic acid atom type to which each spin belongs
               (e.g. 'C1P')

    coords   - list of 3-element numpy arrays giving Cartesian
               coordinates of each spin in Angstrom

Note: All atoms in the file are read, make sure the PDB only contains
      one model and one chain. Chain identifiers are accepted but not
      returned, files with more than one chain are refused.

Translated from read_pdb_nuc.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=Read_pdb_nuc.m

"""

from __future__ import annotations

import numpy as np

from spintropy.interfaces.pdb_bmrb.read_bmrb import _ASSIGNMENT_ERROR, _keep_integer, _textscan_line


def read_pdb_nuc(pdb_file_name: str) -> tuple[list[int | float], list[str], list[str], list[np.ndarray]]:
    """Reads nucleic acid atom data from a PDB file."""

    # Check consistency
    _grumble(pdb_file_name)

    # Get the outputs started
    res_num = []
    res_typ = []
    pdb_id = []
    coords = []

    # Open the PDB file
    with open(pdb_file_name, 'r') as fid:
        # Parse the PDB file
        chain_ids = []
        for data_line in fid:
            data_line = data_line.rstrip('\n')

            # Record and blank the chain identifier column, residue numbers do not carry it
            chain_id = ' '
            if len(data_line) >= 22:
                chain_id = data_line[21]
                data_line = data_line[:21] + ' ' + data_line[22:]

            data_line = data_line.strip()
            if data_line:
                # Read the fields of an ATOM record, and nothing from any other line
                parsed_string = _textscan_line(data_line, 'ATOM', 'fssffffffs')

                # All ten fields must have been read
                if all(len(cell) > 0 for cell in parsed_string):
                    # A second value in the residue column cannot be assigned
                    if len(parsed_string[3]) > 1:
                        raise ValueError(_ASSIGNMENT_ERROR)

                    # Store results
                    res_num.append(_keep_integer(parsed_string[3][0]))
                    res_typ.append(parsed_string[2][0])
                    pdb_id.append(parsed_string[1][0])
                    coords.append(np.array([parsed_string[4][0], parsed_string[5][0], parsed_string[6][0]]))
                    chain_ids.append(chain_id)

    # Refuse multi-chain files, residue numbers would be ambiguous
    if len(set(chain_ids)) > 1:
        raise ValueError('multiple chains found, the PDB file must contain a single chain.')

    # Capitalise amino acid type specifications
    for n in range(len(res_typ)):
        res_typ[n] = res_typ[n].upper()

    return res_num, res_typ, pdb_id, coords


def _grumble(pdb_file_name: str) -> None:
    """Input validation for read_pdb_nuc."""
    if not isinstance(pdb_file_name, str):
        raise ValueError('pdb_file_name must be a character string.')
