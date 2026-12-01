"""
Reads the a PDB file and returns amino acid numbers, amino acid types,
PDB atom identifiers and Cartesian coordinates. Syntax:

    aa_num, aa_typ, pdb_id, coords, pdb_ser = read_pdb_pro(pdb_file_name, mod_id)

Parameters:

    pdb_file_name - a character string with the file name

    mod_id        - the number of model that should be read from
                    the pdb file

Outputs:

     aa_num - list giving the number of the amino acid to which
              each spin belongs

     aa_typ - list of strings giving the PDB identifier of the
              amino acid to which each spin belongs (e.g. 'TYR')

     pdb_id - list of strings giving the PDB identifier of the
              protein atom type to which each spin belongs
              (e.g. 'HE2')

     coords - list of 3-element numpy arrays giving Cartesian
              coordinates of each spin in Angstrom

    pdb_ser - list giving the PDB atom serial
              number of each spin

Translated from read_pdb_pro.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=read_pdb_pro.m

"""

from __future__ import annotations

import numpy as np

from spintropy import num2str
from spintropy.interfaces.pdb_bmrb.read_bmrb import _ASSIGNMENT_ERROR, _keep_integer, _textscan_line


def read_pdb_pro(
    pdb_file_name: str, mod_id: int
) -> tuple[list[int | float], list[str], list[str], list[np.ndarray], list[int | float]]:
    """Reads protein atom data from a PDB file."""

    # Check consistency
    _grumble(pdb_file_name, mod_id)

    # Open the PDB file
    with open(pdb_file_name, 'r') as fid:
        # Scroll to the selected structure
        has_models = False
        found_model = False
        for line in fid:
            parts = line.split()
            if len(parts) >= 2 and parts[0] == 'MODEL':
                try:
                    model_number = int(parts[1])
                except ValueError:
                    continue
                has_models = True
                if model_number == mod_id:
                    print('Reading model ' + num2str(mod_id) + ' from ' + pdb_file_name + '...')
                    found_model = True
                    break

        # Files without MODEL records contain a single model
        if (not has_models) and mod_id == 1:
            print('Reading single-model file ' + pdb_file_name + '...')
            fid.seek(0)
            found_model = True

        # Get the outputs started
        aa_num = []
        aa_typ = []
        pdb_id = []
        coords = []
        pdb_ser = []

        # Parse the PDB file
        if found_model:
            for data_line in fid:
                # Check for end of model
                data_line_stripped = data_line.strip()
                if len(data_line_stripped) >= 6 and data_line_stripped[:6] == 'ENDMDL':
                    break

                if data_line_stripped:
                    # Read the fields of an ATOM record, and nothing from any other line
                    parsed_string = _textscan_line(data_line_stripped, 'ATOM', 'fsssffffff')

                    # All ten fields must have been read
                    if all(len(cell) > 0 for cell in parsed_string):
                        # A second value in the residue or the serial column cannot be assigned
                        if (len(parsed_string[4]) > 1) or (len(parsed_string[0]) > 1):
                            raise ValueError(_ASSIGNMENT_ERROR)

                        # Store results
                        aa_num.append(_keep_integer(parsed_string[4][0]))
                        aa_typ.append(parsed_string[2][0])
                        pdb_id.append(parsed_string[1][0])
                        coords.append(np.array([parsed_string[5][0], parsed_string[6][0], parsed_string[7][0]]))
                        pdb_ser.append(_keep_integer(parsed_string[0][0]))

    # Capitalize amino acid type specifications
    for n in range(len(aa_typ)):
        aa_typ[n] = aa_typ[n].upper()

    return aa_num, aa_typ, pdb_id, coords, pdb_ser


def _grumble(pdb_file_name: str, mod_id: int) -> None:
    """Input validation for read_pdb_pro."""
    if not isinstance(pdb_file_name, str):
        raise ValueError('pdb_file_name must be a character string.')
    if not isinstance(mod_id, (int, np.integer)) or not np.isscalar(mod_id) or not np.isfinite(mod_id):
        raise ValueError('mod_id must be a finite positive real integer.')
    if mod_id < 1 or mod_id != int(mod_id):
        raise ValueError('mod_id must be a finite positive real integer.')
