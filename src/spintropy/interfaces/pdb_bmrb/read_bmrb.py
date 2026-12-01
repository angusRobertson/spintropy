"""
Reads BMRB file, extracts amino acid numbers, amino acid
types, PDB atom identifiers and chemical shifts. Syntax:

    aa_num, aa_typ, pdb_id, chemsh = read_bmrb(bmrb_file_name)

Parameters:

    bmrb_file_name - a character string with the file name

Outputs:

    aa_num - amino acid numbers, list of numbers, ints when whole

    aa_typ - amino acid types, list of strings

    pdb_id - atom identifiers using PDB nomenclature,
             list of strings

    chemsh - chemical shifts in ppm, list of floats

Note: direct calls are discouraged, see the protein HOWTO docu-
      ment for instructions on importing protein data.

Translated from read_bmrb.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=Read_bmrb.m

"""

from __future__ import annotations

import re

# What textscan skips before a field, its delimiter and its whitespace
_SKIPPED_CHARS = ' \t\b'

# The longest prefix that textscan's %f reads as a real number
# DIV: 3c83443bd8391ca02fe430
_REAL_NUMBER_RX = re.compile(r'[-+]?(?:nan|inf|(?:\d+\.?\d*|\.\d+)(?:[ed][-+]?\d+)?)', re.IGNORECASE)

# The message raised when a two-element field is assigned to one array element
_ASSIGNMENT_ERROR = (
    'Unable to perform assignment because the indices on the left side '
    'are not compatible with the size of the right side.'
)


def read_bmrb(bmrb_file_name: str) -> tuple[list[int | float], list[str], list[str], list[float]]:
    """Reads BMRB file and extracts chemical shift assignments."""

    # Check consistency
    _grumble(bmrb_file_name)

    # Get the outputs started
    aa_num = []
    aa_typ = []
    pdb_id = []
    chemsh = []

    # Open the BMRB file
    with open(bmrb_file_name, 'r') as fid:
        # Parse the BMRB file
        for data_line in fid:
            # Replace tabs with spaces
            data_line = data_line.replace('\t', ' ')

            # If not empty, read
            data_line = data_line.strip()
            if data_line:
                # Read the eight columns, the format recycled over any that follow
                parsed_string = _textscan_line(data_line, '', 'ffsssfff')

                # All eight columns must have been read
                if all(len(cell) > 0 for cell in parsed_string):
                    # A second value in the residue column cannot be assigned
                    if len(parsed_string[1]) > 1:
                        raise ValueError(_ASSIGNMENT_ERROR)

                    # Keep the columns that are returned
                    aa_num.append(_keep_integer(parsed_string[1][0]))
                    aa_typ.append(parsed_string[2][0])
                    pdb_id.append(parsed_string[3][0])
                    chemsh.append(parsed_string[5][0])

    # Capitalize amino acid type specifications
    for n in range(len(aa_typ)):
        aa_typ[n] = aa_typ[n].upper()

    # Check for empty returns
    if len(chemsh) == 0:
        raise ValueError('BMRB file could not be parsed - the data format is not canonical.')

    return aa_num, aa_typ, pdb_id, chemsh


# DIV: 61132343332a216c8f0ef4
def _textscan_line(data_line: str, literal: str, field_types: str) -> list[list]:
    """Reads one line as textscan does with a space delimiter, multiple delimiters as one.

    Parameters
    ----------
    data_line : str
        The line to read.

    literal : str
        Text the format opens with, empty when there is none.

    field_types : str
        One character per field, 'f' for %f and 's' for %s.

    Returns
    -------
    parsed_string : list of list
        One list per field, holding every value read for that field. The
        format is recycled until a field cannot be read or the line ends,
        so a list is empty when the line stopped before its field, and
        holds several values when the line outlasted the format.
    """

    # Get the output started
    parsed_string: list[list] = [[] for _ in field_types]
    position = 0

    # Recycle the format until the line stops it
    while True:
        # The literal has to be there, and nothing has to separate it from what follows
        if literal:
            position = position + len(data_line[position:]) - len(data_line[position:].lstrip(_SKIPPED_CHARS))
            if not data_line.startswith(literal, position):
                return parsed_string
            position = position + len(literal)

        # Read each field in turn
        for cell, field_type in zip(parsed_string, field_types):
            position = position + len(data_line[position:]) - len(data_line[position:].lstrip(_SKIPPED_CHARS))
            if position == len(data_line):
                return parsed_string

            # A number ends at the first character that cannot extend it
            if field_type == 'f':
                number = _REAL_NUMBER_RX.match(data_line, position)
                if number is None:
                    return parsed_string
                cell.append(float(number.group(0).lower().replace('d', 'e')))
                position = number.end()

            # A string ends at the delimiter, a tab does not end it
            else:
                string_end = data_line.find(' ', position)
                string_end = len(data_line) if string_end < 0 else string_end
                cell.append(data_line[position:string_end])
                position = string_end


def _keep_integer(value: float) -> int | float:
    """A whole number as an int, anything else unchanged.

    Parameters
    ----------
    value : float
        A number read by textscan's %f.

    Returns
    -------
    value : int or float
        The same number.
    """

    # NaN and infinities are not whole numbers
    return int(value) if value.is_integer() else value


def _grumble(bmrb_file_name: str) -> None:
    """Input validation for read_bmrb."""
    if not isinstance(bmrb_file_name, str):
        raise ValueError('bmrb_file_name must be a character string.')
