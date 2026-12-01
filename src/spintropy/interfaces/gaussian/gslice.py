"""
Slices a Gaussian geometry scan log into property calculation
inputs at the energy minimum geometries. The function reads a log file
and a header file, then produces Gaussian input files for property
calculations at each stationary point geometry.

Syntax:

    output_files = gslice(log_file, header_file, output_dir)

Parameters:

    log_file     - the relaxed geometry scan log

    header_file  - a text file containing the property
                   calculation header

    output_dir   - directory for the .gjf inputs, '.' by default

Outputs:

    output_files - list of paths to the Gaussian input files

Translated from gslice.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=gslice.m

"""

from __future__ import annotations


import numpy as np
from pathlib import Path

from spintropy import num2str


# Periodic table of element symbols
# fmt: off
_PERIODIC_TABLE = [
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


def gslice(log_file: str, header_file: str, output_dir: str = '.') -> list[str]:
    """Slice a Gaussian geometry scan log into property calculation inputs.

    Parameters
    ----------
    log_file : str
        Path to the relaxed geometry scan log file.
    header_file : str
        Path to the text file containing the Gaussian input header.
    output_dir : str
        Directory for the output .gjf files. Defaults to '.'.

    Returns
    -------
    output_files : list of str
        List of paths to the generated Gaussian input files.
    """

    # Read the log file
    with open(log_file, 'r') as f:
        g03_output = [line.rstrip() for line in f.readlines()]

    # Locate the stationary point reports
    minima = []
    for n in range(len(g03_output)):
        if g03_output[n].strip() == '-- Stationary point found.':
            minima.append(n)
    print(f'slice: {num2str(len(minima))} stationary point flags found.')

    # Locate standard orientation entry points
    std_geom_start = []
    for n in minima:
        for k in range(n, -1, -1):
            if g03_output[k].strip() == 'Standard orientation:':
                std_geom_start.append(k + 5)
                break
    print(f'slice: {num2str(len(std_geom_start))} standard orientation headers located.')

    # Locate standard orientation end points
    std_geom_end = []
    for n in std_geom_start:
        for k in range(n, len(g03_output)):
            if g03_output[k].strip() == '---------------------------------------------------------------------':
                std_geom_end.append(k - 1)
                break
    print(f'slice: {num2str(len(std_geom_start))} standard orientation footers located.')

    # Read the standard orientations
    coord_blocks = []
    for n in range(len(std_geom_start)):
        nrows = std_geom_end[n] - std_geom_start[n] + 1
        block = np.zeros((nrows, 6))
        for k in range(std_geom_start[n], std_geom_end[n] + 1):
            vals = [float(v) for v in g03_output[k].split()]
            block[k - std_geom_start[n], : len(vals)] = vals
        coord_blocks.append(block)

    # Read the header
    with open(header_file, 'r') as f:
        header = [line.rstrip() for line in f.readlines()]

    # Write the inputs
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    output_files = []
    for n in range(len(coord_blocks)):
        fname = out_dir / f'g16_input_{num2str(n + 1)}.gjf'
        with open(fname, 'w') as fout:
            for hline in header:
                fout.write(hline + '\n')
            for k in range(coord_blocks[n].shape[0]):
                # A ghost, dummy or translation-vector row has no entry in the table
                atom_z = coord_blocks[n][k, 1]
                if (atom_z < 1) or (atom_z != int(atom_z)):
                    raise ValueError('Array indices must be positive integers or logical values.')
                if atom_z > len(_PERIODIC_TABLE):
                    raise ValueError(
                        'Index exceeds the number of array elements. Index must not exceed '
                        + num2str(len(_PERIODIC_TABLE))
                        + '.'
                    )
                symbol = _PERIODIC_TABLE[int(atom_z) - 1]
                coords = coord_blocks[n][k, 3:6]
                # Right-justify each coordinate cell to the widest, as num2str does with a format
                coordinate_cells = [f'{value + 0.0:.8f}  ' for value in coords]
                cell_width = max(len(cell) for cell in coordinate_cells)
                coordinate_text = ''.join(cell.rjust(cell_width) for cell in coordinate_cells).strip()
                fout.write(f'{symbol}       {coordinate_text}\n')
            fout.write('\n')
        output_files.append(str(fname))

    return output_files
