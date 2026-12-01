"""
Prints spin-spin coupling tensor summary for a
Spinach system.

Syntax:

    summary_couplings(spin_system, header)

Parameters:

    spin_system  - Spinach spin system description object

    header       - a string of text to precede the summary

Outputs:

    this function prints to the console or to the user-specified
    output via the report function

Translated from summary_couplings.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=summary_couplings.m

"""

from __future__ import annotations

import numpy as np

from spintropy import report, mat2sphten, num2str, sphten2mat


def summary_couplings(spin_system: dict, header: str) -> None:
    """Prints the spin-spin coupling tensor summary table."""

    # Check consistency
    _grumble(spin_system, header)

    # Print the summary table
    report(spin_system, header)
    report(
        spin_system,
        '======================================================================================================',
    )
    report(
        spin_system,
        'Spin A  Spin B                     Matrix                      Tr/3         norm[rank1]  norm[rank2]  ',
    )
    report(
        spin_system,
        '------------------------------------------------------------------------------------------------------',
    )

    # Size the grid of coupling tensors
    coupling_matrix = spin_system['inter']['coupling']['matrix']
    nrows = len(coupling_matrix)
    ncols = len(coupling_matrix[0]) if nrows > 0 else 0

    # Take the 2-norm of every coupling tensor, an unassigned slot scoring zero
    # DIV: 49ccafddd6d0816f9a1aa7
    norms = np.zeros((nrows, ncols))
    for a in range(nrows):
        for b in range(ncols):
            tensor = coupling_matrix[a][b]
            if tensor is None:
                continue
            tensor = np.asarray(tensor)
            if tensor.size == 0:
                continue
            norms[a, b] = np.linalg.norm(tensor, 2)

    # Detect significant couplings, walking the mask in column-major order
    # DIV: 8b69ef652c930910318bac
    significant = norms > 2 * np.pi * spin_system['tols']['inter_cutoff']
    rows: list[int] = []
    cols: list[int] = []
    for b in range(ncols):
        for a in range(nrows):
            if significant[a, b]:
                rows.append(a)
                cols.append(b)

    # Loop over significant couplings
    for n in range(len(rows)):
        tensor = np.asarray(coupling_matrix[rows[n]][cols[n]])

        # Get the isotropic part
        iso = np.trace(tensor) / 3

        # Get the first and second rank parts
        _, rank1, rank2 = mat2sphten(tensor)
        rank1 = sphten2mat(None, rank1, None)
        rank2 = sphten2mat(None, None, rank2)

        # Format the three rows of the tensor in Hz with an explicit format
        # specifier; mat2sphten has refused a complex tensor by now
        # DIV: 367bcf4753acb2beaabb90
        row_1 = '{:+10.6e}  {:+10.6e}  {:+10.6e}'.format(*np.real(tensor[0, :] / (2 * np.pi)))
        row_2 = '{:+10.6e}  {:+10.6e}  {:+10.6e}'.format(*np.real(tensor[1, :] / (2 * np.pi)))
        row_3 = '{:+10.6e}  {:+10.6e}  {:+10.6e}'.format(*np.real(tensor[2, :] / (2 * np.pi)))

        # Format the two spin index columns, numbering the spins from one
        # DIV: 2f86d181eb2dd41e3a596c
        spin_a = num2str(rows[n] + 1).ljust(8)
        spin_b = num2str(cols[n] + 1).ljust(8)

        # Format the isotropic part and the two anisotropy norms in Hz
        iso_column = '{:+10.4e}'.format(float(np.real(iso / (2 * np.pi)))).ljust(13)
        rank1_column = '{:+10.4e}'.format(float(np.linalg.norm(rank1, 2) / (2 * np.pi))).ljust(13)
        rank2_column = '{:+10.4e}'.format(float(np.linalg.norm(rank2, 2) / (2 * np.pi))).ljust(13)

        # Do the printing in Hz
        report(spin_system, spin_a + spin_b + row_1)
        report(spin_system, '                ' + row_2 + '    ' + iso_column + rank1_column + rank2_column)
        report(spin_system, '                ' + row_3)

        # Print the break line
        if n < len(rows) - 1:
            report(spin_system, ' ')

    # Close the table
    report(
        spin_system,
        '======================================================================================================',
    )


def _grumble(spin_system: dict, header: str) -> None:
    """Consistency enforcement for summary_couplings inputs."""

    # The spin system must be a dict
    if not isinstance(spin_system, dict):
        raise ValueError('spin_system must be a structure.')

    # The header must be a string
    if not isinstance(header, str):
        raise ValueError('header must be a character string.')
