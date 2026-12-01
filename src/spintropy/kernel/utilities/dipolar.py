"""
Computes dipolar couplings in the presence or absence of periodic
boundary conditions. This is an auxiliary function of Spinach ker-
nel, direct calls are discouraged. Use xyz2dd and xyz2hfc to con-
vert Cartesian coordinates into dipolar and hyperfine couplings
respectively. Syntax:

    spin_system = dipolar(spin_system)

Parameters:

    spin_system   - Spinach data object containing infor-
                    mation about chemical subsystems, ato-
                    mic coordinates, and periodic bounda-
                    ry conditions

Outputs:

    spin_system   - Spinach data object with the interac-
                    tion arrays updated with dipolar and
                    hyperfine coupling information

Translated from dipolar.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=dipolar.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import report, num2str


def dipolar(spin_system: dict) -> dict:
    """Computes dipolar couplings and updates the spin system object.

    Calculates point-dipole dipolar coupling matrices between all
    spin pairs within the proximity cutoff distance, accounting for
    periodic boundary conditions if specified.

    Parameters
    ----------
    spin_system : dict
        Spinach data object containing chemical subsystem, coordinate,
        and periodic boundary information.

    Returns
    -------
    dict
        Updated spin system object with dipolar coupling matrices
        added to the interaction arrays.
    """

    # Check consistency
    _grumble(spin_system)

    # Report to the user
    report(
        spin_system,
        'dipolar interaction distance threshold: ' + num2str(spin_system['tols']['prox_cutoff']) + ' Angstrom.',
    )
    report(spin_system, 'running dipolar interaction network analysis...')

    nspins = spin_system['comp']['nspins']

    # Preallocate distance vector array
    distvects = [[None] * nspins for _ in range(nspins)]

    # Loop over chemical species
    for m in range(len(spin_system['chem']['parts'])):
        # Extract the spin list
        spin_list = spin_system['chem']['parts'][m]

        # Loop over atom pairs
        for n in spin_list:
            for k in spin_list:
                # Only proceed if coordinates are specified
                if (
                    spin_system['inter']['coordinates'][n] is not None
                    and spin_system['inter']['coordinates'][k] is not None
                    and n != k
                ):
                    coord_n = np.asarray(spin_system['inter']['coordinates'][n], dtype=float)
                    coord_k = np.asarray(spin_system['inter']['coordinates'][k], dtype=float)

                    # Determine possible distance vectors from n to k
                    pbc = spin_system['inter']['pbc']

                    if pbc is None or len(pbc) == 0:
                        # Compute the distance vector for standalone system
                        dv = (coord_k - coord_n).reshape(1, 3)

                    elif len(pbc) == 1:
                        # Compute distance vectors with 1D periodic boundary
                        dd_ncells = spin_system['tols']['dd_ncells']
                        nvecs = 2 * dd_ncells + 1
                        dv = np.zeros((nvecs, 3))
                        linear_index = 0
                        for p in range(-dd_ncells, dd_ncells + 1):
                            dv[linear_index, :] = coord_k + p * np.asarray(pbc[0], dtype=float) - coord_n
                            linear_index += 1

                    elif len(pbc) == 2:
                        # Compute distance vectors with 2D periodic boundary
                        dd_ncells = spin_system['tols']['dd_ncells']
                        nvecs = (2 * dd_ncells + 1) ** 2
                        dv = np.zeros((nvecs, 3))
                        linear_index = 0
                        for p in range(-dd_ncells, dd_ncells + 1):
                            for q in range(-dd_ncells, dd_ncells + 1):
                                dv[linear_index, :] = (
                                    coord_k
                                    + p * np.asarray(pbc[0], dtype=float)
                                    + q * np.asarray(pbc[1], dtype=float)
                                    - coord_n
                                )
                                linear_index += 1

                    elif len(pbc) == 3:
                        # Compute distance vectors with 3D periodic boundary
                        dd_ncells = spin_system['tols']['dd_ncells']
                        nvecs = (2 * dd_ncells + 1) ** 3
                        dv = np.zeros((nvecs, 3))
                        linear_index = 0
                        for p in range(-dd_ncells, dd_ncells + 1):
                            for q in range(-dd_ncells, dd_ncells + 1):
                                for r in range(-dd_ncells, dd_ncells + 1):
                                    dv[linear_index, :] = (
                                        coord_k
                                        + p * np.asarray(pbc[0], dtype=float)
                                        + q * np.asarray(pbc[1], dtype=float)
                                        + r * np.asarray(pbc[2], dtype=float)
                                        - coord_n
                                    )
                                    linear_index += 1

                    else:
                        # Complain and bomb out
                        raise ValueError('PBC translation vector array has invalid dimensions.')

                    # Compute distances for all vectors
                    distances = np.sqrt(np.sum(dv**2, axis=1))

                    # Ignore distance vectors longer than the threshold
                    prox_cutoff = spin_system['tols']['prox_cutoff']
                    mask = distances < prox_cutoff
                    dv = dv[mask, :]
                    distances = distances[mask]

                    # Detect atomic collisions
                    if np.any(distances < 0.5):
                        # Bomb out for distances closer than 0.5 Angstrom
                        raise ValueError(
                            'collision detected between spin '
                            + num2str(n + 1)
                            + ' and spin '
                            + num2str(k + 1)
                            + ' or their PBC images.'
                        )

                    # Assign the cell array
                    if dv.size > 0:
                        distvects[n][k] = dv

    # Get proximity matrix
    prox_data = np.array([[0 if distvects[i][j] is None else 1 for j in range(nspins)] for i in range(nspins)])
    spin_system['inter']['proxmatrix'] = sps.csc_matrix(prox_data)

    # Find interacting atom pairs
    prox_coo = spin_system['inter']['proxmatrix'].tocoo()
    rows = prox_coo.row
    cols = prox_coo.col

    # Report to the user
    report(
        spin_system,
        'found '
        + num2str(len(rows) // 2)
        + ' spin pair(s) with distance under the threshold of '
        + num2str(spin_system['tols']['prox_cutoff'])
        + ' Angstrom.',
    )

    # Physical constants
    hbar = spin_system['tols']['hbar']
    mu0 = spin_system['tols']['mu0']

    # Loop over interacting atom pairs
    for idx in range(len(rows)):
        n_row = rows[idx]
        n_col = cols[idx]

        # Loop over PBC directions
        dv_pair = distvects[n_row][n_col]
        for vec_idx in range(dv_pair.shape[0]):
            # Get the distance
            distance = np.linalg.norm(dv_pair[vec_idx, :])

            # Get the unit vector
            ort = dv_pair[vec_idx, :] / distance

            # Compute the dipolar interaction prefactor
            # (0.5 due to double counting)
            gammas = spin_system['inter']['gammas']
            prefactor = 0.5 * gammas[n_row] * gammas[n_col] * hbar * mu0 / (4.0 * np.pi * (distance * 1e-10) ** 3)

            # Compute the dipolar coupling matrix
            d_mat = prefactor * np.array(
                [
                    [1.0 - 3.0 * ort[0] * ort[0], -3.0 * ort[0] * ort[1], -3.0 * ort[0] * ort[2]],
                    [-3.0 * ort[1] * ort[0], 1.0 - 3.0 * ort[1] * ort[1], -3.0 * ort[1] * ort[2]],
                    [-3.0 * ort[2] * ort[0], -3.0 * ort[2] * ort[1], 1.0 - 3.0 * ort[2] * ort[2]],
                ]
            )

            # Optional approximate spin-orbit correction
            if 'sodd' in spin_system['sys']['enable']:
                ddscal_row = np.asarray(spin_system['inter']['zeeman']['ddscal'][n_row])
                ddscal_col = np.asarray(spin_system['inter']['zeeman']['ddscal'][n_col])
                d_mat = ddscal_row.T @ d_mat @ ddscal_col

            # Clean up numerical noise
            d_mat = d_mat - np.eye(3) * np.trace(d_mat) / 3.0

            # Add to the total
            coupling_matrix = spin_system['inter']['coupling']['matrix']
            if coupling_matrix[n_row][n_col] is None:
                coupling_matrix[n_row][n_col] = d_mat
            else:
                coupling_matrix[n_row][n_col] = coupling_matrix[n_row][n_col] + d_mat

    return spin_system


def _grumble(spin_system: dict) -> None:
    """Consistency enforcement for dipolar inputs.

    Parameters
    ----------
    spin_system : dict
        Must contain 'comp', 'inter', 'chem', and 'tols' fields.
    """

    # Check that the required fields exist
    required_fields = ['comp', 'inter', 'chem', 'tols']
    for field in required_fields:
        if field not in spin_system:
            raise ValueError('spin_system object is missing essential information.')
