"""
Guesses a reasonable amide bond 15N CSA tensor anisotropy, and a
reasonable 13C=O tensor anisotropy, given a local protein geome-
try. The tensors are oriented roughly according to

        https://doi.org/10.1007/s10858-006-9037-6
        https://doi.org/10.1021/ja00083a028
        https://doi.org/10.1021/ja042863o

Proline is not currently handled, amino acids are assumed to be
numbered from N-terminus to C-terminus. Syntax:

    CSAs = guess_csa_pro(aa_nums, pdb_ids, coords, options)

Parameters:

    aa_nums   - a vector of amino acid numbers

    pdb_ids   - a list of PDB atom identifiers

    coords    - a list of coordinate vectors

    options['nh_csa'] - 'tcb' (default) for Tjandra, Curtis,
                        and Bodenhausen, 'bax' for Cornilescu
                        and Bax, and 'pol' for Case, Polenova
                        and Gronenborn eigenvalues and orien-
                        tations of the CSA tensors

Outputs:

    CSAs - a list of 3x3 CSA tensors in ppm, with
           None wherever no tensor is assigned

Note: these CSAs are very approximate. For accurate relaxation
      analysis you must supply your own tensors.

Note: this is an auxiliary function that is called by protein(),
      the protein import module. Direct calls are discouraged.

Translated from guess_csa_pro.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=Guess_csa_pro.m

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, num2str


def _grumble(aa_nums: np.ndarray, pdb_ids: list[str], coords: list[np.ndarray | None], options: dict) -> None:
    """Consistency enforcement."""
    if not isinstance(aa_nums, np.ndarray) or not np.issubdtype(aa_nums.dtype, np.number):
        raise ValueError('aa_nums must be a vector of integers.')
    if not isinstance(pdb_ids, list):
        raise ValueError('pdb_ids must be a list of character strings.')
    if not isinstance(coords, list):
        raise ValueError('coords must be a list of 3-vectors.')
    if len(aa_nums) != len(pdb_ids) or len(pdb_ids) != len(coords):
        raise ValueError('the input parameters must have the same number of elements.')
    if not isinstance(options.get('nh_csa'), str) or options['nh_csa'] not in ('tcb', 'bax', 'pol'):
        raise ValueError("options['nh_csa'] must be 'tcb', 'bax', or 'pol'.")


@add_citation('Burton2006', 'Backbone 15N CSA tensor orientations')
@add_citation('Lumsden1994', 'Amide carbonyl chemical shift tensors')
@add_citation('Loth2005', 'Protein backbone CSA tensor estimates')
def guess_csa_pro(
    aa_nums: np.ndarray, pdb_ids: list[str], coords: list[np.ndarray | None], options: dict | None = None
) -> list[np.ndarray | None]:
    """Guesses reasonable amide bond 15N CSA tensor anisotropy, and a
    reasonable 13C=O tensor anisotropy, given a local protein geometry.

    The tensors are oriented roughly according to:

    - https://doi.org/10.1007/s10858-006-9037-6
    - https://doi.org/10.1021/ja00083a028
    - https://doi.org/10.1021/ja042863o

    Parameters
    ----------
    aa_nums : np.ndarray
        Vector of amino acid numbers.
    pdb_ids : list of str
        PDB atom identifiers.
    coords : list of np.ndarray or None
        Coordinate vectors (3-element arrays).
    options : dict, optional
        Options dictionary. Supported key: ``'nh_csa'`` with values
        ``'bax'``, ``'tcb'`` (default), or ``'pol'``.

    Returns
    -------
    CSAs : list of np.ndarray or None
        CSA tensors for each atom, ``None`` where not assigned.

    Notes
    -----
    Proline is not currently handled, amino acids are assumed to be
    numbered from N-terminus to C-terminus. These CSAs are very
    approximate. For accurate relaxation analysis you must supply
    your own tensors.

    This is an auxiliary function that is called by the protein
    import module. Direct calls are discouraged.

    References
    ----------
    ilya.kuprov@weizmann.ac.il
    https://spindynamics.org/wiki/index.php?title=Guess_csa_pro.m
    """
    # Set default options on a copy, which the caller's dict never sees
    options = {} if options is None else dict(options)
    if 'nh_csa' not in options:
        options['nh_csa'] = 'tcb'

    # Check consistency
    _grumble(aa_nums, pdb_ids, coords, options)

    # Preallocate CSA array
    n_atoms = len(pdb_ids)
    CSAs: list[np.ndarray | None] = [None] * n_atoms

    # Number the atoms
    numbers = np.arange(n_atoms)

    # Loop over amino acids - assign amide nitrogen CSAs
    for n in range(1, int(np.max(aa_nums))):
        mask_n = aa_nums == n
        mask_n1 = aa_nums == (n + 1)

        ids_n = [pdb_ids[i] for i in range(n_atoms) if mask_n[i]]
        ids_n1 = [pdb_ids[i] for i in range(n_atoms) if mask_n1[i]]

        if 'C' in ids_n and 'N' in ids_n1 and 'H' in ids_n1:
            # Get C coordinates
            local_coords_n = [coords[i] for i in range(n_atoms) if mask_n[i]]
            local_ids_n = ids_n
            c_idx = local_ids_n.index('C')
            C = local_coords_n[c_idx].ravel()

            # Get N coordinates
            local_coords_n1 = [coords[i] for i in range(n_atoms) if mask_n1[i]]
            local_ids_n1 = ids_n1
            n_idx = local_ids_n1.index('N')
            N = local_coords_n1[n_idx].ravel()

            # Get H coordinates
            h_idx = local_ids_n1.index('H')
            H = local_coords_n1[h_idx].ravel()

            # Get the primary directions
            N_CO_vec = C - N
            N_H_vec = H - N

            # Double-check the distances
            if np.linalg.norm(N_CO_vec) > 2.0 or np.linalg.norm(N_H_vec) > 2.0:
                raise ValueError('Amino acid numbering is not sequential.')

            # Make ZZ eigenvector collinear with N-CO bond
            zz_eigvec = N_CO_vec / np.linalg.norm(N_CO_vec)

            # Make YY eigenvector perpendicular to the peptide plane
            yy_eigvec = np.cross(N_CO_vec, N_H_vec)
            yy_eigvec = yy_eigvec / np.linalg.norm(yy_eigvec)

            # Make XX eigenvector perpendicular to the other two
            xx_eigvec = np.cross(yy_eigvec, zz_eigvec)
            xx_eigvec = xx_eigvec / np.linalg.norm(xx_eigvec)

            # Build the eigenvalue matrix
            if options['nh_csa'] == 'bax':
                D = np.diag([-108.0, 62.0, 46.0])
            elif options['nh_csa'] == 'tcb':
                D = np.diag([-125.0, 45.0, 80.0])
            elif options['nh_csa'] == 'pol':
                D = np.diag([-92.4, 34.7, 57.7])
            else:
                raise ValueError('unknown peptide bond CSA option.')

            # Build the eigenvector matrix
            V = np.column_stack([xx_eigvec, yy_eigvec, zz_eigvec])

            # Identify the nitrogen
            local_numbers = numbers[mask_n1]
            local_ids_arr = [pdb_ids[i] for i in range(n_atoms) if mask_n1[i]]
            nitrogen_number = local_numbers[local_ids_arr.index('N')]

            # Compose the tensor
            CSAs[nitrogen_number] = V @ D @ V.T

            # Report to the user
            print(f'Amide nitrogen CSA for residue {num2str(n)} guessed from local geometry.')

        else:
            print(f'CSA GUESS FAILED for the amide nitrogen in residue {num2str(n)}')

    # Loop over amino acids - assign C=O carbon CSAs
    for n in range(1, int(np.max(aa_nums))):
        mask_n = aa_nums == n
        mask_n1 = aa_nums == (n + 1)

        ids_n = [pdb_ids[i] for i in range(n_atoms) if mask_n[i]]
        ids_n1 = [pdb_ids[i] for i in range(n_atoms) if mask_n1[i]]

        if 'C' in ids_n and 'N' in ids_n1 and 'CA' in ids_n:
            # Get C coordinates
            local_coords_n = [coords[i] for i in range(n_atoms) if mask_n[i]]
            local_ids_n = ids_n
            c_idx = local_ids_n.index('C')
            C = local_coords_n[c_idx].ravel()

            # Get N coordinates
            local_coords_n1 = [coords[i] for i in range(n_atoms) if mask_n1[i]]
            local_ids_n1 = ids_n1
            n_idx = local_ids_n1.index('N')
            N = local_coords_n1[n_idx].ravel()

            # Get CA coordinates
            ca_idx = local_ids_n.index('CA')
            CA = local_coords_n[ca_idx].ravel()

            # Get the primary directions
            N_C_vec = C - N
            C_CA_vec = CA - C

            # Double-check the distances
            if np.linalg.norm(N_C_vec) > 2.0 or np.linalg.norm(C_CA_vec) > 2.0:
                raise ValueError('Amino acid numbering is not sequential.')

            # Make XX eigenvector collinear with C-CA bond
            xx_eigvec = C_CA_vec / np.linalg.norm(C_CA_vec)

            # Make ZZ eigenvector perpendicular to the >C=O plane
            zz_eigvec = np.cross(C_CA_vec, N_C_vec)
            zz_eigvec = zz_eigvec / np.linalg.norm(zz_eigvec)

            # Make YY eigenvector perpendicular to the other two
            yy_eigvec = np.cross(xx_eigvec, zz_eigvec)
            yy_eigvec = yy_eigvec / np.linalg.norm(yy_eigvec)

            # Build the eigenvalue matrix
            D = np.diag([70.0, 5.0, -75.0])

            # Build the eigenvector matrix
            V = np.column_stack([xx_eigvec, yy_eigvec, zz_eigvec])

            # Identify the carbon
            local_numbers = numbers[mask_n]
            local_ids_arr = [pdb_ids[i] for i in range(n_atoms) if mask_n[i]]
            carbon_number = local_numbers[local_ids_arr.index('C')]

            # Compose the tensor
            CSAs[carbon_number] = V @ D @ V.T

            # Report to the user
            print(f'Carboxyl carbon CSA for residue {num2str(n)} guessed from local geometry.')

        else:
            print(f'CSA GUESS FAILED for the carboxyl carbon in residue {num2str(n)}')

    # Loop over amino acids - assign H-N proton CSAs
    for n in range(2, int(np.max(aa_nums)) + 1):
        mask_n = aa_nums == n
        mask_nm1 = aa_nums == (n - 1)

        ids_n = [pdb_ids[i] for i in range(n_atoms) if mask_n[i]]
        ids_nm1 = [pdb_ids[i] for i in range(n_atoms) if mask_nm1[i]]

        if 'H' in ids_n and 'N' in ids_n and 'CA' in ids_n and 'C' in ids_nm1:
            # Get C coordinates (from previous residue)
            local_coords_nm1 = [coords[i] for i in range(n_atoms) if mask_nm1[i]]
            c_idx = ids_nm1.index('C')
            C = local_coords_nm1[c_idx].ravel()

            # Get H coordinates
            local_coords_n = [coords[i] for i in range(n_atoms) if mask_n[i]]
            local_ids_n = ids_n
            h_idx = local_ids_n.index('H')
            H = local_coords_n[h_idx].ravel()

            # Get N coordinates
            n_idx = local_ids_n.index('N')
            N = local_coords_n[n_idx].ravel()

            # Get CA coordinates
            ca_idx = local_ids_n.index('CA')
            CA = local_coords_n[ca_idx].ravel()

            # Get the primary directions
            N_H_vec = N - H
            N_CA_vec = N - CA
            N_C_vec = N - C
            H_CA_vec = H - CA

            # Double-check the distances
            if np.linalg.norm(N_H_vec) > 1.2 or np.linalg.norm(N_CA_vec) > 1.6 or np.linalg.norm(N_C_vec) > 1.5:
                raise ValueError('Amino acid numbering is not sequential.')

            # Make YY eigenvector collinear with H-CA direction
            yy_eigvec = H_CA_vec / np.linalg.norm(H_CA_vec)

            # Make XX eigenvector perpendicular to the peptide plane
            xx_eigvec = np.cross(N_CA_vec, N_C_vec)
            xx_eigvec = xx_eigvec / np.linalg.norm(xx_eigvec)

            # Make ZZ eigenvector perpendicular to the other two
            zz_eigvec = np.cross(xx_eigvec, yy_eigvec)
            zz_eigvec = zz_eigvec / np.linalg.norm(zz_eigvec)

            # Build the eigenvalue matrix
            if options['nh_csa'] == 'bax':
                D = np.diag([6.00, 0.00, -6.00])
            elif options['nh_csa'] == 'tcb':
                D = np.diag([7.00, 0.00, -7.00])
            elif options['nh_csa'] == 'pol':
                D = np.diag([6.66, 0.67, -7.33])
            else:
                raise ValueError('unknown peptide bond CSA option.')

            # Build the eigenvector matrix
            V = np.column_stack([xx_eigvec, yy_eigvec, zz_eigvec])

            # Identify the proton
            local_numbers = numbers[mask_n]
            local_ids_arr = [pdb_ids[i] for i in range(n_atoms) if mask_n[i]]
            proton_number = local_numbers[local_ids_arr.index('H')]

            # Compose the tensor
            CSAs[proton_number] = V @ D @ V.T

            # Report to the user
            print(f'Amide proton CSA for residue {num2str(n)} guessed from local geometry.')

        else:
            print(f'CSA GUESS FAILED for the amide proton in residue {num2str(n)}')

    return CSAs
