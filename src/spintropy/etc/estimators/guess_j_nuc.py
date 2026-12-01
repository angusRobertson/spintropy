"""
RNA assignments of J-couplings from literature values and Karplus
curves. Syntax:

    jmatrix = guess_j_nuc(nuc_num, nuc_typ, pdb_id, coords)

Parameters:

    nuc_num   - a vector of nucleotide numbers

    nuc_typ   - a list of nucleotide types

    pdb_id    - a list of PDB atom identifiers

    coords    - a list of coordinate vectors

Outputs:

    jmatrix   - a nested list of J-couplings in Hz

Database nomenclature is as follows:

1. Atoms in the subgraph descriptor are listed alphabetically to make
   the descriptors unique.

2. The four numbers refer to the bonding order, e.g. 1, 3, 2, 4 means
   that the first atom in the descriptor is bonded to the third, which
   is bonded to the second, which is bonded to the fourth. The coupling
   in this case is between atom 1 and atom 4 in the descriptor.

Translated from guess_j_nuc.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ztw1e12@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=Guess_j_nuc.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import dfpt, dihedral, num2str


def _index_database(*rows: tuple[str, object]) -> dict[str, list]:
    """Group coupling-database rows by their descriptor, keeping duplicates."""
    grouped: dict[str, list] = {}
    for key, payload in rows:
        grouped.setdefault(key, []).append(payload)
    return grouped


def guess_j_nuc(
    nuc_num: np.ndarray, nuc_typ: list[str], pdb_id: list[str], coords: list[np.ndarray]
) -> list[list[float | None]]:
    """RNA assignments of J-couplings from literature values and
    Karplus curves.

    Parameters
    ----------
    nuc_num : np.ndarray
        A vector of nucleotide numbers.
    nuc_typ : list of str
        A list of nucleotide types.
    pdb_id : list of str
        A list of PDB atom identifiers.
    coords : list of np.ndarray
        A list of coordinate vectors.

    Returns
    -------
    jmatrix : list of list
        A nested list of J-couplings in Hz (n x n), with ``None`` for
        unassigned entries.

    Notes
    -----
    Database nomenclature:

    1. Atoms in the subgraph descriptor are listed alphabetically.
    2. The four numbers refer to the bonding order, e.g. 1, 3, 2, 4
       means that the first atom is bonded to the third, which is
       bonded to the second, which is bonded to the fourth.

    References
    ----------
    ilya.kuprov@weizmann.ac.il
    ztw1e12@soton.ac.uk (Zenawi Welderufael)
    https://spindynamics.org/wiki/index.php?title=Guess_j_nuc.m
    """
    # Check consistency
    _grumble(nuc_num, nuc_typ, pdb_id, coords)

    n_atoms = len(coords)

    # Preallocate the answer
    jmatrix: list[list[float | None]] = [[None] * n_atoms for _ in range(n_atoms)]

    # Number the atoms
    numbers = np.arange(n_atoms)

    # Determine the connectivity graph
    proxmatrix = np.zeros((n_atoms, n_atoms), dtype=bool)
    for n in range(n_atoms):
        for k in range(n_atoms):
            if np.linalg.norm(coords[n] - coords[k]) < 1.55:
                proxmatrix[n, k] = True

    # Get all connected subgraphs up to size 2
    subgraphs = dfpt(sps.csr_matrix(proxmatrix), 2)

    # Set generic coupling values
    J_NH = -86.0
    J_CN = -20.0
    J_CH = 180.0
    J_CC = 65.0

    # Spec all ordered connected pairs
    pairs_database = _index_database(
        # RNA specific values
        ('C1p_N9', -11.0),
        ('C1p_N1', -12.0),
        ('H1_N1', -95.0),
        ('H3_N3', -91.0),
        ('C6_N1', -7.5),
        ('C4_N3', -10.7),
        ('C4_C5', 65.0),
        ('C5_H5', 176.0),
        ('C8_H8', 216.0),
        ('C6_H6', 185.0),
        ('C5_C6', 67.0),
        ('C2_N3', -19.0),
        ('C2_N1', -19.0),
        ('C4_N9', -20.0),
        ('H41_N4', -86.0),
        ('C4_N4', -20.0),
        ('C8_N9', -11.0),
        ('C1p_H1p', 170.0),
        ('H42_N4', -86.0),
        # Pyridine-type N7 bonds, small and positive (B3LYP/pcJ-2, 9-methyladenine and 9-methylguanine)
        ('C5_N7', 1.9),
        ('C8_N7', 0.4),
        # Generics for the conjugated ring
        ('C2_H2', J_CH),
        ('C6_N6', J_CN),
        ('H61_N6', J_NH),
        ('H62_N6', J_NH),
        ('C2_N2', J_CN),
        ('H21_N2', J_NH),
        ('H22_N2', J_NH),
        # Generics for the sugar ring
        ('C1p_C2p', J_CC),
        ('C2p_H2p', J_CH),
        ('C3p_C4p', J_CC),
        ('C4p_H4p', J_CH),
        ('C4p_C5p', J_CC),
        ('C5p_H5p', J_CH),
        ('C5p_H5pp', J_CH),
        ('C2p_C3p', J_CC),
        ('C3p_H3p', J_CH),
        ('C2p_H2pp', J_CH),
        ('C2p_H2p1', J_CH),
        ('C5p_H5p2', J_CH),
        ('C5p_H5p1', J_CH),
    )

    # Loop over subgraphs - one-bond couplings
    print()
    print('############# ONE-BOND J-COUPLING SUMMARY ###############')

    for n in range(subgraphs.shape[0]):
        # Extract labels, residues and numbers
        sg_idx = np.asarray(subgraphs[n, :].todense()).ravel().nonzero()[0]
        spin_labels = [pdb_id[i] for i in sg_idx]
        spin_numbers = numbers[sg_idx].copy()
        spin_resnames = [nuc_typ[i] for i in sg_idx]
        spin_resnums = nuc_num[sg_idx].copy()

        # Index the spins (sort by label)
        index = sorted(range(len(spin_labels)), key=lambda i: spin_labels[i])
        spin_labels = [spin_labels[i] for i in index]
        spin_numbers = spin_numbers[index]
        spin_resnames = [spin_resnames[i] for i in index]
        spin_resnums = spin_resnums[index]

        # Consult the database
        if len(spin_labels) == 1:
            print(f'WARNING: solitary spin detected, {spin_resnames[0]}({num2str(spin_resnums[0])}):{spin_labels[0]}')
        else:
            spec_key = f'{spin_labels[0]}_{spin_labels[1]}'
            if spec_key not in pairs_database:
                print(
                    f'WARNING: unknown atom pair or unphysical proximity, '
                    f'{spec_key} in residues {spin_resnames[0]}({num2str(spin_resnums[0])}), '
                    f'{spin_resnames[1]}({num2str(spin_resnums[1])})'
                )
            else:
                # Complain if multiple records found
                records = pairs_database[spec_key]
                if len(records) > 1:
                    raise ValueError(f'{spec_key} coupling has been specified multiple times in the coupling database.')

                j_val = records[0]
                jmatrix[spin_numbers[0]][spin_numbers[1]] = j_val
                la = f'{spin_resnames[0]}({num2str(spin_resnums[0])}):{spin_labels[0]}'
                lb = f'{spin_resnames[1]}({num2str(spin_resnums[1])}):{spin_labels[1]}'
                print(f'Estimated one-bond J-coupling from {la:<19} to {lb:<19} {j_val:>6.1f} Hz')

    # Get all connected subgraphs up to size 3
    subgraphs = dfpt(sps.csr_matrix(proxmatrix), 3)

    # Set generic coupling values
    J_CCC = -1.2
    J_CCH = 0.0
    J_CCN = -7.0
    J_NCN = 0.0
    J_NCH = 0.0
    J_CNH = 0.0
    J_CNC = 0.0
    J_HCH = -12.0
    J_HNH = 10.0

    # Spec all ordered connected triples (sorted atoms, bonding order, coupling)
    # Format: key -> (bond_order_tuple, coupling_value)
    triples_database = _index_database(
        # Backbone data
        ('C4p_C5p_H5p', ((0, 1, 2), -5.5)),
        ('C4p_C5p_H5pp', ((0, 1, 2), 2.0)),
        ('C4p_C5p_H4p', ((2, 0, 1), 5.5)),
        ('C2p_C3p_H3p', ((0, 1, 2), 2.3)),
        ('C2p_C3p_H2p', ((1, 0, 2), -2.3)),
        # Conjugated ring
        ('C4_C5_C6', ((0, 1, 2), 9.5)),
        ('C4_C8_N9', ((0, 2, 1), 8.0)),
        ('C2_C4_N3', ((0, 2, 1), 10.0)),
        ('C8_H8_N9', ((1, 0, 2), -8.0)),
        ('C8_H8_N7', ((1, 0, 2), -11.0)),
        ('C2_H2_N1', ((1, 0, 2), -15.0)),
        ('C2_H2_N3', ((1, 0, 2), -15.0)),
        # Generic conjugated ring
        ('C6_N1_N6', ((1, 0, 2), J_NCN)),
        ('C2_N1_N3', ((1, 0, 2), J_NCN)),
        ('C2_C6_N1', ((0, 2, 1), J_CNC)),
        ('C4_C5_N3', ((1, 0, 2), J_CCN)),
        ('C4_N3_N9', ((1, 0, 2), J_NCN)),
        ('C1p_C4_N9', ((0, 2, 1), J_CNC)),
        ('C4_C5_N9', ((1, 0, 2), J_CCN)),
        ('C5_C6_N6', ((0, 1, 2), J_CCN)),
        ('C5_C8_N7', ((0, 2, 1), J_CNC)),
        ('C4_C5_N7', ((0, 1, 2), J_CCN)),
        ('C5_C6_N7', ((1, 0, 2), J_CCN)),
        ('C6_H61_N6', ((0, 2, 1), J_CNH)),
        ('C6_H62_N6', ((0, 2, 1), J_CNH)),
        ('C8_N7_N9', ((1, 0, 2), J_NCN)),
        ('C1p_C8_N9', ((1, 2, 0), J_CNC)),
        ('C2_N1_N2', ((1, 0, 2), J_NCN)),
        ('C2_H1_N1', ((0, 2, 1), J_CNH)),
        ('C2_H21_N2', ((0, 2, 1), J_CNH)),
        ('C2_H22_N2', ((0, 2, 1), J_CNH)),
        ('C2_N2_N3', ((2, 0, 1), J_NCN)),
        ('C6_H1_N1', ((0, 2, 1), J_CNH)),
        ('C5_C6_N1', ((0, 1, 2), J_CCN)),
        ('C6_H6_N1', ((2, 0, 1), J_NCH)),
        ('C1p_C2_N1', ((1, 2, 0), J_CNC)),
        ('C4_N3_N4', ((1, 0, 2), J_NCN)),
        ('C4_H41_N4', ((0, 2, 1), J_CNH)),
        ('C4_H42_N4', ((0, 2, 1), J_CNH)),
        ('C4_C5_N4', ((1, 0, 2), J_CCN)),
        ('C5_C6_H6', ((0, 1, 2), J_CCH)),
        ('C1p_C6_N1', ((1, 2, 0), J_CNC)),
        ('C5_C6_H5', ((1, 0, 2), J_CCH)),
        ('C2_H3_N3', ((0, 2, 1), J_CNH)),
        ('C4_H3_N3', ((0, 2, 1), J_CNH)),
        ('C4_C5_H5', ((0, 1, 2), J_CCH)),
        ('C1p_H1p_N9', ((1, 0, 2), J_NCH)),
        ('C1p_C2p_N9', ((1, 0, 2), J_CCN)),
        ('H21_H22_N2', ((0, 2, 1), J_HNH)),
        ('C1p_H1p_N1', ((1, 0, 2), J_NCH)),
        ('C1p_C2p_N1', ((1, 0, 2), J_CCN)),
        ('H41_H42_N4', ((0, 2, 1), J_HNH)),
        ('H61_H62_N6', ((0, 2, 1), J_HNH)),
        # Generic backbone
        ('C1p_C2p_C3p', ((0, 1, 2), J_CCC)),
        ('C1p_C2p_H2p', ((0, 1, 2), J_CCH)),
        ('C2p_C3p_C4p', ((0, 1, 2), J_CCC)),
        ('C3p_C4p_H4p', ((0, 1, 2), J_CCH)),
        ('C3p_C4p_C5p', ((0, 1, 2), J_CCC)),
        ('C3p_C4p_H3p', ((1, 0, 2), J_CCH)),
        ('C5p_H5p_H5pp', ((1, 0, 2), J_HCH)),
        ('C1p_C2p_H1p', ((2, 0, 1), J_CCH)),
        ('C1p_C2p_H2pp', ((2, 1, 0), J_CCH)),
        ('C2p_C3p_H2pp', ((2, 0, 1), J_CCH)),
        ('C2p_C3p_H2p1', ((2, 0, 1), J_CCH)),
        ('C1p_C2p_H2p1', ((0, 1, 2), J_CCH)),
        ('C4p_C5p_H5p2', ((0, 1, 2), J_CCH)),
        ('C4p_C5p_H5p1', ((0, 1, 2), J_CCH)),
        ('C5p_H5p1_H5p2', ((1, 0, 2), J_HCH)),
    )

    # Exception list for four-membered rings
    allowed_collision_list: list[str] = []

    # Loop over subgraphs - two-bond couplings
    print()
    print('############# TWO-BOND J-COUPLING SUMMARY ###############')

    for n in range(subgraphs.shape[0]):
        # Extract labels, residues and numbers
        sg_idx = np.asarray(subgraphs[n, :].todense()).ravel().nonzero()[0]
        spin_labels = [pdb_id[i] for i in sg_idx]
        spin_numbers = numbers[sg_idx].copy()
        spin_resnames = [nuc_typ[i] for i in sg_idx]
        spin_resnums = nuc_num[sg_idx].copy()

        # Index the spins
        index = sorted(range(len(spin_labels)), key=lambda i: spin_labels[i])
        spin_labels = [spin_labels[i] for i in index]
        spin_numbers = spin_numbers[index]
        spin_resnames = [spin_resnames[i] for i in index]
        spin_resnums = spin_resnums[index]

        # Consult the database
        if len(spin_labels) == 1:
            print(f'WARNING: solitary spin detected, {spin_resnames[0]}({num2str(spin_resnums[0])}):{spin_labels[0]}')
        elif len(spin_labels) == 2:
            print(
                f'WARNING: isolated spin pair detected, '
                f'{spin_resnames[0]}:{spin_labels[0]} and '
                f'{spin_resnames[1]}:{spin_labels[1]}'
            )
        else:
            spec_key = f'{spin_labels[0]}_{spin_labels[1]}_{spin_labels[2]}'
            if spec_key not in triples_database:
                print(
                    f'WARNING: unknown atom triple or unphysical proximity, '
                    f'{spec_key} in residues '
                    f'{spin_resnames[0]}({num2str(spin_resnums[0])}), '
                    f'{spin_resnames[1]}({num2str(spin_resnums[1])}), '
                    f'{spin_resnames[2]}({num2str(spin_resnums[2])})'
                )
            else:
                # Complain if multiple records found
                records = triples_database[spec_key]
                if len(records) > 1:
                    raise ValueError(f'{spec_key} coupling has been specified multiple times in the coupling database.')

                # Extract spin numbers
                bond_order, j_val = records[0]
                spin_a = spin_numbers[bond_order[0]]
                spin_b = spin_numbers[bond_order[1]]
                spin_c = spin_numbers[bond_order[2]]

                # Match bonding pattern
                if proxmatrix[spin_a, spin_b] and proxmatrix[spin_b, spin_c]:
                    if jmatrix[spin_a][spin_c] is not None and spec_key not in allowed_collision_list:
                        raise ValueError(
                            f'Atom triple: {spec_key} in amino acids '
                            f'{spin_resnames[0]}({num2str(spin_resnums[0])}), '
                            f'{spin_resnames[1]}({num2str(spin_resnums[1])}), '
                            f'{spin_resnames[2]}({num2str(spin_resnums[2])} '
                            f'collides with other data.'
                        )
                    else:
                        jmatrix[spin_a][spin_c] = j_val

                    la = f'{nuc_typ[spin_a]}({num2str(nuc_num[spin_a])}):{pdb_id[spin_a]}'
                    lc = f'{nuc_typ[spin_c]}({num2str(nuc_num[spin_c])}):{pdb_id[spin_c]}'
                    print(f'Estimated two-bond J-coupling from {la:<19} to {lc:<19} {jmatrix[spin_a][spin_c]:>6.1f} Hz')

    # Get all connected subgraphs up to size 4
    subgraphs = dfpt(sps.csr_matrix(proxmatrix), 4)

    # Remove T-shaped subgraphs
    kill_mask = np.zeros(subgraphs.shape[0], dtype=bool)
    for n in range(subgraphs.shape[0]):
        sg_idx = np.asarray(subgraphs[n, :].todense()).ravel().nonzero()[0]
        sub_prox = proxmatrix[np.ix_(sg_idx, sg_idx)]
        if np.any(np.sum(sub_prox, axis=0) == 4):
            kill_mask[n] = True
    subgraphs = subgraphs[~kill_mask]

    # List of ordered connected quads
    # Format: key -> list of (bond_order, karplus_coeffs)
    quads_database: dict[str, list[tuple[tuple[int, int, int, int], list[float]]]] = {}

    def _add_quad(key: str, a: int, b: int, c: int, d: int, coeffs: list[float]) -> None:
        """Add a quad entry whose bond order is given one-based."""
        if key not in quads_database:
            quads_database[key] = []
        quads_database[key].append(((a - 1, b - 1, c - 1, d - 1), coeffs))

    # Build the quads database, the bond orders written one-based
    _add_quad('C3p_C4p_C5p_H5p', 4, 3, 2, 1, [0, 0, 0])
    _add_quad('C4p_C5p_H4p_H5p', 4, 2, 1, 3, [0, 0, 10.42])
    _add_quad('C3p_C4p_C5p_H5pp', 4, 3, 2, 1, [0, 0, 0])
    _add_quad('C4p_C5p_H4p_H5pp', 4, 2, 1, 3, [0, 0, 8.51])
    _add_quad('C1p_C8_H8_N9', 1, 4, 2, 3, [0, 0, 0])
    _add_quad('C1p_C8_N7_N9', 1, 4, 2, 3, [0, 0, 0])
    _add_quad('C4_C8_H8_N9', 1, 4, 2, 3, [0, 0, 0])
    _add_quad('C5_C8_N7_N9', 4, 2, 3, 1, [0, 0, 0])
    _add_quad('C4_C5_C8_N7', 3, 4, 2, 1, [0, 0, 0])
    _add_quad('C5_C6_C8_N7', 3, 4, 1, 2, [0, 0, 9.0])
    _add_quad('C5_C6_N6_N7', 4, 1, 2, 3, [0, 0, 0])
    _add_quad('C5_C6_N1_N7', 4, 1, 2, 3, [0, 0, 0])
    _add_quad('C4_C5_C6_N6', 1, 2, 3, 4, [0, 0, 0])
    _add_quad('C4_C5_C6_N1', 1, 2, 3, 4, [0, 0, 0])
    _add_quad('C5_C6_H61_N6', 1, 2, 4, 3, [0, 0, 0])
    _add_quad('C5_C6_H62_N6', 1, 2, 4, 3, [0, 0, 0])
    _add_quad('C6_H61_N1_N6', 3, 1, 4, 2, [0, 0, 0])
    _add_quad('C6_H62_N1_N6', 3, 1, 4, 2, [0, 0, 0])
    _add_quad('C2_C6_N1_N6', 1, 3, 2, 4, [0, 0, 0])
    _add_quad('C2_C6_N1_N3', 4, 1, 3, 2, [0, 0, 0])
    _add_quad('C2_C4_H2_N3', 2, 4, 1, 3, [0, 0, 0])
    _add_quad('C2_C6_H2_N1', 3, 1, 4, 2, [0, 0, 0])
    _add_quad('C2_C4_C5_N3', 3, 2, 4, 1, [0, 0, 0])
    _add_quad('C2_C4_N3_N9', 4, 2, 3, 1, [0, 0, 0])
    _add_quad('C4_C5_C6_N3', 3, 2, 1, 4, [0, 0, 0])
    _add_quad('C4_C5_N3_N7', 4, 2, 1, 3, [0, 0, 0])
    _add_quad('C4_C5_C6_N9', 3, 2, 1, 4, [0, 0, 0])
    _add_quad('C4_C8_N3_N9', 3, 1, 4, 2, [0, 0, 0])
    _add_quad('C2_C5_C6_N1', 1, 4, 3, 2, [0, 0, 0])
    _add_quad('C5_C6_H1_N1', 3, 4, 2, 1, [0, 0, 0])
    _add_quad('C2_C6_N1_N2', 4, 1, 3, 2, [0, 0, 0])
    _add_quad('C2_H1_N1_N2', 4, 1, 3, 2, [0, 0, 0])
    _add_quad('C2_H1_N1_N3', 4, 1, 3, 2, [0, 0, 0])
    _add_quad('C2_H21_N2_N3', 4, 1, 3, 2, [0, 0, 0])
    _add_quad('C2_H21_N1_N2', 3, 1, 4, 2, [0, 0, 0])
    _add_quad('C2_C4_N2_N3', 2, 4, 1, 3, [0, 0, 0])
    _add_quad('C1p_C4_C5_N9', 3, 2, 4, 1, [0, 0, 0])
    _add_quad('C1p_C4_N3_N9', 3, 2, 4, 1, [0, 0, 0])
    _add_quad('C1p_C5_C6_N1', 1, 4, 3, 2, [0, 0, 0])
    _add_quad('C2_C6_H6_N1', 1, 4, 2, 3, [0, 0, 0])
    _add_quad('C5_C6_H5_N1', 4, 2, 1, 3, [0, 0, 0])
    _add_quad('C4_C5_C6_H6', 4, 3, 2, 1, [0, 0, 0])
    _add_quad('C5_C6_H5_H6', 4, 2, 1, 3, [0, 0, 7.0])
    _add_quad('C4_C5_C6_N4', 3, 2, 1, 4, [0, 0, 0])
    _add_quad('C4_C5_H5_N3', 3, 2, 1, 4, [0, 0, 0])
    _add_quad('C4_C5_H5_N4', 3, 2, 1, 4, [0, 0, 0])
    _add_quad('C2_H22_N2_N3', 4, 1, 3, 2, [0, 0, 0])
    _add_quad('C4_C5_H41_N4', 2, 1, 4, 3, [0, 0, 0])
    _add_quad('C4_C5_H42_N4', 2, 1, 4, 3, [0, 0, 0])
    _add_quad('C4_H41_N3_N4', 3, 1, 4, 2, [0, 0, 0])
    _add_quad('C4_H42_N3_N4', 3, 1, 4, 2, [0, 0, 0])
    _add_quad('C2_C4_N3_N4', 4, 2, 3, 1, [0, 0, 0])
    _add_quad('C1p_C2_N1_N3', 4, 2, 3, 1, [0, 0, 0])
    _add_quad('C1p_C6_H6_N1', 1, 4, 2, 3, [0, 0, 0])
    _add_quad('C4_C5_H3_N3', 2, 1, 4, 3, [0, 0, 0])
    _add_quad('C2_H3_N1_N3', 2, 4, 1, 3, [0, 0, 0])
    _add_quad('C5_C8_H8_N7', 3, 2, 4, 1, [0, 0, 0])
    _add_quad('C1p_C2p_H2p_N1', 3, 2, 1, 4, [0, 0, 0])
    _add_quad('C1p_C2p_H2p_N9', 3, 2, 1, 4, [0, 0, 0])
    _add_quad('C1p_C2p_C3p_N1', 3, 2, 1, 4, [0, 0, 0])
    _add_quad('C1p_C2p_C3p_N9', 3, 2, 1, 4, [0, 0, 0])
    _add_quad('C2p_C3p_C4p_C5p', 4, 3, 2, 1, [0, 0, 0])
    _add_quad('C3p_C4p_H3p_H4p', 4, 2, 1, 3, [0, 0, 5.79])
    _add_quad('C2p_C3p_C4p_H4p', 4, 3, 2, 1, [0, 0, 0])
    _add_quad('C3p_C4p_C5p_H3p', 3, 2, 1, 4, [0, 0, 0])
    _add_quad('C1p_C2p_C3p_C4p', 4, 3, 2, 1, [0, 0, 0])
    _add_quad('C2p_C3p_H2p_H3p', 4, 2, 1, 3, [0, 0, 0])
    _add_quad('C1p_C2p_C3p_H3p', 4, 3, 2, 1, [0, 0, 0])
    _add_quad('C2p_C3p_C4p_H2p', 3, 2, 1, 4, [0, 0, 0])
    _add_quad('C2p_C3p_H2pp_H3p', 3, 1, 2, 4, [0, 0, 5.82])
    _add_quad('C2_C4_N1_N3', 3, 1, 4, 2, [0, 0, 0])
    _add_quad('C1p_C2p_H2pp_N1', 4, 1, 2, 3, [0, 0, 0])
    _add_quad('C1p_C2_C2p_N1', 2, 4, 1, 3, [0, 0, 0])
    _add_quad('C1p_C2p_C6_N1', 3, 4, 1, 2, [0, 0, 0])
    _add_quad('C1p_C2p_C3p_H1p', 4, 1, 2, 3, [0, 0, 0])
    _add_quad('C1p_C2p_H1p_H2pp', 3, 1, 2, 4, [0, 0, 4.05])
    _add_quad('C1p_C2_H1p_N1', 2, 4, 1, 3, [0, 0, 0])
    _add_quad('C1p_C6_H1p_N1', 2, 4, 1, 3, [0, 0, 0])
    _add_quad('C2p_C3p_C4p_H2pp', 4, 1, 2, 3, [0, 0, 0])
    _add_quad('C2_H22_N1_N2', 3, 1, 4, 2, [0, 0, 0])
    _add_quad('C4_C5_C8_N9', 3, 4, 1, 2, [0, 0, 0])
    _add_quad('C4_C5_N7_N9', 4, 1, 2, 3, [0, 0, 0])
    _add_quad('C1p_C2p_H2pp_N9', 4, 1, 2, 3, [0, 0, 0])
    _add_quad('C1p_C2p_C8_N9', 3, 4, 1, 2, [0, 0, 0])
    _add_quad('C1p_C2p_C4_N9', 3, 4, 1, 2, [0, 0, 0])
    _add_quad('C1p_C8_H1p_N9', 2, 4, 1, 3, [0, 0, 0])
    _add_quad('C1p_C4_H1p_N9', 2, 4, 1, 3, [0, 0, 0])
    _add_quad('C4_C8_N7_N9', 3, 2, 4, 1, [0, 0, 0])
    _add_quad('C2p_C3p_H2p1_H3p', 4, 2, 1, 3, [0, 0, 0])
    _add_quad('C1p_C2p_H2p1_N1', 3, 2, 1, 4, [0, 0, 0])
    _add_quad('C1p_C2p_H1p_H2p1', 3, 1, 2, 4, [0, 0, 4.05])
    _add_quad('C2p_C3p_C4p_H2p1', 3, 2, 1, 4, [0, 0, 0])
    _add_quad('C3p_C4p_C5p_H5p2', 4, 3, 2, 1, [0, 0, 0])
    _add_quad('C3p_C4p_C5p_H5p1', 4, 3, 2, 1, [0, 0, 0])
    _add_quad('C4p_C5p_H4p_H5p2', 4, 2, 1, 3, [0, 0, 10.42])
    _add_quad('C1p_C2p_H2p1_N9', 3, 2, 1, 4, [0, 0, 0])
    _add_quad('C4p_C5p_H4p_H5p1', 4, 2, 1, 3, [0, 0, 10.42])

    # Exception list for five-membered rings
    allowed_collision_list_q = ['C4_C5_C6_N1', 'C4_C5_N7_N9', 'C1p_C4_H1p_N9']

    # Loop over subgraphs - three-bond couplings
    print()
    print('############# THREE-BOND J-COUPLING SUMMARY ###############')

    for n in range(subgraphs.shape[0]):
        # Extract labels, residues and numbers
        sg_idx = np.asarray(subgraphs[n, :].todense()).ravel().nonzero()[0]
        spin_labels = [pdb_id[i] for i in sg_idx]
        spin_numbers = numbers[sg_idx].copy()
        spin_resnames = [nuc_typ[i] for i in sg_idx]
        spin_resnums = nuc_num[sg_idx].copy()

        # Index the spins
        index = sorted(range(len(spin_labels)), key=lambda i: spin_labels[i])
        spin_labels = [spin_labels[i] for i in index]
        spin_numbers = spin_numbers[index]
        spin_resnames = [spin_resnames[i] for i in index]
        spin_resnums = spin_resnums[index]

        # Consult the database
        if len(spin_labels) == 1:
            print(f'WARNING: solitary spin detected, {spin_resnames[0]}({num2str(spin_resnums[0])}):{spin_labels[0]}')
        elif len(spin_labels) == 2:
            print(
                f'WARNING: isolated spin pair detected, '
                f'{spin_resnames[0]}({num2str(spin_resnums[0])}):{spin_labels[0]} and '
                f'{spin_resnames[1]}({num2str(spin_resnums[1])}):{spin_labels[1]}'
            )
        elif len(spin_labels) == 3:
            print(
                f'WARNING: isolated spin triad detected, '
                f'{spin_resnames[0]}({num2str(spin_resnums[0])}):{spin_labels[0]}, '
                f'{spin_resnames[1]}({num2str(spin_resnums[1])}):{spin_labels[1]} and '
                f'{spin_resnames[2]}({num2str(spin_resnums[2])}):{spin_labels[2]}'
            )
        else:
            spec_key = f'{spin_labels[0]}_{spin_labels[1]}_{spin_labels[2]}_{spin_labels[3]}'

            if spec_key not in quads_database:
                print(
                    f'WARNING: unknown atom quad or unphysical proximity, '
                    f'{spec_key} in residues '
                    f'{spin_resnames[0]}({num2str(spin_resnums[0])}), '
                    f'{spin_resnames[1]}({num2str(spin_resnums[1])}), '
                    f'{spin_resnames[2]}({num2str(spin_resnums[2])}), '
                    f'{spin_resnames[3]}({num2str(spin_resnums[3])})'
                )
            else:
                # Complain if multiple records found
                entries = quads_database[spec_key]
                if len(entries) > 1:
                    raise ValueError(f'{spec_key} coupling has been specified multiple times in the coupling database.')

                # Extract spin numbers
                bond_order, karplus = entries[0]
                spin_a = spin_numbers[bond_order[0]]
                spin_b = spin_numbers[bond_order[1]]
                spin_c = spin_numbers[bond_order[2]]
                spin_d = spin_numbers[bond_order[3]]

                # Get Karplus coefficients
                A_k, B_k, C_k = karplus

                # Get dihedral angle
                theta = dihedral(coords[spin_a], coords[spin_b], coords[spin_c], coords[spin_d])

                # Assign the J-coupling
                if jmatrix[spin_a][spin_d] is not None and spec_key not in allowed_collision_list_q:
                    raise ValueError(
                        f'atom quad: {spec_key} in residues '
                        f'{spin_resnames[0]}({num2str(spin_resnums[0])}), '
                        f'{spin_resnames[1]}({num2str(spin_resnums[1])}), '
                        f'{spin_resnames[2]}({num2str(spin_resnums[2])}), '
                        f'{spin_resnames[3]}({num2str(spin_resnums[3])}) '
                        f'collides with other data.'
                    )
                else:
                    jmatrix[spin_a][spin_d] = (
                        A_k * np.cos(np.deg2rad(theta)) ** 2 + B_k * np.cos(np.deg2rad(theta)) + C_k
                    )

                la = f'{nuc_typ[spin_a]}({num2str(nuc_num[spin_a])}):{pdb_id[spin_a]}'
                ld = f'{nuc_typ[spin_d]}({num2str(nuc_num[spin_d])}):{pdb_id[spin_d]}'
                print(f'Estimated three-bond J-coupling from {la:<19} to {ld:<19} {jmatrix[spin_a][spin_d]:>6.1f} Hz')

    return jmatrix


def _grumble(nuc_num: np.ndarray, nuc_typ: list[str], pdb_id: list[str], coords: list[np.ndarray]) -> None:
    """Consistency enforcement."""
    if not isinstance(nuc_num, np.ndarray) or not np.issubdtype(nuc_num.dtype, np.number):
        raise ValueError('nuc_num must be a vector of positive integers.')
    if not isinstance(nuc_typ, list):
        raise ValueError('nuc_typ must be a cell array of strings.')
    if not isinstance(pdb_id, list):
        raise ValueError('pdb_id must be a cell array of strings.')
    if not isinstance(coords, list):
        raise ValueError('coords must be a cell array of 3-vectors.')
    if not (len(nuc_num) == len(nuc_typ) == len(pdb_id) == len(coords)):
        raise ValueError('all four inputs must have the same number of elements.')
