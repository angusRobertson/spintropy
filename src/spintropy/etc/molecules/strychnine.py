"""
Spin system of strychnine. Isotropic chemical shifts and J-couplings
are taken from "200 and more NMR experiments: a practical course" by
Berger and Braun, except the one-bond C18-H18b coupling, which is
taken from http://dx.doi.org/10.1016/j.jmr.2014.02.003. Coordinates
taken as those of the major conformer of strychnine proposed in
http://dx.doi.org/10.1039/C0CC04114A
Syntax:

    sys, inter = strychnine(spins)

Parameters:

    spins - a list containing the isotopes to
            import, e.g. ['1H','13C']

Outputs:

    sys, inter - Spinach input data structures

Note: 13C-13C J-couplings are not provided - this file is only
      suitable for natural abundance 13C simulations.

Note: CSA tensors are not provided - relaxation theory treatments
      on top of this file would not account for CSA relaxation.

Note: only shifts and coordinates are provided for 15N nuclei.

Translated from strychnine.m

MATLAB implementation author(s):

    ledwards@cbs.mpg.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=strychnine.m

"""

from __future__ import annotations

import numpy as np
from spintropy import add_citation


def _grumble(spins: list[str]) -> None:
    """Consistency enforcement."""
    if not isinstance(spins, list) or not all(isinstance(s, str) for s in spins):
        raise ValueError('spins argument must be a list of character strings.')


@add_citation('Sauri2014', 'Strychnine couplings and shifts data')
@add_citation('Butts2011', 'Strychnine conformer coordinates')
def strychnine(spins: list[str]) -> tuple[dict, dict]:
    """Spin system of strychnine.

    Isotropic chemical shifts and J-couplings are taken from "200 and
    more NMR experiments: a practical course" by Berger and Braun,
    except the one-bond C18-H18b coupling, which is taken from
    http://dx.doi.org/10.1016/j.jmr.2014.02.003. Coordinates taken as
    those of the major conformer of strychnine proposed in
    http://dx.doi.org/10.1039/C0CC04114A

    Parameters
    ----------
    spins : list of str
        Isotopes to import, e.g. ``['1H', '13C']``.

    Returns
    -------
    sys : dict
        Spinach input data structure: spin system descriptor with
        ``'isotopes'`` field.
    inter : dict
        Spinach input data structure: interaction descriptor with
        ``'zeeman'``, ``'coordinates'``, and ``'coupling'`` fields.

    Notes
    -----
    13C-13C J-couplings are not provided -- this file is only suitable
    for natural abundance 13C simulations.

    CSA tensors are not provided -- relaxation theory treatments on top
    of this file would not account for CSA relaxation.

    Only shifts and coordinates are provided for 15N nuclei.

    References
    ----------
    ledwards@cbs.mpg.de
    ilya.kuprov@weizmann.ac.il
    https://spindynamics.org/wiki/index.php?title=strychnine.m
    """
    # Check consistency
    _grumble(spins)

    # Shorthands for human-readable coupling designations
    H1 = 0
    H2 = 1
    H3 = 2
    H4 = 3
    H8 = 4
    H11a = 5
    H11b = 6
    H12 = 7
    H13 = 8
    H14 = 9
    H15a = 10
    H15b = 11
    H16 = 12
    H17a = 13
    H17b = 14
    H18a = 15
    H18b = 16
    H20a = 17
    H20b = 18
    H22 = 19
    H23a = 20
    H23b = 21

    # Hydrogen atoms
    H_isotopes = ['1H'] * 22
    num_h = len(H_isotopes)

    # Proton chemical shifts
    H_zeeman: list[float | None] = [None] * num_h
    H_zeeman[H3] = 7.255
    H_zeeman[H22] = 5.915
    H_zeeman[H2] = 7.098
    H_zeeman[H1] = 7.167
    H_zeeman[H4] = 8.092
    H_zeeman[H12] = 4.288
    H_zeeman[H23b] = 4.066
    H_zeeman[H23a] = 4.148
    H_zeeman[H16] = 3.963
    H_zeeman[H8] = 3.860
    H_zeeman[H20b] = 2.745
    H_zeeman[H20a] = 3.716
    H_zeeman[H18a] = 3.219
    H_zeeman[H18b] = 2.878
    H_zeeman[H13] = 1.276
    H_zeeman[H17a] = 1.890
    H_zeeman[H17b] = 1.890
    H_zeeman[H11a] = 3.132
    H_zeeman[H11b] = 2.670
    H_zeeman[H14] = 3.150
    H_zeeman[H15b] = 1.462
    H_zeeman[H15a] = 2.360

    # Proton J-couplings (upper triangle, num_h x num_h)
    H_coupling: list[list[float | None]] = [[None] * num_h for _ in range(num_h)]
    H_coupling[H3][H4] = 7.90
    H_coupling[H22][H23a] = 7.00
    H_coupling[H22][H23b] = 6.10
    H_coupling[H2][H3] = 7.44
    H_coupling[H2][H4] = 0.98
    H_coupling[H1][H2] = 7.49
    H_coupling[H1][H3] = 1.08
    H_coupling[H1][H4] = 0.23
    H_coupling[H12][H13] = 3.30
    H_coupling[H23a][H23b] = -13.80
    H_coupling[H8][H13] = 10.41
    H_coupling[H20a][H20b] = -14.80
    H_coupling[H20a][H22] = 1.79
    H_coupling[H18a][H18b] = -13.90
    H_coupling[H13][H14] = 3.29
    H_coupling[H17a][H17b] = -13.90
    H_coupling[H17a][H18a] = 5.50
    H_coupling[H17a][H18b] = 7.20
    H_coupling[H17b][H18a] = 3.20
    H_coupling[H17b][H18b] = 10.70
    H_coupling[H11a][H11b] = -17.34
    H_coupling[H11a][H12] = 3.34
    H_coupling[H11b][H12] = 8.47
    H_coupling[H14][H15a] = 4.11
    H_coupling[H14][H15b] = 1.96
    H_coupling[H14][H22] = 0.47
    H_coupling[H14][H20a] = 1.61
    H_coupling[H15a][H15b] = -14.35
    H_coupling[H15a][H16] = 4.33
    H_coupling[H15b][H16] = 2.42

    # Proton coordinates
    H_coordinates: list[np.ndarray | None] = [None] * num_h
    H_coordinates[H1] = np.array([2.7336, -2.8961, -0.4256])
    H_coordinates[H2] = np.array([5.0747, -2.1373, -0.7803])
    H_coordinates[H3] = np.array([5.6630, 0.2547, -0.5015])
    H_coordinates[H4] = np.array([3.9144, 1.9280, 0.1137])
    H_coordinates[H8] = np.array([-0.6004, 0.4789, 1.3185])
    H_coordinates[H11a] = np.array([-0.3262, 4.0926, -0.0781])
    H_coordinates[H11b] = np.array([-0.6863, 3.1492, 1.3616])
    H_coordinates[H12] = np.array([-1.7489, 2.7068, -1.3360])
    H_coordinates[H13] = np.array([-0.0861, 1.0611, -1.5871])
    H_coordinates[H14] = np.array([-2.2234, 0.1869, -2.2835])
    H_coordinates[H15a] = np.array([0.0099, -1.0345, -2.4296])
    H_coordinates[H15b] = np.array([-1.3580, -2.1373, -2.4297])
    H_coordinates[H16] = np.array([0.3886, -2.9088, -0.8537])
    H_coordinates[H17a] = np.array([1.0318, -2.7083, 1.7742])
    H_coordinates[H17b] = np.array([0.6059, -1.1921, 2.5799])
    H_coordinates[H18a] = np.array([-1.2874, -3.1432, 2.3544])
    H_coordinates[H18b] = np.array([-1.7510, -1.4610, 2.0500])
    H_coordinates[H20a] = np.array([-2.9738, -2.8430, -1.0448])
    H_coordinates[H20b] = np.array([-3.4330, -2.5457, 0.6228])
    H_coordinates[H22] = np.array([-4.4597, -0.3928, 0.8115])
    H_coordinates[H23a] = np.array([-3.8532, 1.8278, -1.0768])
    H_coordinates[H23b] = np.array([-4.5333, 1.9818, 0.5498])

    # Carbon and nitrogen atoms, indexed within their own block
    CN_isotopes = [
        '13C',
        '13C',
        '13C',
        '13C',
        '13C',
        '13C',
        '13C',
        '13C',
        '15N',
        '13C',
        '13C',
        '13C',
        '13C',
        '13C',
        '13C',
        '13C',
        '13C',
        '13C',
        '15N',
        '13C',
        '13C',
        '13C',
        '13C',
    ]
    num_cn = len(CN_isotopes)

    # Carbon and nitrogen chemical shifts
    CN_zeeman: list[float | None] = [None] * num_cn
    CN_zeeman[9] = 169.28
    CN_zeeman[8] = 155.00
    CN_zeeman[4] = 142.23
    CN_zeeman[20] = 140.45
    CN_zeeman[5] = 132.72
    CN_zeeman[2] = 128.56
    CN_zeeman[21] = 127.34
    CN_zeeman[1] = 124.20
    CN_zeeman[0] = 122.26
    CN_zeeman[3] = 116.23
    CN_zeeman[11] = 76.85
    CN_zeeman[22] = 64.60
    CN_zeeman[15] = 60.28
    CN_zeeman[7] = 60.10
    CN_zeeman[19] = 52.68
    CN_zeeman[6] = 51.96
    CN_zeeman[17] = 50.35
    CN_zeeman[12] = 48.22
    CN_zeeman[16] = 42.85
    CN_zeeman[10] = 42.48
    CN_zeeman[18] = 35.00
    CN_zeeman[13] = 31.60
    CN_zeeman[14] = 26.84

    # Carbon and nitrogen coordinates
    CN_coordinates: list[np.ndarray | None] = [None] * num_cn
    CN_coordinates[3] = np.array([3.6711, 0.8813, -0.0049])
    CN_coordinates[2] = np.array([4.6363, -0.0692, -0.3529])
    CN_coordinates[1] = np.array([4.3069, -1.4174, -0.5113])
    CN_coordinates[0] = np.array([2.9885, -1.8448, -0.3155])
    CN_coordinates[5] = np.array([2.0128, -0.9131, 0.0231])
    CN_coordinates[4] = np.array([2.3591, 0.4385, 0.1719])
    CN_coordinates[7] = np.array([0.0012, 0.3360, 0.4149])
    CN_coordinates[6] = np.array([0.5532, -1.1283, 0.3650])
    CN_coordinates[8] = np.array([1.2080, 1.1956, 0.4953])
    CN_coordinates[16] = np.array([0.3655, -1.8391, 1.7302])
    CN_coordinates[17] = np.array([-1.0998, -2.2803, 1.7028])
    CN_coordinates[18] = np.array([-1.3733, -2.6144, 0.2962])
    CN_coordinates[15] = np.array([-0.2694, -2.0788, -0.5579])
    CN_coordinates[14] = np.array([-0.8203, -1.4052, -1.8175])
    CN_coordinates[13] = np.array([-1.7397, -0.2431, -1.3932])
    CN_coordinates[12] = np.array([-0.8137, 0.8361, -0.7930])
    CN_coordinates[9] = np.array([1.0821, 2.5627, 0.3141])
    CN_coordinates[10] = np.array([-0.3587, 3.0755, 0.3170])
    CN_coordinates[11] = np.array([-1.4198, 2.2035, -0.4123])
    CN_coordinates[22] = np.array([-3.7138, 1.5364, -0.0219])
    CN_coordinates[21] = np.array([-3.7170, 0.0350, 0.1391])
    CN_coordinates[20] = np.array([-2.8213, -0.7674, -0.4478])
    CN_coordinates[19] = np.array([-2.7216, -2.2506, -0.1548])

    # Combine the arrays
    all_isotopes = H_isotopes + CN_isotopes
    all_zeeman = H_zeeman + CN_zeeman
    all_coordinates = H_coordinates + CN_coordinates
    n_total = num_h + num_cn

    # Build the coupling matrix
    all_coupling: list[list[float | None]] = [[None] * n_total for _ in range(n_total)]

    # Copy H-H couplings into the full coupling matrix
    for i in range(num_h):
        for j in range(num_h):
            all_coupling[i][j] = H_coupling[i][j]

    # Add 13C-1H J-couplings, each carbon index offset by the proton count
    all_coupling[H3][2 + num_h] = 159.6
    all_coupling[H22][21 + num_h] = 157.7
    all_coupling[H2][1 + num_h] = 160.9
    all_coupling[H1][0 + num_h] = 159.0
    all_coupling[H4][3 + num_h] = 168.0
    all_coupling[H12][11 + num_h] = 145.4
    all_coupling[H23b][22 + num_h] = 144.3
    all_coupling[H23a][22 + num_h] = 137.2
    all_coupling[H16][15 + num_h] = 146.2
    all_coupling[H8][7 + num_h] = 145.4
    all_coupling[H20b][19 + num_h] = 141.0
    all_coupling[H20a][19 + num_h] = 141.0
    all_coupling[H18a][17 + num_h] = 136.8
    all_coupling[H18b][17 + num_h] = 131.3
    all_coupling[H13][12 + num_h] = 124.4
    all_coupling[H17a][16 + num_h] = 133.4
    all_coupling[H17b][16 + num_h] = 133.4
    all_coupling[H11a][10 + num_h] = 126.3
    all_coupling[H11b][10 + num_h] = 135.9
    all_coupling[H14][13 + num_h] = 130.1
    all_coupling[H15b][14 + num_h] = 131.4
    all_coupling[H15a][14 + num_h] = 131.4

    # Prune the arrays
    mask = [iso in spins for iso in all_isotopes]
    sys = {'isotopes': [iso for iso, m in zip(all_isotopes, mask) if m]}
    inter = {
        'zeeman': {'scalar': [z for z, m in zip(all_zeeman, mask) if m]},
        'coordinates': [c for c, m in zip(all_coordinates, mask) if m],
        'coupling': {
            'scalar': [[all_coupling[i][j] for j, mj in enumerate(mask) if mj] for i, mi in enumerate(mask) if mi],
        },
    }

    return sys, inter
