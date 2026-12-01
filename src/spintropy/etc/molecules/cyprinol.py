"""
Spin system of cyprinol. Isotropic chemical shifts and J-couplings
are taken from http://dx.doi.org/10.1002/mrc.4782 and, when not gi-
ven there, estimated by tossing a twenty-sided coin. Syntax:

    sys, inter, bas = cyprinol()

Outputs:

    sys   - Spinach spin system description structure

    inter - Spinach interaction description structure

    bas   - Spinach basis set description structure

Note: if you are looking for a test spin system, strychnine is a
      more complete alternative.

Translated from cyprinol.m

MATLAB implementation author(s):

    Bud MacAulay
    Ilya Kuprov

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=cyprinol.m

"""

from __future__ import annotations
from spintropy import add_citation


@add_citation('Hahn2018', 'Cyprinol sulfate NMR assignment')
def cyprinol() -> tuple[dict, dict, dict]:
    """Spin system of cyprinol. Isotropic chemical shifts and J-couplings
    are taken from http://dx.doi.org/10.1002/mrc.4782 and, when not
    given there, estimated by tossing a twenty-sided coin.

    Returns
    -------
    sys : dict
        Spinach spin system description structure.
    inter : dict
        Spinach interaction description structure.
    bas : dict
        Spinach basis set description structure.

    Notes
    -----
    If you are looking for a test spin system, ``strychnine`` is a more
    complete alternative.

    References
    ----------
    Bud MacAulay, Ilya Kuprov
    https://spindynamics.org/wiki/index.php?title=cyprinol.m
    """
    # Hydrogen atoms
    num_h = 42
    h_iso = ['1H'] * num_h

    # Shorthands for human-readable coupling designations below
    H1a = 0
    H1b = 1
    H2 = 3
    H3 = 2
    H4a = 4
    H4b = 5
    H5 = 6
    H6a = 7
    H6b = 8
    H7 = 9
    H8 = 10
    H9 = 11
    H11a = 12
    H11b = 13
    H12 = 14
    H14 = 15
    H15a = 16
    H15b = 17
    H16a = 18
    H16b = 19
    H17 = 20
    H18a = 21
    H19a = 22
    H20 = 23
    H21a = 24
    H22a = 25
    H22b = 26
    H23a = 27
    H23b = 28
    H24a = 29
    H24b = 30
    H25 = 31
    H26a = 32
    H26b = 33
    H27a = 34
    H27b = 35
    H18b = 36
    H18c = 37
    H19b = 38
    H19c = 39
    H21b = 40
    H21c = 41

    # Proton chemical shifts
    h_cs = [None] * num_h
    h_cs[H1a] = 1.42
    h_cs[H17] = 1.85
    h_cs[H1b] = 1.42
    h_cs[H18a] = 0.72
    h_cs[H2] = 1.64
    h_cs[H19a] = 0.82
    h_cs[H3] = 3.99
    h_cs[H20] = 1.40
    h_cs[H4a] = 1.51
    h_cs[H21a] = 1.02
    h_cs[H4b] = 1.32
    h_cs[H22a] = 1.46
    h_cs[H5] = 2.15
    h_cs[H22b] = 1.11
    h_cs[H6a] = 1.42
    h_cs[H23a] = 1.48
    h_cs[H6b] = 1.35
    h_cs[H23b] = 1.31
    h_cs[H7] = 3.79
    h_cs[H24a] = 1.35
    h_cs[H8] = 1.48
    h_cs[H24b] = 1.35
    h_cs[H9] = 1.68
    h_cs[H25] = 1.80
    h_cs[H11a] = 1.68
    h_cs[H26a] = 4.05
    h_cs[H11b] = 1.57
    h_cs[H26b] = 4.00
    h_cs[H12] = 3.95
    h_cs[H27a] = 3.60
    h_cs[H14] = 1.94
    h_cs[H27b] = 3.56
    h_cs[H15a] = 1.77
    h_cs[H18b] = 0.72
    h_cs[H15b] = 1.12
    h_cs[H18c] = 0.72
    h_cs[H16a] = 1.89
    h_cs[H19b] = 0.82
    h_cs[H16b] = 1.28
    h_cs[H19c] = 0.82
    h_cs[H21b] = 1.02
    h_cs[H21c] = 1.02

    # Carbon atoms
    num_c = 27
    c_iso = ['13C'] * num_c

    # Carbon chemical shifts
    c_cs = [None] * num_c
    c_cs[0] = 31.71
    c_cs[14] = 22.72
    c_cs[1] = 28.09
    c_cs[15] = 27.31
    c_cs[2] = 65.73
    c_cs[16] = 47.08
    c_cs[3] = 35.13
    c_cs[17] = 11.45
    c_cs[4] = 31.24
    c_cs[18] = 8.99
    c_cs[5] = 36.25
    c_cs[19] = 35.76
    c_cs[6] = 67.35
    c_cs[20] = 16.74
    c_cs[7] = 39.81
    c_cs[21] = 35.98
    c_cs[8] = 39.02
    c_cs[22] = 23.25
    c_cs[9] = 35.50
    c_cs[23] = 27.84
    c_cs[10] = 27.80
    c_cs[24] = 40.91
    c_cs[11] = 72.61
    c_cs[25] = 67.56
    c_cs[12] = 46.04
    c_cs[26] = 61.73
    c_cs[13] = 41.73

    # Carbon J-coupling estimates
    cc_j = [[None] * num_c for _ in range(num_c)]
    cc_j[0][1] = 40
    cc_j[0][9] = 40
    cc_j[0][2] = 3
    cc_j[0][4] = 3
    cc_j[0][3] = 0.3
    cc_j[0][5] = 0.3
    cc_j[1][2] = 40
    cc_j[1][3] = 3
    cc_j[1][9] = 3
    cc_j[1][4] = 0.3
    cc_j[1][8] = 0.3
    cc_j[2][3] = 40
    cc_j[2][4] = 3
    cc_j[2][9] = 0.3
    cc_j[2][5] = 0.3
    cc_j[3][4] = 40
    cc_j[3][5] = 3
    cc_j[3][9] = 3
    cc_j[3][6] = 0.3
    cc_j[3][8] = 0.3
    cc_j[4][5] = 40
    cc_j[4][9] = 40
    cc_j[4][6] = 3
    cc_j[4][8] = 3
    cc_j[4][10] = 0.3
    cc_j[4][7] = 0.3
    cc_j[5][6] = 40
    cc_j[5][7] = 3
    cc_j[5][9] = 3
    cc_j[5][8] = 0.3
    cc_j[6][7] = 40
    cc_j[6][8] = 3
    cc_j[6][13] = 3
    cc_j[6][9] = 0.3
    cc_j[6][10] = 0.3
    cc_j[6][12] = 0.3
    cc_j[6][14] = 0.3
    cc_j[7][8] = 40
    cc_j[7][13] = 40
    cc_j[7][9] = 3
    cc_j[7][10] = 3
    cc_j[7][14] = 3
    cc_j[7][12] = 3
    cc_j[7][15] = 0.3
    cc_j[7][11] = 0.3
    cc_j[7][16] = 0.3
    cc_j[8][9] = 40
    cc_j[8][10] = 40
    cc_j[8][11] = 3
    cc_j[8][13] = 3
    cc_j[8][12] = 0.3
    cc_j[8][14] = 0.3
    cc_j[10][11] = 40
    cc_j[10][12] = 3
    cc_j[10][13] = 0.3
    cc_j[10][16] = 0.3
    cc_j[11][12] = 40
    cc_j[11][13] = 3
    cc_j[11][16] = 3
    cc_j[11][14] = 0.3
    cc_j[11][15] = 0.3
    cc_j[11][19] = 0.3
    cc_j[12][13] = 40
    cc_j[12][16] = 40
    cc_j[12][14] = 3
    cc_j[12][19] = 3
    cc_j[13][14] = 40
    cc_j[13][15] = 3
    cc_j[13][16] = 3
    cc_j[13][19] = 0.3
    cc_j[14][15] = 40
    cc_j[14][16] = 3
    cc_j[14][19] = 0.3
    cc_j[15][16] = 40
    cc_j[15][19] = 3
    cc_j[15][20] = 0.3
    cc_j[15][21] = 0.3
    cc_j[16][19] = 40
    cc_j[16][20] = 3
    cc_j[16][21] = 3
    cc_j[16][22] = 0.3
    cc_j[19][20] = 40
    cc_j[19][21] = 40
    cc_j[19][22] = 3
    cc_j[19][23] = 0.3
    cc_j[20][21] = 3
    cc_j[20][22] = 0.3
    cc_j[21][22] = 40
    cc_j[21][23] = 3
    cc_j[21][24] = 0.3
    cc_j[22][23] = 40
    cc_j[22][24] = 3
    cc_j[22][25] = 0.3
    cc_j[22][26] = 0.3
    cc_j[23][24] = 40
    cc_j[23][25] = 3
    cc_j[23][26] = 3
    cc_j[24][25] = 40
    cc_j[24][26] = 40
    cc_j[25][26] = 3
    cc_j[17][12] = 40
    cc_j[17][13] = 3
    cc_j[17][11] = 3
    cc_j[17][16] = 3
    cc_j[17][10] = 0.3
    cc_j[17][15] = 0.3
    cc_j[17][7] = 0.3
    cc_j[17][14] = 0.3
    cc_j[18][9] = 40
    cc_j[18][0] = 3
    cc_j[18][1] = 0.3
    cc_j[18][8] = 3
    cc_j[18][4] = 3
    cc_j[18][3] = 0.3
    cc_j[18][5] = 0.3
    cc_j[18][7] = 0.3

    # Carbon-proton J-coupling estimates
    ch_j = [[None] * num_h for _ in range(num_c)]
    # 1-bond CH couplings = 150 Hz
    ch_j[0][H1a] = 150
    ch_j[0][H1b] = 150
    ch_j[1][H2] = 150
    ch_j[3][H4a] = 150
    ch_j[3][H4b] = 150
    ch_j[4][H5] = 150
    ch_j[5][H6a] = 150
    ch_j[5][H6b] = 150
    ch_j[6][H7] = 150
    ch_j[7][H8] = 150
    ch_j[8][H9] = 150
    ch_j[10][H11a] = 150
    ch_j[10][H11b] = 150
    ch_j[11][H12] = 150
    ch_j[13][H14] = 150
    ch_j[14][H15a] = 150
    ch_j[14][H15b] = 150
    ch_j[15][H16a] = 150
    ch_j[15][H16b] = 150
    ch_j[16][H17] = 150
    ch_j[17][H18a] = 150
    ch_j[17][H18b] = 150
    ch_j[17][H18c] = 150
    ch_j[18][H19a] = 150
    ch_j[18][H19b] = 150
    ch_j[18][H19c] = 150
    ch_j[19][H20] = 150
    ch_j[20][H21a] = 150
    ch_j[20][H21b] = 150
    ch_j[20][H21c] = 150
    ch_j[21][H22a] = 150
    ch_j[21][H22b] = 150
    ch_j[22][H23a] = 150
    ch_j[22][H23b] = 150
    ch_j[23][H24a] = 150
    ch_j[23][H24b] = 150
    ch_j[24][H25] = 150
    ch_j[25][H26a] = 150
    ch_j[25][H26b] = 150
    ch_j[26][H27a] = 150
    ch_j[26][H27b] = 150

    # 2-bond CH couplings = 40 Hz
    ch_j[0][H2] = 40
    ch_j[1][H1a] = 40
    ch_j[1][H1b] = 40
    ch_j[1][H3] = 40
    ch_j[2][H2] = 40
    ch_j[2][H4a] = 40
    ch_j[2][H4b] = 40
    ch_j[3][H3] = 40
    ch_j[3][H5] = 40
    ch_j[4][H4a] = 40
    ch_j[4][H4b] = 40
    ch_j[4][H6a] = 40
    ch_j[4][H6b] = 40
    ch_j[5][H5] = 40
    ch_j[5][H7] = 40
    ch_j[6][H6a] = 40
    ch_j[6][H6b] = 40
    ch_j[6][H8] = 40
    ch_j[7][H7] = 40
    ch_j[7][H9] = 40
    ch_j[7][H14] = 40
    ch_j[8][H8] = 40
    ch_j[8][H11a] = 40
    ch_j[8][H11b] = 40
    ch_j[9][H1a] = 40
    ch_j[9][H1b] = 40
    ch_j[9][H19a] = 40
    ch_j[9][H19b] = 40
    ch_j[9][H19c] = 40
    ch_j[10][H9] = 40
    ch_j[10][H12] = 40
    ch_j[11][H11a] = 40
    ch_j[11][H11b] = 40
    ch_j[12][H14] = 40
    ch_j[12][H17] = 40
    ch_j[12][H18a] = 40
    ch_j[12][H18b] = 40
    ch_j[12][H18c] = 40
    ch_j[13][H8] = 40
    ch_j[13][H15a] = 40
    ch_j[13][H15b] = 40
    ch_j[14][H14] = 40
    ch_j[14][H16a] = 40
    ch_j[14][H16b] = 40
    ch_j[15][H15a] = 40
    ch_j[15][H15b] = 40
    ch_j[15][H17] = 40
    ch_j[16][H16a] = 40
    ch_j[16][H16b] = 40
    ch_j[16][H20] = 40
    ch_j[19][H21a] = 40
    ch_j[19][H21b] = 40
    ch_j[19][H21c] = 40
    ch_j[19][H22a] = 40
    ch_j[19][H22b] = 40
    ch_j[19][H17] = 40
    ch_j[20][H20] = 40
    ch_j[21][H20] = 40
    ch_j[21][H23a] = 40
    ch_j[21][H23b] = 40
    ch_j[22][H22a] = 40
    ch_j[22][H22b] = 40
    ch_j[22][H24a] = 40
    ch_j[22][H24b] = 40
    ch_j[23][H23a] = 40
    ch_j[23][H23b] = 40
    ch_j[23][H25] = 40
    ch_j[24][H24a] = 40
    ch_j[24][H24b] = 40
    ch_j[24][H26a] = 40
    ch_j[24][H26b] = 40
    ch_j[24][H27a] = 40
    ch_j[24][H27b] = 40
    ch_j[25][H25] = 40
    ch_j[26][H25] = 40

    # 3-bond CH couplings = 2 Hz
    ch_j[0][H3] = 2
    ch_j[0][H5] = 2
    ch_j[0][H9] = 2
    ch_j[0][H19a] = 2
    ch_j[0][H19b] = 2
    ch_j[0][H19c] = 2
    ch_j[2][H5] = 2
    ch_j[2][H1a] = 2
    ch_j[2][H1b] = 2
    ch_j[4][H1a] = 2
    ch_j[4][H1b] = 2
    ch_j[4][H3] = 2
    ch_j[4][H7] = 2
    ch_j[4][H9] = 2
    ch_j[6][H5] = 2
    ch_j[6][H9] = 2
    ch_j[7][H11a] = 2
    ch_j[7][H11b] = 2
    ch_j[7][H15a] = 2
    ch_j[7][H15b] = 2
    ch_j[8][H1a] = 2
    ch_j[8][H1b] = 2
    ch_j[8][H5] = 2
    ch_j[8][H7] = 2
    ch_j[8][H12] = 2
    ch_j[8][H14] = 2
    ch_j[8][H19a] = 2
    ch_j[8][H19b] = 2
    ch_j[8][H19c] = 2
    ch_j[9][H6a] = 2
    ch_j[9][H6b] = 2
    ch_j[9][H11a] = 2
    ch_j[9][H11b] = 2
    ch_j[10][H8] = 2
    ch_j[11][H9] = 2
    ch_j[11][H14] = 2
    ch_j[11][H18a] = 2
    ch_j[11][H18b] = 2
    ch_j[11][H18c] = 2
    ch_j[12][H11a] = 2
    ch_j[12][H16a] = 2
    ch_j[12][H16b] = 2
    ch_j[13][H9] = 2
    ch_j[13][H12] = 2
    ch_j[13][H18a] = 2
    ch_j[13][H18b] = 2
    ch_j[13][H18c] = 2
    ch_j[14][H8] = 2
    ch_j[16][H14] = 2
    ch_j[16][H18a] = 2
    ch_j[16][H18b] = 2
    ch_j[16][H18c] = 2
    ch_j[16][H21a] = 2
    ch_j[16][H21b] = 2
    ch_j[16][H21c] = 2
    ch_j[16][H22a] = 2
    ch_j[16][H22b] = 2
    ch_j[17][H14] = 2
    ch_j[17][H12] = 2
    ch_j[17][H17] = 2
    ch_j[18][H1a] = 2
    ch_j[18][H1b] = 2
    ch_j[18][H5] = 2
    ch_j[18][H9] = 2
    ch_j[19][H23a] = 2
    ch_j[19][H23b] = 2
    ch_j[20][H17] = 2
    ch_j[20][H22a] = 2
    ch_j[20][H22b] = 2
    ch_j[21][H17] = 2
    ch_j[21][H21a] = 2
    ch_j[21][H21b] = 2
    ch_j[21][H21c] = 2
    ch_j[22][H20] = 2
    ch_j[22][H25] = 2
    ch_j[23][H22a] = 2
    ch_j[23][H22b] = 2
    ch_j[23][H26a] = 2
    ch_j[23][H26b] = 2
    ch_j[23][H27a] = 2
    ch_j[23][H27b] = 2
    ch_j[24][H23a] = 2
    ch_j[24][H23b] = 2
    ch_j[25][H24a] = 2
    ch_j[25][H24b] = 2
    ch_j[25][H27a] = 2
    ch_j[25][H27b] = 2
    ch_j[26][H24a] = 2
    ch_j[26][H24b] = 2
    ch_j[26][H26a] = 2
    ch_j[26][H26b] = 2

    # Combine isotope arrays
    sys = {}
    sys['isotopes'] = h_iso + c_iso

    # Combine chemical shift arrays
    inter: dict = {}
    inter['zeeman'] = {}
    inter['zeeman']['scalar'] = h_cs + c_cs

    # Combine J-coupling arrays
    total = num_h + num_c
    coupling = [[None] * total for _ in range(total)]
    for i in range(num_c):
        for j in range(num_c):
            coupling[num_h + i][num_h + j] = cc_j[i][j]
    for i in range(num_c):
        for j in range(num_h):
            coupling[num_h + i][j] = ch_j[i][j]

    inter['coupling'] = {}
    inter['coupling']['scalar'] = coupling

    # Symmetry settings
    bas: dict = {}
    bas['sym_group'] = ['S3', 'S3', 'S3']
    bas['sym_spins'] = [
        [H21a, H21b, H21c],
        [H18a, H18b, H18c],
        [H19a, H19b, H19c],
    ]

    return sys, inter, bas
