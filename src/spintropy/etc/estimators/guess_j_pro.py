"""
Assigns J-couplings from literature values and Karplus curves. Syntax:

    jmatrix = guess_j_pro(aa_num, aa_typ, pdb_id, coords)

Parameters:

    aa_num   - a vector of amino acid numbers

    aa_typ   - a list of amino acid types

    pdb_id   - a list of PDB atom identifiers

    coords   - a list of coordinate vectors

Outputs:

    jmatrix  - a nested list of J-couplings in Hz, with
               None wherever no coupling is assigned

Database nomenclature is as follows:

1. Atoms in the subgraph descriptor are listed alphabetically to make
   the descriptors unique.

2. The four numbers refer to the bonding order, e.g. 1, 3, 2, 4 means
   that the first atom in the descriptor is bonded to the third, which
   is bonded to the second, which is bonded to the fourth. The coupling
   in this case is between atom 1 and atom 4 in the descriptor.

Note: these J-couplings should be considered approximate. For accurate
      protein work you must supply your own J-couplings.

Note: this is an auxiliary function that is called by protein() protein
      import module. Direct calls are discouraged.

Translated from guess_j_pro.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ztw1e12@soton.ac.uk
    Andras_Boeszoermenyi@hms.harvard.edu

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=guess_j_pro.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import dfpt, dihedral, num2str


# Generic coupling constants for one-bond couplings
_J_NH = -90.0
_J_CN = -15.0
_J_CH = 140.0
_J_CC = 35.0

# One-bond J-coupling database: label -> J-coupling value (Hz)
_PAIRS_DB = {
    # Backbone has specific numbers
    'CA_CB': 34.9,
    'CA_HA': 143.5,
    'CA_N': -10.7,
    'C_CA': 52.5,
    'C_N': -14.4,
    'H_N': -93.3,
    # The rest is generic
    'CA_HA2': _J_CH,
    'CA_HA3': _J_CH,
    'CB_CG': _J_CC,
    'CB_CG1': _J_CC,
    'CB_CG2': _J_CC,
    'CB_HB': _J_CH,
    'CB_HB1': _J_CH,
    'CB_HB2': _J_CH,
    'CB_HB3': _J_CH,
    'CD1_CE1': _J_CC,
    'CD1_CG': _J_CC,
    'CD1_CG1': _J_CC,
    'CD1_HD1': _J_CH,
    'CD1_HD11': _J_CH,
    'CD1_HD12': _J_CH,
    'CD1_HD13': _J_CH,
    'CD1_NE1': _J_CN,
    'CD2_CE2': _J_CC,
    'CD2_CG': _J_CC,
    'CD2_HD2': _J_CH,
    'CD2_HD21': _J_CH,
    'CD2_CE3': _J_CC,
    'CD2_HD22': _J_CH,
    'CD2_HD23': _J_CH,
    'CD2_NE2': _J_CN,
    'CD_CE': _J_CC,
    'CE2_NE1': _J_CN,
    'CD_CG': _J_CC,
    'CD_HD2': _J_CH,
    'CD_HD3': _J_CH,
    'CD_N': _J_CN,
    'HE1_NE1': _J_NH,
    'CD_NE2': _J_CN,
    'CE1_CZ': _J_CC,
    'CE1_HE1': _J_CH,
    'CE1_ND1': _J_CN,
    'CE2_CZ2': _J_CC,
    'CE1_NE2': _J_CN,
    'CE2_CZ': _J_CC,
    'CE2_HE2': _J_CH,
    'CE_HE1': _J_CH,
    'CE3_CZ3': _J_CC,
    'CE_HE2': _J_CH,
    'CE_HE3': _J_CH,
    'CG1_HG11': _J_CH,
    'CG1_HG12': _J_CH,
    'CE3_HE3': _J_CH,
    'CG1_HG13': _J_CH,
    'CG2_HG21': _J_CH,
    'CG2_HG22': _J_CH,
    'CG2_HG23': _J_CH,
    'CH2_CZ2': _J_CC,
    'CG_HG': _J_CH,
    'CH2_HH2': _J_CH,
    'CG_HG2': _J_CH,
    'CG_HG3': _J_CH,
    'CG_ND1': _J_CN,
    'CG_ND2': _J_CN,
    'CZ_HZ': _J_CH,
    'HD21_ND2': _J_NH,
    'HD22_ND2': _J_NH,
    'CZ3_HZ3': _J_CH,
    'HE21_NE2': _J_NH,
    'HE22_NE2': _J_NH,
    'HH22_NH2': _J_NH,
    'HH21_NH2': _J_NH,
    'CH2_CZ3': _J_CC,
    'HH12_NH1': _J_NH,
    'HH11_NH1': _J_NH,
    'CZ_NH2': _J_CN,
    'CZ_NH1': _J_CN,
    'CZ2_HZ2': _J_CH,
    'CZ_NE': _J_CN,
    'HE_NE': _J_NH,
    'CD_NE': _J_CN,
    'HZ3_NZ': _J_NH,
    'HZ2_NZ': _J_NH,
    'HZ1_NZ': _J_NH,
    'CE_NZ': _J_CN,
    'HD1_ND1': _J_NH,
    'H_H': 0.0,
    'H1_N': _J_NH,
    'H2_N': _J_NH,
    'H3_N': _J_NH,
}


# Generic coupling constants for two-bond couplings: C-C-C, C-C-N
# and H-N-H from Zenawi's DFT, the rest from literature references
_J_CCC = -1.2
_J_CCH = 0.0
_J_CCN = -7.0
_J_HCH = -12.0
_J_HNH = -1.5
_J_NCN = 0.0
_J_NCH = 0.0
_J_CNH = 0.0
_J_CNC = 0.0

# Two-bond J-coupling database: (label, bond1, bond2, bond3, J_value),
# the bond positions written one-based and converted where they are used
_RAW_TRIPLES = [
    # Backbone has specific numbers
    ('C_CA_CB', 1, 2, 3, -0.4),
    ('C_CA_HA', 1, 2, 3, -4.5),
    ('C_CA_HA2', 1, 2, 3, -4.5),
    ('C_CA_HA3', 1, 2, 3, -4.5),
    ('C_CA_N', 2, 1, 3, -7.7),
    ('C_CD_N', 1, 3, 2, 0.0),
    ('C_H_N', 1, 3, 2, 4.0),
    ('CA_CB_HA', 2, 1, 3, -4.6),
    ('CA_CB_N', 2, 1, 3, -0.5),
    ('CA_H_N', 1, 3, 2, 2.0),
    ('CA_HA_N', 2, 1, 3, 0.5),
    ('CA_HA2_HA3', 2, 1, 3, -12.0),
    ('CA_HA2_N', 2, 1, 3, 0.5),
    ('CA_HA3_N', 2, 1, 3, 0.5),
    ('CA_CD_N', 1, 3, 2, 0.0),
    # Everything else is generic
    ('CA_CB_CG', 1, 2, 3, -1.2),
    ('CA_CB_CG1', 1, 2, 3, -1.2),
    ('CA_CB_CG2', 1, 2, 3, _J_CCC),
    ('CA_CB_HB', 1, 2, 3, _J_CCH),
    ('CA_CB_HB1', 1, 2, 3, -7.5),
    ('CA_CB_HB2', 1, 2, 3, -4.2),
    ('CA_CB_HB3', 1, 2, 3, -2.2),
    ('CB_CD_CG', 1, 3, 2, _J_CCC),
    ('CB_CD1_CG', 1, 3, 2, _J_CCC),
    ('CB_CD1_CG1', 1, 3, 2, _J_CCC),
    ('CB_CD2_CG', 1, 3, 2, _J_CCC),
    ('CB_CG_HB2', 2, 1, 3, _J_CCH),
    ('CB_CG_HB3', 2, 1, 3, _J_CCH),
    ('CB_CG_HG', 1, 2, 3, _J_CCH),
    ('CB_CG_HG2', 1, 2, 3, _J_CCH),
    ('CB_CG_HG3', 1, 2, 3, _J_CCH),
    ('CB_CG_ND1', 1, 2, 3, _J_CCN),
    ('CB_CG_ND2', 1, 2, 3, _J_CCN),
    ('CB_CG1_CG2', 2, 1, 3, _J_CCC),
    ('CB_CG1_HB', 2, 1, 3, _J_CCH),
    ('CB_CG1_HG11', 1, 2, 3, _J_CCH),
    ('CB_CG1_HG12', 1, 2, 3, _J_CCH),
    ('CB_CG1_HG13', 1, 2, 3, _J_CCH),
    ('CB_CG2_HB', 2, 1, 3, _J_CCH),
    ('CB_CG2_HG21', 1, 2, 3, _J_CCH),
    ('CB_CG2_HG22', 1, 2, 3, _J_CCH),
    ('CB_CG2_HG23', 1, 2, 3, _J_CCH),
    ('CB_HB1_HB2', 2, 1, 3, _J_HCH),
    ('CB_HB1_HB3', 2, 1, 3, _J_HCH),
    ('CB_HB2_HB3', 2, 1, 3, _J_HCH),
    ('CD_CE_CG', 2, 1, 3, _J_CCC),
    ('CD_CE_HD2', 2, 1, 3, _J_CCH),
    ('CD_CE_HD3', 2, 1, 3, _J_CCH),
    ('CD_CE_HE2', 1, 2, 3, _J_CCH),
    ('CD_CE_HE3', 1, 2, 3, _J_CCH),
    ('CD_CG_HD2', 2, 1, 3, _J_CCH),
    ('CD_CG_HD3', 2, 1, 3, _J_CCH),
    ('CD_CG_HG2', 1, 2, 3, _J_CCH),
    ('CD_CG_HG3', 1, 2, 3, _J_CCH),
    ('CD_CG_N', 2, 1, 3, _J_CCN),
    ('CD_CG_NE2', 2, 1, 3, _J_CCN),
    ('CD_HD2_HD3', 2, 1, 3, _J_HCH),
    ('CD_HD2_N', 2, 1, 3, _J_NCH),
    ('CD_HD3_N', 2, 1, 3, _J_NCH),
    ('CD_HE21_NE2', 1, 3, 2, _J_CNH),
    ('CD_HE22_NE2', 1, 3, 2, _J_CNH),
    ('CD1_CD2_CG', 1, 3, 2, _J_CCC),
    ('CD1_CE1_CG', 2, 1, 3, _J_CCC),
    ('CD1_CE1_CZ', 1, 2, 3, _J_CCC),
    ('CD1_CE1_HD1', 2, 1, 3, _J_CCH),
    ('CD1_CE1_HE1', 1, 2, 3, _J_CCH),
    ('CD1_CG_HD11', 2, 1, 3, _J_CCH),
    ('CD1_CG_HD12', 2, 1, 3, _J_CCH),
    ('CD1_CG_HD13', 2, 1, 3, _J_CCH),
    ('CD1_CG_HG', 1, 2, 3, _J_CCH),
    ('CD1_CG1_HD11', 2, 1, 3, _J_CCH),
    ('CD1_CG1_HD12', 2, 1, 3, _J_CCH),
    ('CD1_CG1_HD13', 2, 1, 3, _J_CCH),
    ('CD1_CG1_HG12', 1, 2, 3, _J_CCH),
    ('CD1_CG1_HG13', 1, 2, 3, _J_CCH),
    ('CD1_HD11_HD12', 2, 1, 3, _J_HCH),
    ('CD1_HD11_HD13', 2, 1, 3, _J_HCH),
    ('CD1_HD12_HD13', 2, 1, 3, _J_HCH),
    ('CD2_CE1_NE2', 1, 3, 2, _J_CNC),
    ('CD2_CE2_CG', 2, 1, 3, _J_CCC),
    ('CD2_CE2_CZ', 1, 2, 3, _J_CCC),
    ('CD2_CE2_HD2', 2, 1, 3, _J_CCH),
    ('CD2_CE2_HE2', 1, 2, 3, _J_CCH),
    ('CD2_CG_HD2', 2, 1, 3, _J_CCH),
    ('CD2_CG_HD21', 2, 1, 3, _J_CCH),
    ('CD2_CG_HD22', 2, 1, 3, _J_CCH),
    ('CD2_CG_HD23', 2, 1, 3, _J_CCH),
    ('CD2_CG_HG', 1, 2, 3, _J_CCH),
    ('CD2_CG_ND1', 1, 2, 3, _J_CCN),
    ('CD2_CG_NE2', 2, 1, 3, _J_CCN),
    ('CD2_HD2_NE2', 2, 1, 3, _J_NCH),
    ('CD2_HD21_HD22', 2, 1, 3, _J_HCH),
    ('CD2_HD21_HD23', 2, 1, 3, _J_HCH),
    ('CD2_HD22_HD23', 2, 1, 3, _J_HCH),
    ('CE_HE1_HE2', 2, 1, 3, _J_HCH),
    ('CE_HE1_HE3', 2, 1, 3, _J_HCH),
    ('CE_HE2_HE3', 2, 1, 3, _J_HCH),
    ('CE1_CE2_CZ', 1, 3, 2, _J_CCC),
    ('CE1_CG_ND1', 1, 3, 2, _J_CNC),
    ('CE1_CZ_HE1', 2, 1, 3, _J_CCH),
    ('CE1_CZ_HZ', 1, 2, 3, _J_CCH),
    ('CE1_HE1_ND1', 2, 1, 3, _J_NCH),
    ('CE1_HE1_NE2', 2, 1, 3, _J_NCH),
    ('CE1_ND1_NE2', 2, 1, 3, _J_NCN),
    ('CE2_CZ_HE2', 2, 1, 3, _J_CCH),
    ('CE2_CZ_HZ', 1, 2, 3, _J_CCH),
    ('CG_HD21_ND2', 1, 3, 2, _J_CNH),
    ('CG_HD22_ND2', 1, 3, 2, _J_CNH),
    ('CG_HG2_HG3', 2, 1, 3, _J_HCH),
    ('CG1_HG11_HG12', 2, 1, 3, _J_HCH),
    ('CG1_HG11_HG13', 2, 1, 3, _J_HCH),
    ('CG1_HG12_HG13', 2, 1, 3, _J_HCH),
    ('CG2_HG21_HG22', 2, 1, 3, _J_HCH),
    ('CG2_HG21_HG23', 2, 1, 3, _J_HCH),
    ('CG2_HG22_HG23', 2, 1, 3, _J_HCH),
    ('HD21_HD22_ND2', 1, 3, 2, _J_HNH),
    ('HE21_HE22_NE2', 1, 3, 2, _J_HNH),
    ('HH21_HH22_NH2', 1, 3, 2, _J_HNH),
    ('HH11_HH12_NH1', 1, 3, 2, _J_HNH),
    ('CZ_HH22_NH2', 1, 3, 2, _J_CNH),
    ('CZ_HH21_NH2', 1, 3, 2, _J_CNH),
    ('CZ_NH1_NH2', 2, 1, 3, _J_NCN),
    ('CZ_HH12_NH1', 1, 3, 2, _J_CNH),
    ('CZ_HH11_NH1', 1, 3, 2, _J_CNH),
    ('CZ_NE_NH2', 2, 1, 3, _J_NCN),
    ('CZ_NE_NH1', 2, 1, 3, _J_NCN),
    ('CZ_HE_NE', 1, 3, 2, _J_CNH),
    ('CD_CZ_NE', 1, 3, 2, _J_CNC),
    ('CD_HE_NE', 1, 3, 2, _J_CNH),
    ('CD_HD3_NE', 2, 1, 3, _J_NCH),
    ('CD_HD2_NE', 2, 1, 3, _J_NCH),
    ('CD_CG_NE', 2, 1, 3, _J_CCN),
    ('HZ2_HZ3_NZ', 1, 3, 2, _J_HNH),
    ('HZ1_HZ3_NZ', 1, 3, 2, _J_HNH),
    ('HZ1_HZ2_NZ', 1, 3, 2, _J_HNH),
    ('CE_HZ3_NZ', 1, 3, 2, _J_CNH),
    ('CE_HZ2_NZ', 1, 3, 2, _J_CNH),
    ('CE_HZ1_NZ', 1, 3, 2, _J_CNH),
    ('CE_HE3_NZ', 2, 1, 3, _J_NCH),
    ('CE_HE2_NZ', 2, 1, 3, _J_NCH),
    ('CD_CE_NZ', 1, 2, 3, _J_CCN),
    ('CE1_HD1_ND1', 1, 3, 2, _J_CNH),
    ('CG_HD1_ND1', 1, 3, 2, _J_CNH),
    ('H_H_N', 1, 3, 2, _J_HNH),
    ('H2_H3_N', 1, 3, 2, _J_HNH),
    ('H1_H2_N', 1, 3, 2, _J_HNH),
    ('H1_H3_N', 1, 3, 2, _J_HNH),
    ('CA_H1_N', 1, 3, 2, _J_CNH),
    ('CA_H2_N', 1, 3, 2, _J_CNH),
    ('CA_H3_N', 1, 3, 2, _J_CNH),
    # Tryptophan side chain (GIAO DFT M06/cc-pVTZ data in PCM water)
    ('CH2_CZ3_HH2', 2, 1, 3, -1.82),
    ('CH2_CZ3_HZ3', 1, 2, 3, -1.13),
    ('CH2_CZ2_HH2', 2, 1, 3, -2.82),
    ('CH2_CZ2_HZ2', 1, 2, 3, -3.81),
    ('CH2_CZ2_CZ3', 2, 1, 3, -3.59),
    ('CE3_CZ3_HZ3', 1, 2, 3, -2.22),
    ('CE3_CZ3_HE3', 2, 1, 3, -3.50),
    ('CE3_CH2_CZ3', 1, 3, 2, -3.38),
    ('CE2_CZ2_HZ2', 1, 2, 3, -3.47),
    ('CE2_CH2_CZ2', 1, 3, 2, -1.27),
    ('CE2_HE1_NE1', 1, 3, 2, 2.36),
    ('CE2_CZ2_NE1', 2, 1, 3, 0.72),
    ('CD2_CE3_HE3', 1, 2, 3, -1.35),
    ('CD2_CE3_CZ3', 1, 2, 3, -2.69),
    ('CD2_CE2_CZ2', 1, 2, 3, 0.26),
    ('CD2_CE2_CE3', 2, 1, 3, 0.61),
    ('CD2_CE2_NE1', 1, 2, 3, 3.55),
    ('CD1_HE1_NE1', 1, 3, 2, 3.38),
    ('CD1_HD1_NE1', 2, 1, 3, 2.72),
    ('CD1_CE2_NE1', 1, 3, 2, 5.55),
    ('CD2_CE3_CG', 3, 1, 2, 1.08),
    ('CD1_CG_NE1', 2, 1, 3, 2.30),
]

# Collision detection exceptions for two-bond couplings
_TRIPLES_ALLOWED_COLLISIONS = {'H_H_N'}


# Generic Karplus coefficients for three-bond couplings, aliphatic (_AL) and aromatic (_AR)
_J_CCCC_AL = (4.48, 0.18, -0.57)
_J_CCCH_AL = (3.83, -0.90, 3.81)
_J_HCCH_AL = (4.22, -0.50, 4.50)
_J_CCCC_AR = (0.00, 0.00, 5.00)
_J_CCCH_AR = (0.00, 0.00, 8.20)
_J_HCCH_AR = (0.00, 0.00, 10.2)

# Three-bond J-coupling database: (label, b1, b2, b3, b4, (A, B, C)),
# the bond positions written one-based and converted where they are used
_RAW_QUADS = [
    # Backbone and its vicinity
    ('CA_CB_CG1_HA', 4, 1, 2, 3, (7.10, -1.00, 0.70)),
    ('CA_CB_CG2_HA', 4, 1, 2, 3, (7.10, -1.00, 0.70)),
    ('CA_CB_CG_HA', 4, 1, 2, 3, (7.10, -1.00, 0.70)),
    ('C_CA_CB_CG', 1, 2, 3, 4, (3.42, -0.59, 0.17)),
    ('C_CA_CB_CG1', 1, 2, 3, 4, (3.42, -0.59, 0.17)),
    ('C_CA_CB_CG2', 1, 2, 3, 4, (3.30, -0.51, 0.04)),
    ('CA_CB_CG_N', 4, 1, 2, 3, (-2.64, -0.26, 0.22)),
    ('CA_CB_CG1_N', 4, 1, 2, 3, (-2.22, -0.25, 0.06)),
    ('CA_CB_CG2_N', 4, 1, 2, 3, (-2.01, -0.21, 0.12)),
    ('C_CA_CB_HB3', 1, 2, 3, 4, (7.2, -2.04, 0.60)),
    ('C_CA_CB_HB2', 1, 2, 3, 4, (7.2, -2.04, 0.60)),
    ('C_CA_CB_HB1', 1, 2, 3, 4, (7.2, -2.04, 0.60)),
    ('C_CA_CB_HB', 1, 2, 3, 4, (7.2, -2.04, 0.60)),
    ('CA_CB_HA_HB', 3, 1, 2, 4, (9.5, -1.60, 1.80)),
    ('CA_CB_HA_HB1', 3, 1, 2, 4, (9.5, -1.60, 1.80)),
    ('CA_CB_HA_HB2', 3, 1, 2, 4, (9.5, -1.60, 1.80)),
    ('CA_CB_HA_HB3', 3, 1, 2, 4, (9.5, -1.60, 1.80)),
    ('CA_CB_HB1_N', 4, 1, 2, 3, (-4.40, 1.20, 0.10)),
    ('CA_CB_HB2_N', 4, 1, 2, 3, (-4.40, 1.20, 0.10)),
    ('CA_CB_HB3_N', 4, 1, 2, 3, (-4.40, 1.20, 0.10)),
    ('CA_CB_HB_N', 4, 1, 2, 3, (-4.40, 1.20, 0.10)),
    ('CA_H_HA3_N', 2, 4, 1, 3, (6.51, -1.76, 1.60)),
    ('CA_H_HA_N', 2, 4, 1, 3, (6.51, -1.76, 1.60)),
    ('CA_H_HA2_N', 2, 4, 1, 3, (6.51, -1.76, 1.60)),
    ('CA_CB_H_N', 3, 4, 1, 2, (3.06, -0.074, 0.13)),
    ('C_CA_H_N', 1, 2, 4, 3, (4.29, -1.01, 0.00)),
    ('C_CA_HA2_N', 1, 4, 2, 3, (3.72, -2.18, 1.28)),
    ('C_CA_HA3_N', 1, 4, 2, 3, (3.72, -2.18, 1.28)),
    ('C_CA_HA_N', 1, 4, 2, 3, (3.72, -2.18, 1.28)),
    ('C_CA_CB_N', 1, 4, 2, 3, (1.59, -0.67, 0.27)),
    ('C_C_CA_N', 1, 4, 3, 2, (1.33, -0.88, 0.06)),
    ('C_CA_HA2_N', 4, 1, 2, 3, (-0.88, -0.61, -0.27)),
    ('C_CA_HA3_N', 4, 1, 2, 3, (-0.88, -0.61, -0.27)),
    ('C_CA_HA_N', 4, 1, 2, 3, (-0.88, -0.61, -0.27)),
    ('C_CA_N_N', 3, 2, 1, 4, (0.0, 0.0, 0.0)),
    ('C_CA_N_N', 4, 2, 1, 3, (0.0, 0.0, 0.0)),
    ('C_CA_CA_N', 2, 1, 4, 3, (0.0, 0.0, 0.0)),
    # Histidine ring (GIAO DFT M06/cc-pVTZ)
    ('CD2_CG_HD2_ND1', 3, 1, 2, 4, (0.0, 0.0, -2.8)),
    ('CD2_CG_ND1_NE2', 4, 1, 2, 3, (0.0, 0.0, 0.0)),
    ('CB_CG_HB2_ND1', 3, 1, 2, 4, (0.0, 0.0, 0.0)),
    ('CB_CG_HB3_ND1', 3, 1, 2, 4, (0.0, 0.0, 0.0)),
    ('CB_CE1_CG_ND1', 1, 3, 4, 2, (0.0, 0.0, 2.3)),
    ('CD2_CE1_HE1_NE2', 3, 2, 4, 1, (0.0, 0.0, 4.9)),
    ('CD2_CE1_HD2_NE2', 3, 1, 4, 2, (0.0, 0.0, 6.6)),
    ('CD2_CE1_CG_NE2', 3, 1, 4, 2, (0.0, 0.0, -1.0)),
    ('CD2_CE1_ND1_NE2', 1, 4, 2, 3, (0.0, 0.0, 0.0)),
    ('CD2_CE1_CG_ND1', 1, 3, 4, 2, (0.0, 0.0, 3.4)),
    ('CE1_CG_HE1_ND1', 3, 1, 4, 2, (0.0, 0.0, 7.0)),
    ('CE1_CG_ND1_NE2', 2, 3, 1, 4, (0.0, 0.0, -1.4)),
    ('CA_CB_CG_ND1', 1, 2, 3, 4, (0.0, 0.0, -1.0)),
    ('CB_CD2_CG_NE2', 1, 3, 2, 4, (0.0, 0.0, 0.0)),
    ('CE1_HD1_HE1_ND1', 2, 4, 1, 3, (0.0, 0.0, 3.9)),
    ('CE1_HD1_ND1_NE2', 2, 3, 1, 4, (0.0, 0.0, 3.3)),
    ('CD2_CG_HD1_ND1', 3, 4, 2, 1, (0.0, 0.0, 6.1)),
    ('CB_CG_HD1_ND1', 3, 4, 2, 1, (0.0, 0.0, 1.0)),
    # Proline ring (GIAO DFT M06/cc-pVTZ)
    ('CA_CD_HA_N', 3, 1, 4, 2, (0.0, 0.0, 0.0)),
    ('CA_CD_HD2_N', 1, 4, 2, 3, (0.0, 0.0, 2.5)),
    ('CA_CD_HD3_N', 1, 4, 2, 3, (0.0, 0.0, 2.5)),
    ('CA_CD_CG_N', 1, 4, 2, 3, (0.0, 0.0, 0.0)),
    ('CD_CG_HG2_N', 3, 2, 1, 4, (0.0, 0.0, 0.0)),
    ('CD_CG_HG3_N', 3, 2, 1, 4, (0.0, 0.0, 0.0)),
    ('C_CD_CG_N', 1, 4, 2, 3, (0.0, 0.0, 2.5)),
    ('C_CA_CD_N', 1, 2, 4, 3, (0.0, 0.0, 1.1)),
    ('C_CD_HD2_N', 1, 4, 2, 3, (0.0, 0.0, 1.0)),
    ('C_CD_HD3_N', 1, 4, 2, 3, (0.0, 0.0, 1.0)),
    ('CA_CB_CD_N', 2, 1, 4, 3, (0.0, 0.0, 0.0)),
    ('CB_CD_CG_N', 4, 2, 3, 1, (0.0, 0.0, -1.1)),
    # Generic aliphatics
    ('CA_CB_CD1_CG', 1, 2, 4, 3, _J_CCCC_AL),
    ('CA_CB_CD1_CG1', 1, 2, 4, 3, _J_CCCC_AL),
    ('CA_CB_CD2_CG', 1, 2, 4, 3, _J_CCCC_AL),
    ('CA_CB_CD_CG', 1, 2, 4, 3, _J_CCCC_AL),
    ('CA_CB_CG2_HG21', 1, 2, 3, 4, _J_CCCH_AL),
    ('CA_CB_CG_HG3', 1, 2, 3, 4, _J_CCCH_AL),
    ('CA_CB_CG1_HG11', 1, 2, 3, 4, _J_CCCH_AL),
    ('CA_CB_CG1_HG12', 1, 2, 3, 4, _J_CCCH_AL),
    ('CA_CB_CG1_HG13', 1, 2, 3, 4, _J_CCCH_AL),
    ('CD2_CG_HD21_HG', 4, 2, 1, 3, _J_HCCH_AL),
    ('CA_CB_CG2_HG22', 1, 2, 3, 4, _J_CCCH_AL),
    ('CA_CB_CG2_HG23', 1, 2, 3, 4, _J_CCCH_AL),
    ('CA_CB_CG_HG', 1, 2, 3, 4, _J_CCCH_AL),
    ('CA_CB_CG_HG2', 1, 2, 3, 4, _J_CCCH_AL),
    ('CD_CG_HD3_HG2', 4, 2, 1, 3, _J_HCCH_AL),
    ('CB_CD1_CG1_HD11', 1, 3, 2, 4, _J_CCCH_AL),
    ('CB_CD1_CG1_CG2', 2, 3, 1, 4, _J_CCCC_AL),
    ('CB_CD1_CG1_HB', 4, 1, 3, 2, _J_CCCH_AL),
    ('CB_CD1_CG1_HD12', 1, 3, 2, 4, _J_CCCH_AL),
    ('CB_CD1_CG1_HD13', 1, 3, 2, 4, _J_CCCH_AL),
    ('CB_CD1_CG_HB2', 4, 1, 3, 2, _J_CCCH_AL),
    ('CB_CD1_CG_HB3', 4, 1, 3, 2, _J_CCCH_AL),
    ('CB_CD1_CG_HD1', 1, 3, 2, 4, _J_CCCH_AL),
    ('CB_CD1_CG_HD11', 1, 3, 2, 4, _J_CCCH_AL),
    ('CB_CD1_CG_HD12', 1, 3, 2, 4, _J_CCCH_AL),
    ('CB_CD1_CG_HD13', 1, 3, 2, 4, _J_CCCH_AL),
    ('CB_CD2_CE2_CG', 1, 4, 2, 3, _J_CCCC_AL),
    ('CB_CD2_CG_HB2', 4, 1, 3, 2, _J_CCCH_AL),
    ('CB_CD2_CG_HB3', 4, 1, 3, 2, _J_CCCH_AL),
    ('CB_CD2_CG_HD2', 1, 3, 2, 4, _J_CCCH_AL),
    ('CB_CD2_CG_HD21', 1, 3, 2, 4, _J_CCCH_AL),
    ('CB_CD2_CG_HD22', 1, 3, 2, 4, _J_CCCH_AL),
    ('CB_CD2_CG_HD23', 1, 3, 2, 4, _J_CCCH_AL),
    ('CB_CD_CG_HD3', 1, 3, 2, 4, _J_CCCH_AL),
    ('CB_CD_CE_CG', 1, 4, 2, 3, _J_CCCC_AL),
    ('CB_CD_CG_HB2', 4, 1, 3, 2, _J_CCCH_AL),
    ('CB_CD_CG_HB3', 4, 1, 3, 2, _J_CCCH_AL),
    ('CB_CD_CG_HD2', 1, 3, 2, 4, _J_CCCH_AL),
    ('CB_CG1_CG2_HG11', 4, 2, 1, 3, _J_CCCH_AL),
    ('CB_CG1_CG2_HG12', 4, 2, 1, 3, _J_CCCH_AL),
    ('CB_CG1_CG2_HG13', 4, 2, 1, 3, _J_CCCH_AL),
    ('CB_CG1_CG2_HG21', 4, 3, 1, 2, _J_CCCH_AL),
    ('CB_CG1_CG2_HG22', 4, 3, 1, 2, _J_CCCH_AL),
    ('CB_CG1_CG2_HG23', 4, 3, 1, 2, _J_CCCH_AL),
    ('CB_CG1_HB_HG11', 4, 2, 1, 3, _J_HCCH_AL),
    ('CB_CG1_HB_HG12', 4, 2, 1, 3, _J_HCCH_AL),
    ('CB_CG1_HB_HG13', 4, 2, 1, 3, _J_HCCH_AL),
    ('CB_CG2_HB_HG21', 4, 2, 1, 3, _J_HCCH_AL),
    ('CB_CG2_HB_HG22', 4, 2, 1, 3, _J_HCCH_AL),
    ('CB_CG2_HB_HG23', 4, 2, 1, 3, _J_HCCH_AL),
    ('CB_CG_HB2_HG', 4, 2, 1, 3, _J_HCCH_AL),
    ('CB_CG_HB2_HG2', 4, 2, 1, 3, _J_HCCH_AL),
    ('CB_CG_HB2_HG3', 4, 2, 1, 3, _J_HCCH_AL),
    ('CB_CG_HB3_HG', 4, 2, 1, 3, _J_HCCH_AL),
    ('CB_CG_HB3_HG2', 4, 2, 1, 3, _J_HCCH_AL),
    ('CB_CG_HB3_HG3', 4, 2, 1, 3, _J_HCCH_AL),
    ('CD1_CD2_CG_HD1', 4, 1, 3, 2, _J_CCCH_AL),
    ('CD1_CD2_CG_HD11', 4, 1, 3, 2, _J_CCCH_AL),
    ('CD1_CD2_CG_HD12', 4, 1, 3, 2, _J_CCCH_AL),
    ('CD1_CD2_CG_HD13', 4, 1, 3, 2, _J_CCCH_AL),
    ('CD1_CD2_CG_HD2', 4, 2, 3, 1, _J_CCCH_AL),
    ('CD1_CD2_CG_HD21', 4, 2, 3, 1, _J_CCCH_AL),
    ('CD1_CD2_CG_HD22', 4, 2, 3, 1, _J_CCCH_AL),
    ('CD1_CD2_CG_HD23', 4, 2, 3, 1, _J_CCCH_AL),
    ('CD1_CD2_CE1_CG', 3, 1, 4, 2, _J_CCCC_AL),
    ('CD1_CD2_CE2_CG', 1, 4, 2, 3, _J_CCCC_AL),
    ('CD1_CG1_HD11_HG12', 4, 2, 1, 3, _J_HCCH_AL),
    ('CD1_CG1_HD11_HG13', 4, 2, 1, 3, _J_HCCH_AL),
    ('CD1_CG1_HD12_HG12', 4, 2, 1, 3, _J_HCCH_AL),
    ('CD1_CG1_HD12_HG13', 4, 2, 1, 3, _J_HCCH_AL),
    ('CD1_CG1_HD13_HG12', 4, 2, 1, 3, _J_HCCH_AL),
    ('CD1_CG1_HD13_HG13', 4, 2, 1, 3, _J_HCCH_AL),
    ('CD1_CG_HD11_HG', 4, 2, 1, 3, _J_HCCH_AL),
    ('CD1_CG_HD12_HG', 4, 2, 1, 3, _J_HCCH_AL),
    ('CD1_CG_HD13_HG', 4, 2, 1, 3, _J_HCCH_AL),
    ('CD_CG_HD3_HG3', 4, 2, 1, 3, _J_HCCH_AL),
    ('CD2_CG_HD22_HG', 4, 2, 1, 3, _J_HCCH_AL),
    ('CD2_CG_HD23_HG', 4, 2, 1, 3, _J_HCCH_AL),
    ('CD_CE_CG_HE2', 4, 2, 1, 3, _J_CCCH_AL),
    ('CD_CE_CG_HE3', 4, 2, 1, 3, _J_CCCH_AL),
    ('CD_CE_CG_HG2', 4, 3, 1, 2, _J_CCCH_AL),
    ('CD_CE_CG_HG3', 4, 3, 1, 2, _J_CCCH_AL),
    ('CD_CE_HD2_HE2', 4, 2, 1, 3, _J_HCCH_AL),
    ('CD_CE_HD2_HE3', 4, 2, 1, 3, _J_HCCH_AL),
    ('CD_CE_HD3_HE2', 4, 2, 1, 3, _J_HCCH_AL),
    ('CD_CE_HD3_HE3', 4, 2, 1, 3, _J_HCCH_AL),
    ('CD_CG_HD2_HG2', 4, 2, 1, 3, _J_HCCH_AL),
    ('CD_CG_HD2_HG3', 4, 2, 1, 3, _J_HCCH_AL),
    # Generic aromatics
    ('CE1_CE2_CZ_HE1', 4, 1, 3, 2, _J_CCCH_AR),
    ('CE1_CE2_CZ_HE2', 4, 2, 3, 1, _J_CCCH_AR),
    ('CE1_CZ_HE1_HZ', 4, 2, 1, 3, _J_HCCH_AR),
    ('CE2_CZ_HE2_HZ', 4, 2, 1, 3, _J_HCCH_AR),
    ('CD2_CE2_CG_CZ', 3, 1, 2, 4, _J_CCCC_AR),
    ('CB_CD1_CE1_CG', 1, 4, 2, 3, _J_CCCC_AR),
    ('CD2_CE1_CE2_CZ', 1, 3, 4, 2, _J_CCCC_AR),
    ('CD1_CE1_CG_CZ', 3, 1, 2, 4, _J_CCCC_AR),
    ('CD1_CE1_CG_HE1', 4, 2, 1, 3, _J_CCCH_AR),
    ('CD1_CE1_CZ_HD1', 4, 1, 2, 3, _J_CCCH_AR),
    ('CD1_CE1_CZ_HZ', 4, 3, 2, 1, _J_CCCH_AR),
    ('CD2_CE2_CG_HE2', 4, 2, 1, 3, _J_CCCH_AR),
    ('CD2_CE2_CZ_HD2', 4, 1, 2, 3, _J_CCCH_AR),
    ('CD2_CE2_CZ_HZ', 4, 3, 2, 1, _J_CCCH_AR),
    ('CD2_CE2_HD2_HE2', 3, 1, 2, 4, _J_HCCH_AR),
    ('CD1_CE1_HD1_HE1', 3, 1, 2, 4, _J_HCCH_AR),
    ('CD1_CE1_CE2_CZ', 1, 2, 4, 3, _J_CCCC_AR),
    # Generic amides
    ('CB_CG_HB2_ND2', 3, 1, 2, 4, (-3.1, 0.6, -0.4)),
    ('CB_CG_HB3_ND2', 3, 1, 2, 4, (-3.1, 0.6, -0.4)),
    ('CB_CG_HD21_ND2', 1, 2, 4, 3, (0.0, 0.0, 0.0)),
    ('CB_CG_HD22_ND2', 1, 2, 4, 3, (0.0, 0.0, 0.0)),
    ('CD_CG_HE21_NE2', 3, 4, 1, 2, (0.0, 0.0, 0.0)),
    ('CD_CG_HE22_NE2', 3, 4, 1, 2, (0.0, 0.0, 0.0)),
    ('CD_CG_HG2_NE2', 3, 2, 1, 4, (-3.1, 0.6, -0.4)),
    ('CB_CD_CG_NE2', 1, 3, 2, 4, (0.0, 0.0, 0.0)),
    ('CA_CB_CG_ND2', 1, 2, 3, 4, (0.0, 0.0, 0.0)),
    ('CD_CG_HG3_NE2', 3, 2, 1, 4, (-3.1, 0.6, -0.4)),
    # Extra parameters highlighted by the Boston visit
    ('CZ_HH22_NH1_NH2', 2, 4, 1, 3, (0.0, 0.0, 0.0)),
    ('CZ_HH21_NH1_NH2', 2, 4, 1, 3, (0.0, 0.0, 0.0)),
    ('CZ_HH12_NH1_NH2', 2, 3, 1, 4, (0.0, 0.0, 0.0)),
    ('CZ_HH11_NH1_NH2', 2, 3, 1, 4, (0.0, 0.0, 0.0)),
    ('CZ_HH22_NE_NH2', 2, 4, 1, 3, (0.0, 0.0, 0.0)),
    ('CZ_HH21_NE_NH2', 2, 4, 1, 3, (0.0, 0.0, 0.0)),
    ('CZ_HH12_NE_NH1', 2, 4, 1, 3, (0.0, 0.0, 0.0)),
    ('CZ_HH11_NE_NH1', 2, 4, 1, 3, (0.0, 0.0, 0.0)),
    ('CZ_HE_NE_NH2', 2, 3, 1, 4, (0.0, 0.0, 0.0)),
    ('CZ_HE_NE_NH1', 2, 3, 1, 4, (0.0, 0.0, 0.0)),
    ('CD_CZ_NE_NH2', 1, 3, 2, 4, (0.0, 0.0, 0.0)),
    ('CD_CZ_NE_NH1', 1, 3, 2, 4, (0.0, 0.0, 0.0)),
    ('CD_CZ_HD3_NE', 3, 1, 4, 2, (0.0, 0.0, 0.0)),
    ('CD_CZ_HD2_NE', 3, 1, 4, 2, (0.0, 0.0, 0.0)),
    ('CD_HD3_HE_NE', 2, 1, 4, 3, (4.22, -0.50, 4.50)),
    ('CD_HD2_HE_NE', 2, 1, 4, 3, (4.22, -0.50, 4.50)),
    ('CD_CG_CZ_NE', 2, 1, 4, 3, (0.0, 0.0, 0.0)),
    ('CD_CG_HE_NE', 2, 1, 4, 3, (0.0, 0.0, 0.0)),
    ('CD_CG_HG3_NE', 3, 2, 1, 4, (0.0, 0.0, 0.0)),
    ('CD_CG_HG2_NE', 3, 2, 1, 4, (0.0, 0.0, 0.0)),
    ('CB_CD_CG_NE', 1, 3, 2, 4, (0.0, 0.0, 0.0)),
    ('CE_HE3_HZ3_NZ', 2, 1, 4, 3, (6.51, -1.76, 1.60)),
    ('CE_HE2_HZ3_NZ', 2, 1, 4, 3, (6.51, -1.76, 1.60)),
    ('CE_HE3_HZ2_NZ', 2, 1, 4, 3, (6.51, -1.76, 1.60)),
    ('CE_HE2_HZ2_NZ', 2, 1, 4, 3, (6.51, -1.76, 1.60)),
    ('CE_HE3_HZ1_NZ', 2, 1, 4, 3, (6.51, -1.76, 1.60)),
    ('CE_HE2_HZ1_NZ', 2, 1, 4, 3, (6.51, -1.76, 1.60)),
    ('CD_CE_HZ3_NZ', 1, 2, 4, 3, (0.0, 0.0, 0.0)),
    ('CD_CE_HZ2_NZ', 1, 2, 4, 3, (0.0, 0.0, 0.0)),
    ('CD_CE_HZ1_NZ', 1, 2, 4, 3, (0.0, 0.0, 0.0)),
    ('CD_CE_HD3_NZ', 3, 1, 2, 4, (0.0, 0.0, 0.0)),
    ('CD_CE_HD2_NZ', 3, 1, 2, 4, (0.0, 0.0, 0.0)),
    ('CD_CE_CG_NZ', 3, 1, 2, 4, (0.0, 0.0, 0.0)),
    ('CA_H3_HA_N', 2, 4, 1, 3, (0.0, 0.0, 0.0)),
    ('CA_H2_HA_N', 2, 4, 1, 3, (0.0, 0.0, 0.0)),
    ('CA_H1_HA_N', 2, 4, 1, 3, (0.0, 0.0, 0.0)),
    ('CA_CB_H3_N', 2, 1, 4, 3, (0.0, 0.0, 0.0)),
    ('CA_CB_H2_N', 2, 1, 4, 3, (0.0, 0.0, 0.0)),
    ('CA_CB_H1_N', 2, 1, 4, 3, (0.0, 0.0, 0.0)),
    ('C_CA_H3_N', 1, 2, 4, 3, (0.0, 0.0, 0.0)),
    ('C_CA_H2_N', 1, 2, 4, 3, (0.0, 0.0, 0.0)),
    ('C_CA_H1_N', 1, 2, 4, 3, (0.0, 0.0, 0.0)),
    # Tryptophan side chain (GIAO DFT M06/cc-pVTZ data in PCM water)
    ('CH2_CZ3_HH2_HZ3', 3, 1, 2, 4, (0.0, 0.0, 9.41)),
    ('CH2_CZ2_HH2_HZ2', 3, 1, 2, 4, (0.0, 0.0, 10.87)),
    ('CH2_CZ2_CZ3_HZ3', 2, 1, 3, 4, (0.0, 0.0, 8.31)),
    ('CH2_CZ2_CZ3_HZ2', 3, 1, 2, 4, (0.0, 0.0, 7.63)),
    ('CE3_CZ3_HE3_HZ3', 3, 1, 2, 4, (0.0, 0.0, 11.09)),
    ('CE3_CH2_CZ3_HH2', 1, 3, 2, 4, (0.0, 0.0, 8.12)),
    ('CE3_CH2_CZ3_HE3', 2, 3, 1, 4, (0.0, 0.0, 8.56)),
    ('CE3_CH2_CZ2_CZ3', 1, 4, 2, 3, (0.0, 0.0, 8.07)),
    ('CE2_CH2_CZ2_HH2', 1, 3, 2, 4, (0.0, 0.0, 9.67)),
    ('CE2_CH2_CZ2_CZ3', 1, 3, 2, 4, (0.0, 0.0, 10.44)),
    ('CE2_CZ2_HZ2_NE1', 4, 1, 2, 3, (0.0, 0.0, 1.36)),
    ('CE2_CZ2_HE1_NE1', 2, 1, 4, 3, (0.0, 0.0, 1.31)),
    ('CE2_CH2_CZ2_NE1', 2, 3, 1, 4, (0.0, 0.0, 1.48)),
    ('CD2_CE3_CZ3_HZ3', 1, 2, 3, 4, (0.0, 0.0, 8.32)),
    ('CD2_CE3_CH2_CZ3', 1, 2, 4, 3, (0.0, 0.0, 8.85)),
    ('CD2_CE2_CZ2_HZ2', 1, 2, 3, 4, (0.0, 0.0, 5.17)),
    ('CD2_CE2_CH2_CZ2', 1, 2, 4, 3, (0.0, 0.0, 8.85)),
    ('CD2_CE2_CE3_HE3', 2, 1, 3, 4, (0.0, 0.0, 7.92)),
    ('CD2_CE2_CE3_CZ3', 2, 1, 3, 4, (0.0, 0.0, 10.44)),
    ('CD2_CE2_CE3_CZ2', 3, 1, 2, 4, (0.0, 0.0, 8.07)),
    ('CD2_CE2_HE1_NE1', 1, 2, 4, 3, (0.0, 0.0, 6.80)),
    ('CD2_CE2_CE3_NE1', 3, 1, 2, 4, (0.0, 0.0, 1.01)),
    ('CD1_HD1_HE1_NE1', 2, 1, 4, 3, (0.0, 0.0, 3.64)),
    ('CD1_CE2_HD1_NE1', 2, 4, 1, 3, (0.0, 0.0, 6.87)),
    ('CD1_CE2_CZ2_NE1', 3, 2, 4, 1, (0.0, 0.0, 2.34)),
    ('CD1_CD2_CE2_NE1', 2, 3, 4, 1, (0.0, 0.0, 2.29)),
    ('CD2_CE3_CG_HE3', 3, 1, 2, 4, (0.0, 0.0, 4.04)),
    ('CD2_CE3_CG_CZ3', 3, 1, 2, 4, (0.0, 0.0, 4.69)),
    ('CD2_CE2_CG_CZ2', 3, 1, 2, 4, (0.0, 0.0, 2.56)),
    ('CD2_CE2_CG_NE1', 3, 1, 2, 4, (0.0, 0.0, 2.30)),
    ('CD1_CG_HE1_NE1', 2, 1, 4, 3, (0.0, 0.0, 5.75)),
    ('CD1_CE2_CG_NE1', 3, 1, 4, 2, (0.0, 0.0, 3.34)),
    ('CD1_CD2_CE3_CG', 1, 4, 2, 3, (0.0, 0.0, 5.66)),
    ('CD1_CD2_CG_NE1', 2, 3, 1, 4, (0.0, 0.0, 3.54)),
    ('CB_CD2_CE3_CG', 1, 4, 2, 3, (0.0, 0.0, 1.70)),
    ('CB_CD1_CG_NE1', 1, 3, 2, 4, (0.0, 0.0, 1.21)),
]

# Collision detection exceptions for three-bond couplings
_QUADS_ALLOWED_COLLISIONS = {
    'CD2_CE1_ND1_NE2',
    'CE1_CG_ND1_NE2',
    'CD2_CE1_CG_ND1',
    'CD1_CE1_CG_CZ',
    'CD2_CE2_CE3_CZ2',
    'CD1_CD2_CE2_CG',
    'CA_CB_CD_CG',
    'CA_CD_CG_N',
    'CA_CB_CD_N',
    'CD2_CE1_CG_NE2',
    'CD2_CE2_CG_NE1',
    'CD2_CE2_CH2_CZ2',
    'CD2_CE2_CE3_CZ3',
    'CD1_CE2_CG_NE1',
    'CD1_CD2_CG_NE1',
    'CD2_CE2_CG_CZ',
    'CD1_CE1_CE2_CZ',
    'CD2_CE3_CH2_CZ3',
    'CE2_CH2_CZ2_CZ3',
    'CE3_CH2_CZ2_CZ3',
}


def _build_lookup(entries: list) -> dict:
    """Build label -> list of parameter tuples lookup dict."""
    db: dict = {}
    for entry in entries:
        db.setdefault(entry[0], []).append(entry[1:])
    return db


# Index the two- and three-bond databases by label
_TRIPLES_DB = _build_lookup(_RAW_TRIPLES)
_QUADS_DB = _build_lookup(_RAW_QUADS)


def guess_j_pro(
    aa_num: list | np.ndarray, aa_typ: list[str], pdb_id: list[str], coords: list[np.ndarray]
) -> list[list]:
    """Assigns J-couplings from literature values and Karplus curves."""

    # Check consistency
    _grumble(aa_num, aa_typ, pdb_id, coords)

    # Preallocate the answer
    n_atoms = len(coords)
    jmatrix = [[None for _ in range(n_atoms)] for _ in range(n_atoms)]

    # Number the atoms
    numbers = list(range(n_atoms))

    # Determine the connectivity graph
    coords_arr = np.array([np.asarray(c).flatten() for c in coords])
    diffs = coords_arr[:, np.newaxis, :] - coords_arr[np.newaxis, :, :]
    dists = np.linalg.norm(diffs, axis=2)
    proxmatrix = dists < 1.60

    # One-bond J-couplings

    # Get all connected subgraphs up to size 2
    subgraphs = dfpt(sps.csc_matrix(proxmatrix), 2)

    # Loop over subgraphs
    print()
    print('############# ONE-BOND J-COUPLING SUMMARY ###############')

    for n in range(subgraphs.shape[0]):
        # Extract spin indices from boolean row
        row = subgraphs[n, :].toarray().flatten()
        sg_indices = np.where(row)[0]

        # Extract labels, residues and numbers
        spin_labels = [pdb_id[i] for i in sg_indices]
        spin_numbers = [numbers[i] for i in sg_indices]
        spin_resnames = [aa_typ[i] for i in sg_indices]
        spin_resnums = [aa_num[i] for i in sg_indices]

        # Index the spins (sort alphabetically)
        sorted_data = sorted(zip(spin_labels, spin_numbers, spin_resnames, spin_resnums))
        spin_labels = [x[0] for x in sorted_data]
        spin_numbers = [x[1] for x in sorted_data]
        spin_resnames = [x[2] for x in sorted_data]
        spin_resnums = [x[3] for x in sorted_data]

        # Consult the database
        if len(spin_labels) == 1:
            # Inform the user about solitary spins
            print(f'WARNING: solitary spin detected, {spin_resnames[0]}({num2str(spin_resnums[0])}):{spin_labels[0]}')

        else:
            # Build specification string
            key = f'{spin_labels[0]}_{spin_labels[1]}'
            spec = _PAIRS_DB.get(key)

            if spec is None:
                # Complain if nothing found
                print(
                    f'WARNING: unknown atom pair or unphysical '
                    f'proximity, {key} in residues '
                    f'{spin_resnames[0]}({num2str(spin_resnums[0])}), '
                    f'{spin_resnames[1]}({num2str(spin_resnums[1])})'
                )

            else:
                # Write the array
                jmatrix[spin_numbers[0]][spin_numbers[1]] = spec

                # Report to the user
                la = f'{spin_resnames[0]}({num2str(spin_resnums[0])}):{spin_labels[0]}'
                lb = f'{spin_resnames[1]}({num2str(spin_resnums[1])}):{spin_labels[1]}'
                print(f'Estimated one-bond J-coupling from {la:<19} to {lb:<19} {spec:>6.1f} Hz')

    # Two-bond J-couplings

    # Get all connected subgraphs up to size 3
    subgraphs = dfpt(sps.csc_matrix(proxmatrix), 3)

    # Loop over subgraphs
    print()
    print('############# TWO-BOND J-COUPLING SUMMARY ###############')

    for n in range(subgraphs.shape[0]):
        # Extract spin indices from boolean row
        row = subgraphs[n, :].toarray().flatten()
        sg_indices = np.where(row)[0]

        # Extract labels, residues and numbers
        spin_labels = [pdb_id[i] for i in sg_indices]
        spin_numbers = [numbers[i] for i in sg_indices]
        spin_resnames = [aa_typ[i] for i in sg_indices]
        spin_resnums = [aa_num[i] for i in sg_indices]

        # Index the spins (sort alphabetically)
        sorted_data = sorted(zip(spin_labels, spin_numbers, spin_resnames, spin_resnums))
        spin_labels = [x[0] for x in sorted_data]
        spin_numbers = [x[1] for x in sorted_data]
        spin_resnames = [x[2] for x in sorted_data]
        spin_resnums = [x[3] for x in sorted_data]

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
            # Build specification string
            key = f'{spin_labels[0]}_{spin_labels[1]}_{spin_labels[2]}'
            specs = _TRIPLES_DB.get(key)

            if specs is None:
                print(
                    f'WARNING: unknown atom triple or unphysical '
                    f'proximity, {key} in amino acids '
                    f'{spin_resnames[0]}({num2str(spin_resnums[0])}), '
                    f'{spin_resnames[1]}({num2str(spin_resnums[1])}), '
                    f'{spin_resnames[2]}({num2str(spin_resnums[2])})'
                )

            elif len(specs) > 1:
                raise ValueError(f'{key} coupling has been specified multiple times in the coupling database.')

            else:
                spec = specs[0]

                # Extract spin numbers from the one-based bond positions
                spin_a = spin_numbers[spec[0] - 1]
                spin_b = spin_numbers[spec[1] - 1]
                spin_c = spin_numbers[spec[2] - 1]

                # Match bonding pattern
                if proxmatrix[spin_a, spin_b] and proxmatrix[spin_b, spin_c]:
                    # Check for collisions
                    if jmatrix[spin_a][spin_c] is not None and key not in _TRIPLES_ALLOWED_COLLISIONS:
                        raise ValueError(
                            f'Atom triple: {key} in amino acids '
                            f'{spin_resnames[0]}({num2str(spin_resnums[0])}), '
                            f'{spin_resnames[1]}({num2str(spin_resnums[1])}), '
                            f'{spin_resnames[2]}({num2str(spin_resnums[2])}) '
                            f'collides with other data.'
                        )

                    else:
                        # Write the array
                        jmatrix[spin_a][spin_c] = spec[3]

                    # Report to the user
                    la = f'{aa_typ[spin_a]}({num2str(aa_num[spin_a])}):{pdb_id[spin_a]}'
                    lc = f'{aa_typ[spin_c]}({num2str(aa_num[spin_c])}):{pdb_id[spin_c]}'
                    print(f'Estimated two-bond J-coupling from {la:<19} to {lc:<19} {jmatrix[spin_a][spin_c]:>6.1f} Hz')

    # Three-bond J-couplings

    # Get all connected subgraphs up to size 4
    subgraphs = dfpt(sps.csc_matrix(proxmatrix), 4)

    # Remove T-shaped subgraphs
    kill_mask = np.zeros(subgraphs.shape[0], dtype=bool)
    for n in range(subgraphs.shape[0]):
        row = subgraphs[n, :].toarray().flatten()
        sg_indices = np.where(row)[0]
        sub_prox = proxmatrix[np.ix_(sg_indices, sg_indices)]
        if np.any(sub_prox.sum(axis=0) == 4):
            kill_mask[n] = True
    keep_idx = np.where(~kill_mask)[0]
    subgraphs = subgraphs[keep_idx, :]

    # Loop over subgraphs
    print()
    print('############# THREE-BOND J-COUPLING SUMMARY ###############')

    for n in range(subgraphs.shape[0]):
        # Extract spin indices from boolean row
        row = subgraphs[n, :].toarray().flatten()
        sg_indices = np.where(row)[0]

        # Extract labels, residues and numbers
        spin_labels = [pdb_id[i] for i in sg_indices]
        spin_numbers = [numbers[i] for i in sg_indices]
        spin_resnames = [aa_typ[i] for i in sg_indices]
        spin_resnums = [aa_num[i] for i in sg_indices]

        # Index the spins (sort alphabetically)
        sorted_data = sorted(zip(spin_labels, spin_numbers, spin_resnames, spin_resnums))
        spin_labels = [x[0] for x in sorted_data]
        spin_numbers = [x[1] for x in sorted_data]
        spin_resnames = [x[2] for x in sorted_data]
        spin_resnums = [x[3] for x in sorted_data]

        # Consult the database
        if len(spin_labels) == 1:
            print(f'WARNING: solitary spin detected, {spin_resnames[0]}({num2str(spin_resnums[0])}):{spin_labels[0]}')

        elif len(spin_labels) == 2:
            print(
                f'WARNING: isolated spin pair detected, '
                f'{spin_resnames[0]}({num2str(spin_resnums[0])}):'
                f'{spin_labels[0]} and '
                f'{spin_resnames[1]}({num2str(spin_resnums[1])}):'
                f'{spin_labels[1]}'
            )

        elif len(spin_labels) == 3:
            print(
                f'WARNING: isolated spin triad detected, '
                f'{spin_resnames[0]}({num2str(spin_resnums[0])}):'
                f'{spin_labels[0]}, '
                f'{spin_resnames[1]}({num2str(spin_resnums[1])}):'
                f'{spin_labels[1]} and '
                f'{spin_resnames[2]}({num2str(spin_resnums[2])}):'
                f'{spin_labels[2]}'
            )

        else:
            # Build specification string
            key = f'{spin_labels[0]}_{spin_labels[1]}_{spin_labels[2]}_{spin_labels[3]}'
            specs = _QUADS_DB.get(key)

            if specs is None:
                print(
                    f'WARNING: unknown atom quad or unphysical '
                    f'proximity, {key} in amino acids '
                    f'{spin_resnames[0]}({num2str(spin_resnums[0])}), '
                    f'{spin_resnames[1]}({num2str(spin_resnums[1])}), '
                    f'{spin_resnames[2]}({num2str(spin_resnums[2])}), '
                    f'{spin_resnames[3]}({num2str(spin_resnums[3])})'
                )

            else:
                # Loop over specifications
                for spec in specs:
                    # Extract spin numbers from the one-based bond positions
                    spin_a = spin_numbers[spec[0] - 1]
                    spin_b = spin_numbers[spec[1] - 1]
                    spin_c = spin_numbers[spec[2] - 1]
                    spin_d = spin_numbers[spec[3] - 1]

                    # Match bonding pattern
                    if proxmatrix[spin_a, spin_b] and proxmatrix[spin_b, spin_c] and proxmatrix[spin_c, spin_d]:
                        # Get Karplus coefficients
                        A, B, C = spec[4]

                        # Get dihedral angle
                        theta = dihedral(coords[spin_a], coords[spin_b], coords[spin_c], coords[spin_d])

                        # Check for collisions
                        if jmatrix[spin_a][spin_d] is not None and key not in _QUADS_ALLOWED_COLLISIONS:
                            raise ValueError(
                                f'atom quad: {key} in amino acids '
                                f'{spin_resnames[0]}'
                                f'({num2str(spin_resnums[0])}), '
                                f'{spin_resnames[1]}'
                                f'({num2str(spin_resnums[1])}), '
                                f'{spin_resnames[2]}'
                                f'({num2str(spin_resnums[2])}), '
                                f'{spin_resnames[3]}'
                                f'({num2str(spin_resnums[3])}) '
                                f'collides with other data.'
                            )

                        else:
                            # Assign the J-coupling
                            cos_t = np.cos(np.radians(theta))
                            jmatrix[spin_a][spin_d] = A * cos_t**2 + B * cos_t + C

                        # Report to the user
                        la = f'{aa_typ[spin_a]}({num2str(aa_num[spin_a])}):{pdb_id[spin_a]}'
                        ld = f'{aa_typ[spin_d]}({num2str(aa_num[spin_d])}):{pdb_id[spin_d]}'
                        print(
                            f'Estimated three-bond J-coupling '
                            f'from {la:<19} to {ld:<19} '
                            f'{jmatrix[spin_a][spin_d]:>6.1f} Hz'
                        )

    return jmatrix


def _grumble(aa_num: list | np.ndarray, aa_typ: list[str], pdb_id: list[str], coords: list[np.ndarray]) -> None:
    """Consistency enforcement."""
    if not isinstance(aa_num, (list, np.ndarray)):
        raise ValueError('aa_num must be a vector of positive integers.')
    if not isinstance(aa_typ, list):
        raise ValueError('aa_typ must be a list of strings.')
    if not isinstance(pdb_id, list):
        raise ValueError('pdb_id must be a list of strings.')
    if not isinstance(coords, list):
        raise ValueError('coords must be a list of 3-vectors.')
    if not (len(aa_num) == len(aa_typ) == len(pdb_id) == len(coords)):
        raise ValueError('all four inputs must have the same number of elements.')


# Niels Bohr, on Dirac's equation:
#
# "Simply put an explanation of the theory on a poster, tack it up
# on a tree in the jungle, and any elephant (a beast noted for its
# wisdom) that passed by would immediately become so engrossed
# trying to figure it out that it could be packed up and delivered
# to the Copenhagen Zoo before it realized anything had happened."
