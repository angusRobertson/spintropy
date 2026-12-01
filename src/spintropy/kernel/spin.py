"""
Database of multiplicities and magnetogyric ratios for stable
and long-lived particles, including spin zero. Syntax:

    multiplicity, gamma = spin(name)

Parameters:

    name   - the name of the isotope, e.g. '15N' or
             '195Pt'; special cases:

               'G'  - ghost spin: gamma=0, mult=1

          'N', 'M'  - neutron, muon

               'E#' - high-spin electron, # is
                      an integer specifying the
                      multiplicity

               'C#' - electromagnetic cavity mo-
                      de, # is an integer speci-
                      fying the number of popu-
                      lation levels

               'V#' - phonon mode, # is an in-
                      teger specifying the num-
                      ber of population levels

               'T#' - transmon, # is an integer
                      specifying the number of
                      energy levels

Outputs:

    gamma         - magnetogyric ratio, rad/(s*Tesla);
                    zero for cavities, phonons, and
                    transmons

    multiplicity  - multiplicity (the number of energy
                    or population levels)

Note: data with no source specified was sourced from Google
      and should be double-checked before running producti-
      on calculations.

Translated from spin.m

MATLAB implementation author(s):

    matthew.krzystyniak@oerc.ox.ac.uk
    a.biternas@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=spin.m

"""

from __future__ import annotations

import re
from spintropy import add_citation


# Isotope database: maps name -> (multiplicity, gamma)
# where gamma is the magnetogyric ratio in rad/(s*T)
ISOTOPE_DATA = {
    # Ghost spin
    'G': (1, 0),  # Spin zero particle
    # Electron
    'E': (2, -1.76085963023e11),  # CODATA 2018
    # Neutron
    'N': (2, -1.83247171e8),  # CODATA 2018
    # Muon
    'M': (2, -8.51615503e8),  # CODATA 2010
    # Hydrogen isotopes
    '1H': (2, 2.6752218744e8),  # CODATA 2018
    '2H': (3, 4.10662791e7),  # NMR Enc. 1996
    '3H': (2, 2.85349779e8),  # NMR Enc. 1996
    # Helium isotopes
    '3He': (2, -2.03801587e8),  # NMR Enc. 1996
    '4He': (1, 0),  # Spin 0 nucleus
    # Lithium isotopes
    '6Li': (3, 3.9371709e7),  # NMR Enc. 1996
    '7Li': (4, 1.03977013e8),  # NMR Enc. 1996
    # Beryllium isotopes
    '9Be': (4, -3.759666e7),  # NMR Enc. 1996
    # Boron isotopes
    '10B': (7, 2.8746786e7),  # NMR Enc. 1996
    '11B': (4, 8.5847044e7),  # NMR Enc. 1996
    # Carbon isotopes
    '12C': (1, 0),  # Spin 0 nucleus
    '13C': (2, 6.728284e7),  # NMR Enc. 1996
    # Nitrogen isotopes
    '14N': (3, 1.9337792e7),  # NMR Enc. 1996
    '15N': (2, -2.71261804e7),  # NMR Enc. 1996
    # Oxygen isotopes
    '16O': (1, 0),  # Spin 0 nucleus
    '17O': (6, -3.62808e7),  # NMR Enc. 1996
    '18O': (1, 0),  # Spin 0 nucleus
    # Fluorine isotopes
    '19F': (2, 2.518148e8),  # NMR Enc. 1996
    # Neon isotopes
    '20Ne': (1, 0),  # Spin 0 nucleus
    '21Ne': (4, -2.11308e7),  # NMR Enc. 1996
    '22Ne': (1, 0),  # Spin 0 nucleus
    # Sodium isotopes
    '23Na': (4, 7.0808493e7),  # NMR Enc. 1996
    # Magnesium isotopes
    '24Mg': (1, 0),  # Spin 0 nucleus
    '25Mg': (6, -1.63887e7),  # NMR Enc. 1996
    '26Mg': (1, 0),  # Spin 0 nucleus
    # Aluminium isotopes
    '27Al': (6, 6.9762715e7),  # NMR Enc. 1996
    # Silicon isotopes
    '28Si': (1, 0),  # Spin 0 nucleus
    '29Si': (2, -5.3190e7),  # NMR Enc. 1996
    '30Si': (1, 0),  # Spin 0 nucleus
    # Phosphorus isotopes
    '31P': (2, 10.8394e7),  # NMR Enc. 1996
    # Sulfur isotopes
    '32S': (1, 0),  # Spin 0 nucleus
    '33S': (4, 2.055685e7),  # NMR Enc. 1996
    '34S': (1, 0),  # Spin 0 nucleus
    '36S': (1, 0),  # Spin 0 nucleus
    # Chlorine isotopes
    '35Cl': (4, 2.624198e7),  # NMR Enc. 1996
    '37Cl': (4, 2.184368e7),  # NMR Enc. 1996
    # Argon isotopes
    '36Ar': (1, 0),  # Spin 0 nucleus
    '38Ar': (1, 0),  # Spin 0 nucleus
    '39Ar': (8, -1.78e7),  # Needs checking
    '40Ar': (1, 0),  # Spin 0 nucleus
    # Potassium isotopes
    '39K': (4, 1.2500608e7),  # NMR Enc. 1996
    '40K': (9, -1.5542854e7),  # NMR Enc. 1996
    '41K': (4, 0.68606808e7),  # NMR Enc. 1996
    # Calcium isotopes
    '40Ca': (1, 0),  # Spin 0 nucleus
    '41Ca': (8, -2.182305e7),  # http://dx.doi.org/10.1103/PhysRevC.63.037301
    '42Ca': (1, 0),  # Spin 0 nucleus
    '43Ca': (8, -1.803069e7),  # NMR Enc. 1996
    '44Ca': (1, 0),  # Spin 0 nucleus
    # Scandium isotopes
    '45Sc': (8, 6.5087973e7),  # NMR Enc. 1996
    # Titanium isotopes
    '46Ti': (1, 0),  # Spin 0 nucleus
    '47Ti': (6, -1.5105e7),  # NMR Enc. 1996
    '48Ti': (1, 0),  # Spin 0 nucleus
    '49Ti': (8, -1.51095e7),  # NMR Enc. 1996
    '50Ti': (1, 0),  # Spin 0 nucleus
    # Vanadium isotopes
    '50V': (13, 2.6706490e7),  # NMR Enc. 1996
    '51V': (8, 7.0455117e7),  # NMR Enc. 1996
    # Chromium isotopes
    '52Cr': (1, 0),  # Spin 0 nucleus
    '53Cr': (4, -1.5152e7),  # NMR Enc. 1996
    '54Cr': (1, 0),  # Spin 0 nucleus
    # Manganese isotopes
    '55Mn': (6, 6.6452546e7),  # NMR Enc. 1996
    # Iron isotopes
    '54Fe': (1, 0),  # Spin 0 nucleus
    '56Fe': (1, 0),  # Spin 0 nucleus
    '57Fe': (2, 0.8680624e7),  # NMR Enc. 1996
    '58Fe': (1, 0),  # Spin 0 nucleus
    # Cobalt isotopes
    '59Co': (8, 6.332e7),  # NMR Enc. 1996
    # Nickel isotopes
    '60Ni': (1, 0),  # Spin 0 nucleus
    '61Ni': (4, -2.3948e7),  # NMR Enc. 1996
    '62Ni': (1, 0),  # Spin 0 nucleus
    '64Ni': (1, 0),  # Spin 0 nucleus
    # Copper isotopes
    '63Cu': (4, 7.1117890e7),  # NMR Enc. 1996
    '65Cu': (4, 7.60435e7),  # NMR Enc. 1996
    # Zinc isotopes
    '64Zn': (1, 0),  # Spin 0 nucleus
    '66Zn': (1, 0),  # Spin 0 nucleus
    '67Zn': (6, 1.676688e7),  # NMR Enc. 1996
    '68Zn': (1, 0),  # Spin 0 nucleus
    # Gallium isotopes
    '69Ga': (4, 6.438855e7),  # NMR Enc. 1996
    '71Ga': (4, 8.181171e7),  # NMR Enc. 1996
    # Germanium isotopes
    '70Ge': (1, 0),  # Spin 0 nucleus
    '72Ge': (1, 0),  # Spin 0 nucleus
    '73Ge': (10, -0.9722881e7),  # NMR Enc. 1996
    '74Ge': (1, 0),  # Spin 0 nucleus
    # Arsenic isotopes
    '75As': (4, 4.596163e7),  # NMR Enc. 1996
    # Selenium isotopes
    '74Se': (1, 0),  # Spin 0 nucleus
    '76Se': (1, 0),  # Spin 0 nucleus
    '77Se': (2, 5.1253857e7),  # NMR Enc. 1996
    '78Se': (1, 0),  # Spin 0 nucleus
    # Bromine isotopes
    '79Br': (4, 6.725616e7),  # NMR Enc. 1996
    '81Br': (4, 7.249776e7),  # NMR Enc. 1996
    # Krypton isotopes
    '80Kr': (1, 0),  # Spin 0 nucleus
    '82Kr': (1, 0),  # Spin 0 nucleus
    '83Kr': (10, -1.03310e7),  # NMR Enc. 1996
    '84Kr': (1, 0),  # Spin 0 nucleus
    '86Kr': (1, 0),  # Spin 0 nucleus
    # Rubidium isotopes
    '85Rb': (6, 2.5927050e7),  # NMR Enc. 1996
    '87Rb': (4, 8.786400e7),  # NMR Enc. 1996
    # Strontium isotopes
    '84Sr': (1, 0),  # Spin 0 nucleus
    '86Sr': (1, 0),  # Spin 0 nucleus
    '87Sr': (10, -1.1639376e7),  # NMR Enc. 1996
    '88Sr': (1, 0),  # Spin 0 nucleus
    # Yttrium isotopes
    '89Y': (2, -1.3162791e7),  # NMR Enc. 1996
    # Zirconium isotopes
    '90Zr': (1, 0),  # Spin 0 nucleus
    '91Zr': (6, -2.49743e7),  # NMR Enc. 1996
    '92Zr': (1, 0),  # Spin 0 nucleus
    '94Zr': (1, 0),  # Spin 0 nucleus
    # Niobium isotopes
    '93Nb': (10, 6.5674e7),  # NMR Enc. 1996
    # Molybdenum isotopes
    '92Mo': (1, 0),  # Spin 0 nucleus
    '94Mo': (1, 0),  # Spin 0 nucleus
    '95Mo': (6, -1.7514e7),  # Needs checking
    '96Mo': (1, 0),  # Spin 0 nucleus
    '97Mo': (6, -1.7884e7),  # Needs checking
    '98Mo': (1, 0),  # Spin 0 nucleus
    # Technetium isotopes
    '99Tc': (10, 6.0503e7),  # Needs checking
    # Ruthenium isotopes
    '96Ru': (1, 0),  # Spin 0 nucleus
    '98Ru': (1, 0),  # Spin 0 nucleus
    '99Ru': (6, -1.2286e7),  # Needs checking
    '100Ru': (1, 0),  # Spin 0 nucleus
    '101Ru': (6, -1.3773e7),  # Needs checking
    '102Ru': (1, 0),  # Spin 0 nucleus
    '104Ru': (1, 0),  # Spin 0 nucleus
    # Rhodium isotopes
    '103Rh': (2, -0.8468e7),  # NMR Enc. 1996
    # Palladium isotopes
    '102Pd': (1, 0),  # Spin 0 nucleus
    '104Pd': (1, 0),  # Spin 0 nucleus
    '105Pd': (6, -1.2305e7),  # Needs checking
    '106Pd': (1, 0),  # Spin 0 nucleus
    '108Pd': (1, 0),  # Spin 0 nucleus
    '110Pd': (1, 0),  # Spin 0 nucleus
    # Silver isotopes
    '107Ag': (2, -1.0889181e7),  # NMR Enc. 1996
    '109Ag': (2, -1.2518634e7),  # NMR Enc. 1996
    # Cadmium isotopes
    '106Cd': (1, 0),  # Spin 0 nucleus
    '108Cd': (1, 0),  # Spin 0 nucleus
    '110Cd': (1, 0),  # Spin 0 nucleus
    '111Cd': (2, -5.6983131e7),  # NMR Enc. 1996
    '112Cd': (1, 0),  # Spin 0 nucleus
    '113Cd': (2, -5.9609153e7),  # NMR Enc. 1996
    '114Cd': (1, 0),  # Spin 0 nucleus
    '116Cd': (1, 0),  # Spin 0 nucleus
    # Indium isotopes
    '113In': (10, 5.8845e7),  # NMR Enc. 1996
    '115In': (10, 5.8972e7),  # NMR Enc. 1996
    # Tin isotopes
    '112Sn': (1, 0),  # Spin 0 nucleus
    '114Sn': (1, 0),  # Spin 0 nucleus
    '115Sn': (2, -8.8013e7),  # NMR Enc. 1996
    '116Sn': (1, 0),  # Spin 0 nucleus
    '117Sn': (2, -9.58879e7),  # NMR Enc. 1996
    '118Sn': (1, 0),  # Spin 0 nucleus
    '119Sn': (2, -10.0317e7),  # NMR Enc. 1996
    '120Sn': (1, 0),  # Spin 0 nucleus
    '122Sn': (1, 0),  # Spin 0 nucleus
    '124Sn': (1, 0),  # Spin 0 nucleus
    # Antimony isotopes
    '121Sb': (6, 6.4435e7),  # NMR Enc. 1996
    '123Sb': (8, 3.4892e7),  # NMR Enc. 1996
    # Tellurium isotopes
    '120Te': (1, 0),  # Spin 0 nucleus
    '122Te': (1, 0),  # Spin 0 nucleus
    '123Te': (2, -7.059098e7),  # NMR Enc. 1996
    '124Te': (1, 0),  # Spin 0 nucleus
    '125Te': (2, -8.5108404e7),  # NMR Enc. 1996
    '126Te': (1, 0),  # Spin 0 nucleus
    '128Te': (1, 0),  # Spin 0 nucleus
    '130Te': (1, 0),  # Spin 0 nucleus
    # Iodine isotopes
    '127I': (6, 5.389573e7),  # NMR Enc. 1996
    # Xenon isotopes
    '124Xe': (1, 0),  # Spin 0 nucleus
    '126Xe': (1, 0),  # Spin 0 nucleus
    '128Xe': (1, 0),  # Spin 0 nucleus
    '129Xe': (2, -7.452103e7),  # NMR Enc. 1996
    '130Xe': (1, 0),  # Spin 0 nucleus
    '131Xe': (4, 2.209076e7),  # NMR Enc. 1996
    '132Xe': (1, 0),  # Spin 0 nucleus
    '134Xe': (1, 0),  # Spin 0 nucleus
    '136Xe': (1, 0),  # Spin 0 nucleus
    # Caesium isotopes
    '133Cs': (8, 3.5332539e7),  # NMR Enc. 1996
    # Barium isotopes
    '130Ba': (1, 0),  # Spin 0 nucleus
    '132Ba': (1, 0),  # Spin 0 nucleus
    '134Ba': (1, 0),  # Spin 0 nucleus
    '135Ba': (4, 2.65750e7),  # NMR Enc. 1996
    '136Ba': (1, 0),  # Spin 0 nucleus
    '137Ba': (4, 2.99295e7),  # NMR Enc. 1996
    '138Ba': (1, 0),  # Spin 0 nucleus
    # Lanthanum isotopes
    '138La': (11, 3.557239e7),  # NMR Enc. 1996
    '139La': (8, 3.8083318e7),  # NMR Enc. 1996
    # Cerium isotopes
    '136Ce': (1, 0),  # Spin 0 nucleus
    '138Ce': (1, 0),  # Spin 0 nucleus
    '139Ce': (6, 2.906e7),  # Needs checking
    '140Ce': (1, 0),  # Spin 0 nucleus
    '142Ce': (1, 0),  # Spin 0 nucleus
    # Praseodymium isotopes
    '141Pr': (6, 8.1907e7),  # NMR Enc. 1996
    # Neodymium isotopes
    '142Nd': (1, 0),  # Spin 0 nucleus
    '143Nd': (8, -1.457e7),  # NMR Enc. 1996
    '144Nd': (1, 0),  # Spin 0 nucleus
    '145Nd': (8, -0.898e7),  # NMR Enc. 1996
    '146Nd': (1, 0),  # Spin 0 nucleus
    '148Nd': (1, 0),  # Spin 0 nucleus
    '150Nd': (1, 0),  # Spin 0 nucleus
    # Promethium isotopes
    '147Pm': (8, 3.613e7),  # NMR Enc. 1996
    # Samarium isotopes
    '144Sm': (1, 0),  # Spin 0 nucleus
    '147Sm': (8, -1.115e7),  # NMR Enc. 1996
    '148Sm': (1, 0),  # Spin 0 nucleus
    '149Sm': (8, -0.9192e7),  # NMR Enc. 1996
    '150Sm': (1, 0),  # Spin 0 nucleus
    '152Sm': (1, 0),  # Spin 0 nucleus
    '154Sm': (1, 0),  # Spin 0 nucleus
    # Europium isotopes
    '151Eu': (6, 6.6510e7),  # NMR Enc. 1996
    '153Eu': (6, 2.9369e7),  # NMR Enc. 1996
    # Gadolinium isotopes
    '152Gd': (1, 0),  # Spin 0 nucleus
    '154Gd': (1, 0),  # Spin 0 nucleus
    '155Gd': (4, -0.82132e7),  # NMR Enc. 1996
    '156Gd': (1, 0),  # Spin 0 nucleus
    '157Gd': (4, -1.0769e7),  # NMR Enc. 1996
    '158Gd': (1, 0),  # Spin 0 nucleus
    '160Gd': (1, 0),  # Spin 0 nucleus
    # Terbium isotopes
    '159Tb': (4, 6.4306e7),  # Needs checking
    # Dysprosium isotopes
    '156Dy': (1, 0),  # Spin 0 nucleus
    '158Dy': (1, 0),  # Spin 0 nucleus
    '160Dy': (1, 0),  # Spin 0 nucleus
    '161Dy': (6, -0.9201e7),  # NMR Enc. 1996
    '162Dy': (1, 0),  # Spin 0 nucleus
    '163Dy': (6, 1.289e7),  # NMR Enc. 1996
    '164Dy': (1, 0),  # Spin 0 nucleus
    # Holmium isotopes
    '165Ho': (8, 5.710e7),  # NMR Enc. 1996
    # Erbium isotopes
    '162Er': (1, 0),  # Spin 0 nucleus
    '164Er': (1, 0),  # Spin 0 nucleus
    '166Er': (1, 0),  # Spin 0 nucleus
    '167Er': (8, -0.77157e7),  # NMR Enc. 1996
    '168Er': (1, 0),  # Spin 0 nucleus
    '170Er': (1, 0),  # Spin 0 nucleus
    # Thulium isotopes
    '169Tm': (2, -2.218e7),  # NMR Enc. 1996
    # Ytterbium isotopes
    '168Yb': (1, 0),  # Spin 0 nucleus
    '170Yb': (1, 0),  # Spin 0 nucleus
    '171Yb': (2, 4.7288e7),  # NMR Enc. 1996
    '172Yb': (1, 0),  # Spin 0 nucleus
    '173Yb': (6, -1.3025e7),  # NMR Enc. 1996
    '174Yb': (1, 0),  # Spin 0 nucleus
    '176Yb': (1, 0),  # Spin 0 nucleus
    # Lutetium isotopes
    '175Lu': (8, 3.0552e7),  # NMR Enc. 1996
    '176Lu': (15, 2.1684e7),  # NMR Enc. 1996
    # Hafnium isotopes
    '174Hf': (1, 0),  # Spin 0 nucleus
    '176Hf': (1, 0),  # Spin 0 nucleus
    '177Hf': (8, 1.086e7),  # NMR Enc. 1996
    '178Hf': (1, 0),  # Spin 0 nucleus
    '179Hf': (10, -0.6821e7),  # NMR Enc. 1996
    '180Hf': (1, 0),  # Spin 0 nucleus
    # Tantalum isotopes
    '180Ta': (1, 0),  # Spin 0 nucleus
    '181Ta': (8, 3.2438e7),  # NMR Enc. 1996
    # Tungsten isotopes
    '180W': (1, 0),  # Spin 0 nucleus
    '182W': (1, 0),  # Spin 0 nucleus
    '183W': (2, 1.1282403e7),  # NMR Enc. 1996
    '184W': (1, 0),  # Spin 0 nucleus
    '186W': (1, 0),  # Spin 0 nucleus
    # Rhenium isotopes
    '185Re': (6, 6.1057e7),  # NMR Enc. 1996
    '187Re': (6, 6.1682e7),  # NMR Enc. 1996
    # Osmium isotopes
    '184Os': (1, 0),  # Spin 0 nucleus
    '186Os': (1, 0),  # Spin 0 nucleus
    '187Os': (2, 0.6192895e7),  # NMR Enc. 1996
    '188Os': (1, 0),  # Spin 0 nucleus
    '189Os': (4, 2.10713e7),  # NMR Enc. 1996
    '190Os': (1, 0),  # Spin 0 nucleus
    '192Os': (1, 0),  # Spin 0 nucleus
    # Iridium isotopes
    '191Ir': (4, 0.4812e7),  # NMR Enc. 1996
    '193Ir': (4, 0.5227e7),  # NMR Enc. 1996
    # Platinum isotopes
    '190Pt': (1, 0),  # Spin 0 nucleus
    '192Pt': (1, 0),  # Spin 0 nucleus
    '194Pt': (1, 0),  # Spin 0 nucleus
    '195Pt': (2, 5.8385e7),  # NMR Enc. 1996
    '196Pt': (1, 0),  # Spin 0 nucleus
    '198Pt': (1, 0),  # Spin 0 nucleus
    # Gold isotopes
    '197Au': (4, 0.473060e7),  # NMR Enc. 1996
    # Mercury isotopes
    '196Hg': (1, 0),  # Spin 0 nucleus
    '198Hg': (1, 0),  # Spin 0 nucleus
    '199Hg': (2, 4.8457916e7),  # NMR Enc. 1996
    '200Hg': (1, 0),  # Spin 0 nucleus
    '201Hg': (4, -1.788769e7),  # NMR Enc. 1996
    '202Hg': (1, 0),  # Spin 0 nucleus
    '204Hg': (1, 0),  # Spin 0 nucleus
    # Thallium isotopes
    '203Tl': (2, 15.5393338e7),  # NMR Enc. 1996
    '205Tl': (2, 15.6921808e7),  # NMR Enc. 1996
    # Lead isotopes
    '204Pb': (1, 0),  # Spin 0 nucleus
    '206Pb': (1, 0),  # Spin 0 nucleus
    '207Pb': (2, 5.58046e7),  # NMR Enc. 1996
    '208Pb': (1, 0),  # Spin 0 nucleus
    # Bismuth isotopes
    '209Bi': (10, 4.3750e7),  # NMR Enc. 1996
    # Polonium isotopes
    '209Po': (2, 7.4e7),  # NMR Enc. 1996
    # Actinium isotopes
    '227Ac': (4, 3.5e7),  # NMR Enc. 1996
    # Thorium isotopes
    '229Th': (6, 0.40e7),  # NMR Enc. 1996
    # Protactinium isotopes
    '231Pa': (4, 3.21e7),  # NMR Enc. 1996
    # Uranium isotopes
    '235U': (8, -0.4926e7),  # Needs checking
    # Neptunium isotopes
    '237Np': (6, 3.1e7),  # NMR Enc. 1996
    # Plutonium isotopes
    '239Pu': (2, 0.972e7),  # NMR Enc. 1996
    # Americium isotopes
    '241Am': (6, 1.54e7),  # NMR Enc. 1996
    '243Am': (6, 1.54e7),  # NMR Enc. 1996
    # Curium isotopes
    '247Cm': (10, 0.20e7),  # NMR Enc. 1996
}

# Isotopes with no data available in the current NMR literature
_NO_DATA_ISOTOPES = {'210At', '222Rn', '223Fr', '226Ra', '247Bk', '251Cf', '252Es', '253Es', '257Fm', '258Md', '259No'}


@add_citation('Buck2001', 'Calcium-41 nuclear magnetic moment')
def spin(name: str) -> tuple[int, float]:
    """
    Returns the multiplicity and magnetogyric ratio for a
    given isotope or particle.

    Parameters
    ----------
    name : str
        The name of the isotope, e.g. '15N', '195Pt', 'E',
        'E3', 'C5', 'V4', 'T3', 'G', 'N', 'M'.

    Returns
    -------
    multiplicity : int
        The number of energy or population levels.

    gamma : float
        Magnetogyric ratio in rad/(s*Tesla). Zero for
        cavities, phonons, and transmons.
    """

    # Check consistency
    _grumble(name)

    # High-spin electrons: E followed by digits
    if name[0] == 'E' and re.match(r'^E\d', name):
        multiplicity = int(name[1:])
        gamma = -1.76085963023e11

        # At least two levels
        if multiplicity < 2:
            raise ValueError('electrons need at least two energy levels.')

        return multiplicity, gamma

    # Cavity modes, phonon modes, and transmons
    # DIV: 7b0f2c4a91d6e35c8af204
    if re.fullmatch(r'[CVT]\d+', name):
        multiplicity = int(name[1:])
        gamma = 0

        # At least 3 levels
        if multiplicity < 3:
            raise ValueError('bosonic modes need at least three energy levels.')

        return multiplicity, gamma

    # Check for isotopes with no available data
    if name in _NO_DATA_ISOTOPES:
        raise ValueError(name + ' - no data available in the current NMR literature.')

    # Look up in the isotope database
    if name in ISOTOPE_DATA:
        multiplicity, gamma = ISOTOPE_DATA[name]
        return multiplicity, gamma

    # Unknown isotope
    raise ValueError(name + ' - unknown isotope.')


def _grumble(name: str) -> None:
    """Consistency enforcement for spin function inputs."""
    if not isinstance(name, str):
        raise ValueError('isotope specification must be a character string.')
