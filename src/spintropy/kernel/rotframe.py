"""
Rotating frame transformation with respect to specified spins
to specified order in perturbation theory, using the formalism
described in https://doi.org/10.1063/1.4928978 Syntax:

    Hr = rotframe(spin_system, H0, H, isotope, order)

Parameters:

    spin_system - spin system with assumptions set by assume();
                  the selected isotope must still be in the
                  laboratory frame under those assumptions

    H0      - carrier Hamiltonian with respect to which the
              rotating frame transformation is to be done

    H       - laboratory frame Hamiltonian H0+H1 that is to
              be transformed into the rotating frame

    isotope - string, such as '1H', specifying the spins
              with respect to which the transformation is
              being computed

    order   - perturbation theory order in the rotating
              frame transformation, this may be np.inf

Outputs:

    Hr      - rotating frame Hamiltonian

Notes: the auxiliary matrix method is massively faster than
       either commutator series or diagonalisation.

       Numerical frames are refused for all spins under nmr
       and cavity; electrons under esr, deer, deer-zz, and
       spin-phonon; and spin-1/2 nuclei under qnmr. Nuclei
       under electron-only rotating sets and higher-spin
       nuclei under qnmr remain in the laboratory frame.

       Numerical frames are not implemented for carrier-free
       solid-effect components se_dnp_h+, se_dnp_h-, and
       se_dnp_h0; these are not laboratory Hamiltonians H0+H1.

Translated from rotframe.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rotframe.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, spin, intrep


@add_citation('Goodwin2015', 'Auxiliary matrix formalism')
def rotframe(
    spin_system: dict, H0: np.ndarray | sps.spmatrix, H: np.ndarray | sps.spmatrix, isotope: str, order: int | float
) -> np.ndarray | sps.spmatrix:
    """Rotating frame transformation with respect to specified spins
    to specified order in perturbation theory."""

    # Check consistency
    _grumble(spin_system, H0, H, isotope, order)

    # Compute the period
    formalism = spin_system['bas']['formalism']

    # Get the magnetogyric ratio
    _, gamma_iso, _ = spin(isotope)

    if formalism in ('zeeman-liouv', 'sphten-liouv'):
        # Liouville space period for H0
        T = -2 * np.pi / (gamma_iso * spin_system['inter']['magnet'])

    elif formalism in ('zeeman-hilb', 'zeeman-wavef'):
        # Hilbert space period for H0
        T = -4 * np.pi / (gamma_iso * spin_system['inter']['magnet'])

    else:
        # Complain and bomb out
        raise ValueError('unknown formalism specification.')

    # Run the interaction representation transformation
    Hr = intrep(spin_system, H0, H, T, order)

    return Hr


def _grumble(
    spin_system: dict, H0: np.ndarray | sps.spmatrix, H: np.ndarray | sps.spmatrix, isotope: str, order: int | float
) -> None:
    """Consistency enforcement for rotframe."""

    if not isinstance(isotope, str):
        raise ValueError('isotope must be a character string')

    if 'assumptions' not in spin_system.get('inter', {}):
        raise ValueError('assumption information is missing, call assume() first.')

    if spin_system['inter']['assumptions'] in ('se_dnp_h+', 'se_dnp_h-', 'se_dnp_h0'):
        raise ValueError('numerical frames for solid-effect Hamiltonian components are not implemented.')

    if spin_system['inter']['assumptions'] in ('nmr', 'cavity'):
        raise ValueError('all spins are already in the rotating frame.')

    if spin_system['inter']['assumptions'] in ('esr', 'deer', 'deer-zz', 'spin-phonon') and isotope[0] == 'E':
        raise ValueError('electrons are already in the rotating frame.')

    mult, _, _ = spin(isotope)
    if spin_system['inter']['assumptions'] == 'qnmr' and mult == 2:
        raise ValueError('spin 1/2 nuclei are already in the rotating frame.')

    # Check that H and H0 are exactly Hermitian square matrices, keeping a sparse operand sparse
    for matrix in (H, H0):
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            hermitian = False
        elif sps.issparse(matrix):
            hermitian = (matrix != matrix.conj().T).nnz == 0
        else:
            hermitian = bool(np.array_equal(matrix, matrix.conj().T))
        if not hermitian:
            # KEEP: 86bf761841879f57d1f304
            raise ValueError('both H and C must be Hermitian.')

    if not np.isinf(order):
        # KEEP: 0e3f25a42272e82a281aec
        if not np.isrealobj(order) or order < 0 or order % 1 != 0:
            raise ValueError('order must be a non-negative real integer.')


# Finally, I acknowledge the financial support of EPSRC in its best,
# that is, the responsive mode. This Nobel Prize would be absolutely
# impossible without this mode.  [...]  However, I can offer no nice
# words for the EU Framework Programmes which, except for the Europe-
# an Research Council, can be praised only by europhobes for discre-
# diting the whole idea of an effectively working Europe.
#
# Andre Geim's Nobel Lecture, 2010
