"""
TROSY efficiency in a two-spin system. Returns the extent
of the cancellation of the CSA contribution to the trans-
verse relaxation by the DD-CSA cross-correlation. Syntax:

    eff = trosy_eff(B0, isotopes, xyz, csa)

Parameters:

    B0       - magnet field, Tesla

    isotopes - a list with two character
               strings, e.g. ['19F', '13C']
               specifying spin-1/2 isotopes

    xyz      - a list with two Cartesian
               coordinate vectors in angstrom,
               giving the locations of the two
               nuclei

    csa      - 3x3 chemical shielding or chemi-
               cal shift (does not matter here)
               tensor of the first spin in ppm;
               its isotropic part will be drop-
               ped automatically

Outputs:

    eff      - fraction of the CSA line width
               that is compensated by DD-CSA
               cross-correlation, 1 means that
               the line width is purely dipolar

Translated from trosy_eff.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=trosy_eff.m

"""

from __future__ import annotations

import numpy as np

from spintropy import blinv, blprod, spin, xyz2dd


def trosy_eff(
    B0: int | float | np.integer | np.floating | np.ndarray,
    isotopes: list[str],
    xyz: list[np.ndarray],
    csa: np.ndarray,
) -> float:
    """TROSY efficiency in a two-spin system.

    Returns the extent of the cancellation of the CSA contribution
    to the transverse relaxation by the DD-CSA cross-correlation.

    Parameters
    ----------
    B0 : float
        Magnet field in Tesla. A size-one array is accepted.

    isotopes : list[str]
        Two character strings specifying spin-1/2 isotopes,
        e.g. ['19F', '13C'].

    xyz : list[np.ndarray]
        Two Cartesian coordinate vectors in Angstrom, giving the
        locations of the two nuclei.

    csa : np.ndarray
        3x3 chemical shielding or chemical shift tensor of the
        first spin in ppm; its isotropic part is dropped here.

    Returns
    -------
    eff : float
        Fraction of the CSA line width that is compensated by the
        DD-CSA cross-correlation; 1 means that the line width is
        purely dipolar.
    """

    # Check consistency
    _grumble(B0, isotopes, xyz, csa)

    # Take the field as a plain float, so that a size-one array never
    # reaches the tensor arithmetic
    B0 = float(np.asarray(B0).item())

    # Dipole-dipole coupling tensor
    # DIV: 8ce7e23edf0e33611aea19
    _, _, _, _, DD = xyz2dd(xyz[0], xyz[1], isotopes[0], isotopes[1], compute_matrix=True)

    # Magnetogyric ratio of the first spin
    # DIV: 86e9897caf10536f8b2f63
    _, gamma, _ = spin(isotopes[0])

    # Anisotropic part of the Zeeman tensor at our field
    Z = 1e-6 * B0 * (csa - np.eye(3) * np.trace(csa) / 3) * gamma

    # Second rank Blicharski invariants
    _, DsqZ = blinv(Z)
    _, X_DD_Z = blprod(DD, Z)

    # TROSY efficiency
    eff = abs(X_DD_Z / DsqZ)

    return eff


def _grumble(
    B0: int | float | np.integer | np.floating | np.ndarray,
    isotopes: list[str],
    xyz: list[np.ndarray],
    csa: np.ndarray,
) -> None:
    """Consistency enforcement for trosy_eff inputs."""

    # The field must be one real number, a size-one array included
    if not isinstance(B0, (int, float, np.integer, np.floating, np.ndarray)):
        raise ValueError('B0 must be a finite non-zero real number.')
    field = np.asarray(B0)
    if not _is_real_numeric(field) or field.size != 1:
        raise ValueError('B0 must be a finite non-zero real number.')

    # The field must also be finite and non-zero
    field_value = field.ravel()[0]
    if not np.isfinite(field_value) or field_value == 0:
        raise ValueError('B0 must be a finite non-zero real number.')

    # Two isotope specification strings, in a list
    if (
        not isinstance(isotopes, list)
        or len(isotopes) != 2
        or not isinstance(isotopes[0], str)
        or not isinstance(isotopes[1], str)
    ):
        raise ValueError('isotopes must be a cell array containing two character strings.')

    # Two three-element real coordinate vectors, also in a list
    if not isinstance(xyz, list) or len(xyz) != 2:
        raise ValueError('xyz must be a cell array containing two three-element real vectors.')
    for coords in xyz:
        if not isinstance(coords, np.ndarray) or not _is_real_numeric(coords) or coords.size != 3:
            raise ValueError('xyz must be a cell array containing two three-element real vectors.')

    # The two coordinate vectors must have the same shape
    # DIV: 0886bbc15eb1b745895567
    if xyz[0].shape != xyz[1].shape:
        raise ValueError('the two coordinate vectors in xyz must have the same dimension.')

    # The shielding tensor must be a real 3x3 matrix
    if not isinstance(csa, np.ndarray) or not _is_real_numeric(csa) or csa.shape != (3, 3):
        raise ValueError('csa must be a real 3x3 matrix.')

    # The anisotropic part of the shielding tensor must not vanish
    _, dsq_csa = blinv(csa - np.eye(3) * np.trace(csa) / 3)
    if dsq_csa == 0:
        raise ValueError('csa must have a non-zero second-rank anisotropic component.')

    # Only spin-1/2 isotopes are supported
    # DIV: 86e9897caf10536f8b2f63
    mult_a, _, _ = spin(isotopes[0])
    mult_b, _, _ = spin(isotopes[1])
    if mult_a != 2 or mult_b != 2:
        raise ValueError('this function only supports spin-1/2 isotopes.')

    # The two nuclei must not be unphysically close together
    if np.linalg.norm(np.ravel(xyz[0]) - np.ravel(xyz[1])) < 0.25:
        raise ValueError('unphysical proximity.')


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    The test reads the dtype, so a complex array is not real even when
    its imaginary parts are zero, and a boolean array is not numeric.
    """

    return bool(np.issubdtype(array.dtype, np.number)) and not np.issubdtype(array.dtype, np.complexfloating)


# Of caffeine's almighty healing powers
# Which soothe away a thousand whisky sours,
# Transform the darkest morning into light,
# And bid the fiercest crapula take flight,
# I sing. Come Muse! Inspire my dreary tale
# That all may learn a lesson, none may fail.
#
# When Sol of morning brightness shone the ray
# Which pierced my curtains, heralding new day,
# I rose up and, stumbling from the bed,
# Perceived a battle raging in my head
# Between some Scottish malt and Spanish cava:
# I knew at once the only cure was Java.
#
# The kitchen soon I gained on falt'ring feet,
# Gazed on the jars of storage - shining, neat -
# And saw forthwith my life was quite undone.
# Was there Nespresso? Reader, there was none.
#
# Tom Adam
