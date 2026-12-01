"""
Computes PCS from the multipole moments of the paramagnetic centre
probability density as described in http://dx.doi.org/10.1039/c6cp05437d.
Equation 33 is used under the assumption that all nuclei are outside
the bounding sphere shown in Figure 1 of the paper. Syntax:

    theo_pcs = lpcs(nxyz, mxyz, ranks, Ilm, chi)

Parameters:

    nxyz  - nuclear coordinates as Nx3 array, in Angstroms

    mxyz  - paramagnetic centre coordinates as [x, y, z],
            in Angstroms

    ranks - array of multipole ranks supplied in Ilm

    Ilm   - list of arrays corresponding to the multipole moments

    chi   - the 3x3 matrix or the five independent elements
            of the susceptibility tensor in cubic Angstroms

Outputs:

    theo_pcs - predicted pseudocontact shift (in ppm) at each
               of the nuclei

Translated from lpcs.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=lpcs.m

"""

from __future__ import annotations

import numpy as np
from spintropy import add_citation, qform2sph, xyz2sph, cg_fast, spher_harmon


@add_citation('Suturina2016', 'Distributed model of mobile spin label PCS')
def lpcs(
    nxyz: np.ndarray, mxyz: np.ndarray, ranks: np.ndarray | list, Ilm: list[np.ndarray], chi: np.ndarray
) -> np.ndarray:
    """Computes PCS from multipole moments of the paramagnetic centre density.

    Parameters
    ----------
    nxyz : np.ndarray
        Nuclear coordinates as Nx3 array, in Angstroms.
    mxyz : np.ndarray
        Paramagnetic centre coordinates as 1x3 array, in Angstroms.
    ranks : array_like
        Array of multipole ranks.
    Ilm : list of np.ndarray
        List of multipole moment arrays.
    chi : np.ndarray
        3x3 susceptibility tensor or 5-element vector of unique components.

    Returns
    -------
    theo_pcs : np.ndarray
        Predicted PCS in ppm at each nucleus.
    """

    # Check consistency
    _grumble(nxyz, mxyz, ranks, Ilm, chi)

    ranks = np.atleast_1d(np.asarray(ranks, dtype=int))
    mxyz = np.asarray(mxyz, dtype=float).ravel()

    # Put the metal at the origin
    nxyz = nxyz - np.tile(mxyz, (nxyz.shape[0], 1))

    # Form the susceptibility tensor
    chi = np.asarray(chi, dtype=float)
    if chi.size == 5:
        chi = chi.ravel()
        chi = np.array([[chi[0], chi[1], chi[2]], [chi[1], chi[3], chi[4]], [chi[2], chi[4], -chi[0] - chi[3]]])

    # Compute the irreducible components
    _, _, chi2 = qform2sph(chi)

    # Build look-up tables for Clebsch-Gordan coefficients
    max_rank = int(np.max(ranks))
    A = np.zeros(max_rank + 1)
    for n in range(max_rank + 1):
        A[n] = cg_fast(n + 2, 0, n, 0, 2, 0)

    B = np.zeros((max_rank + 1, 2 * (max_rank + 1) + 1, 5))
    for n in range(max_rank + 1):
        for p in range(-n, n + 1):
            for q in range(-2, 3):
                B[n, p + n, q + 2] = cg_fast(n + 2, p + q, n, p, 2, q)

    # Convert coordinates to spherical (ensure float for negative exponents)
    r, theta, phi = xyz2sph(nxyz[:, 0], nxyz[:, 1], nxyz[:, 2])
    r = np.asarray(r, dtype=float)

    # Preallocate the answer
    theo_pcs = np.zeros(r.size, dtype=complex)

    # Use Equation 33 from http://dx.doi.org/10.1039/c6cp05437d
    for i in range(len(ranks)):
        rank = ranks[i]

        # Linear indexing takes a row, a column and a bare number alike
        ilm_vector = np.ravel(Ilm[i], order='F')
        for m in range(-rank, rank + 1):
            for mp in range(-2, 3):
                # Compute the sign factor and extract I_lm coefficients
                sgn_m = float(np.sign(m)) if m != 0 else 0.0
                ilm_coeff = sgn_m**m * ilm_vector[abs(m) + rank] + 1j * sgn_m ** (m + 1) * ilm_vector[-abs(m) + rank]

                # Compute spherical harmonic Y_{l+2}^{m+mp}
                ylm = spher_harmon(rank + 2, m + mp, theta, phi)

                # Accumulate
                prefactor = (
                    np.sqrt(20 * (2 * rank + 1) / (np.pi * (2 * rank + 5)))
                    / 12
                    * (2 * rank + 3)
                    * A[rank]
                    * B[rank, m + rank, mp + 2]
                )

                theo_pcs += prefactor * ilm_coeff * chi2[-mp + 2] * r ** (-(rank + 3)) * ylm

    # Clean up and convert to ppm
    theo_pcs = 1e6 * np.real(theo_pcs)

    return theo_pcs


def _grumble(
    nxyz: np.ndarray, mxyz: np.ndarray, ranks: np.ndarray | list, Ilm: list[np.ndarray], chi: np.ndarray
) -> None:
    """Consistency enforcement for lpcs."""
    nxyz = np.asarray(nxyz)
    if (not np.isrealobj(nxyz)) or (not np.all(np.isfinite(nxyz))) or (nxyz.ndim != 2) or (nxyz.shape[1] != 3):
        raise ValueError('nxyz must be an Nx3 array of finite real atomic coordinates.')
    mxyz = np.asarray(mxyz).ravel()
    if (not np.isrealobj(mxyz)) or (mxyz.size != 3) or (not np.all(np.isfinite(mxyz))):
        raise ValueError('mxyz must be a finite real row vector with three elements.')
    ranks = np.asarray(ranks)
    if (
        (not np.isrealobj(ranks))
        or (ranks.ndim > 1)
        or (not np.all(np.isfinite(ranks)))
        or np.any(ranks < 0)
        or np.any(np.mod(ranks, 1) != 0)
    ):
        raise ValueError('ranks must be a vector of finite non-negative real integers.')
    chi = np.asarray(chi)
    if (
        (not np.isrealobj(chi))
        or (not np.all(np.isfinite(chi)))
        or (chi.shape != (3, 3) and (chi.ndim > 1 or chi.size != 5))
    ):
        raise ValueError('chi must be a finite real 3x3 matrix or five-element vector.')
    if not isinstance(Ilm, list) or (len(Ilm) != ranks.size):
        raise ValueError('Ilm should be a list of the same size as ranks.')
    for n in range(ranks.size):
        rank = int(ranks.ravel()[n])
        entry = np.asarray(Ilm[n])
        if (
            (not np.issubdtype(entry.dtype, np.number))
            or (not np.isrealobj(entry))
            or (not np.all(np.isfinite(entry)))
            or (entry.size != (2 * rank + 1))
        ):
            raise ValueError(f'Ilm[{n}] must be a finite real vector with {2 * rank + 1} elements.')
