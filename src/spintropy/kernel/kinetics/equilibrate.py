"""
Equilibrates linear chemical kinetics and returns a vector of
equilibrium concentrations.

Syntax:

    c = equilibrate(K, c0)

Parameters:

    K   - reaction rate matrix corresponding to dc/dt = K*c,
          where c is the concentration vector

    c0  - vector of initial concentrations

Outputs:

    c   - vector of equilibrium concentrations

Translated from equilibrate.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=equilibrate.m

"""

from __future__ import annotations

import numpy as np

from spintropy import isnumeric, scomponents


def equilibrate(K: np.ndarray, c0: np.ndarray) -> np.ndarray:
    """Equilibrate linear chemical kinetics and return the equilibrium
    concentration vector.

    Parameters
    ----------
    K : numpy.ndarray
        Real square reaction rate matrix (dc/dt = K*c). Columns
        must sum to zero (conservation of matter).

    c0 : numpy.ndarray
        Column vector of non-negative real initial concentrations.

    Returns
    -------
    numpy.ndarray
        Column vector of equilibrium concentrations.
    """

    # Check consistency
    _grumble(K, c0)

    # Take the arguments as real float arrays, turning a row vector of
    # concentrations into a column
    K = np.asarray(np.real(K), dtype=float)
    c0 = np.atleast_2d(np.asarray(np.real(c0), dtype=float))
    if c0.shape[0] == 1 and c0.shape[1] > 1:
        c0 = c0.T

    # Shortcut for zero concentrations
    if np.linalg.norm(c0, 2) == 0:
        return c0.copy()

    # Recursive calls for independent reactions
    indep_rxn_idx = scomponents(K.astype(bool) | K.astype(bool).T)
    unique_labels = np.unique(indep_rxn_idx)
    n_indep_rxns = len(unique_labels)

    if n_indep_rxns > 1:
        c = np.zeros_like(c0)
        for label in unique_labels:
            # Build projection matrix
            mask = indep_rxn_idx == label
            P = np.eye(K.shape[0])[:, mask]
            c += P @ equilibrate(P.T @ K @ P, P.T @ c0)
        return c

    # Normalise the rate scale so that conditioning does not depend on time units
    rate_scale = np.max(np.abs(K))
    if rate_scale > 0:
        K = K / rate_scale

    # Assemble the steady state system
    n = K.shape[1]
    A = np.vstack([np.ones((1, n)), K])
    b = np.vstack([np.array([[np.sum(c0)]]), np.zeros((K.shape[0], 1))])

    # Check condition number
    if np.linalg.cond(A) > 1.0 / np.sqrt(np.finfo(float).eps):
        raise ValueError('kinetic matrix does not constrain the equilibrium.')

    # Solve the system
    c, _, _, _ = np.linalg.lstsq(A, b, rcond=None)

    return c


def _grumble(K: np.ndarray, c0: np.ndarray) -> None:
    """Input validation for equilibrate."""

    # Test K as it was passed, before any cast can drop an imaginary part
    K_raw = np.asarray(K) if isnumeric(K) else None
    if (
        K_raw is None
        or (np.iscomplexobj(K_raw) and np.any(K_raw.imag != 0))
        or K_raw.ndim != 2
        or K_raw.shape[0] != K_raw.shape[1]
    ):
        raise ValueError('K must be a real square matrix.')
    K = np.real(K_raw)

    if not np.all(np.abs(np.sum(K, axis=0)) < 10 * np.finfo(float).eps):
        raise ValueError('K violates conservation of matter: column sums must be zero.')

    # Test c0 as it was passed, then lay a row out as the column the body does
    c0_raw = np.atleast_2d(np.asarray(c0)) if isnumeric(c0) else None
    if c0_raw is not None and (np.iscomplexobj(c0_raw) and np.any(c0_raw.imag != 0)):
        c0_raw = None
    if c0_raw is not None and c0_raw.shape[0] == 1 and c0_raw.shape[1] > 1:
        c0_raw = c0_raw.T
    if c0_raw is None or c0_raw.ndim != 2 or c0_raw.shape[1] != 1 or np.any(np.real(c0_raw) < 0):
        raise ValueError('c0 must be a column vector of non-negative real numbers.')
    c0 = np.real(c0_raw)

    if c0.shape[0] != K.shape[1]:
        raise ValueError('dimension mismatch between K and c0')


# In 2005, psychologists Belinda Board and Katarina Fritzon at the
# University of Surrey, UK, interviewed and gave personality tests
# to high-level British executives and compared their profiles with
# those of criminal psychiatric patients at Broadmoor Hospital in
# the UK. They found that three out of eleven personality disorders
# were actually more common in executives than in the disturbed cri-
# minals. They were:
#
#    Histrionic personality disorder: including superficial charm,
#    insincerity, egocentricity and manipulation.
#
#    Narcissistic personality disorder: including grandiosity,
#    self-focused lack of empathy for others, exploitativeness
#    and independence.
#
#    Obsessive-compulsive personality disorder: including perfec-
#    tionism, excessive devotion to work, rigidity, stubbornness
#    and dictatorial tendencies.
#
# They described these business people as successful psychopaths
# and the criminals as unsuccessful psychopaths.
#
# Wikipedia
