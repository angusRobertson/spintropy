"""
Correlation order selection function - keeps only the specified orders
of spin correlation in the state vector. This is useful as an analyti-
cal replacement for complicated phase cycles. Syntax:

    rho = correlation(spin_system, rho, orders, spins)

Parameters:

    rho     -  a state vector or a horizontal stack thereof;
               in zeeman-hilb, a density matrix or a horizon-
               tal stack thereof

    orders  -  a vector of correlation orders to keep; a single
               integer is a vector of one

    spins   -  which spins to consider (e.g. '1H', '13C', 'all')

Outputs:

    rho     - the state vector with the undesired orders of
              spin correlations zeroed out

Note: this function requires sphten-liouv, zeeman-liouv, or zeeman-
      hilb formalism; Fokker-Planck direct products are supported in
      the Liouville space formalisms. In the Zeeman formalisms the
      selection is an exact projection built from per-spin identity
      component channels because correlation order is not diagonal
      in the Zeeman basis; zeeman-hilb density matrices are stretch-
      ed into Liouville space, filtered there, and folded back.

Translated from correlation.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=correlation.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import report
from spintropy.kernel.backend import is_gpu, issparse_any, to_gpu


def _identity_channel(mults: np.ndarray, spin: int) -> sps.spmatrix:
    """The identity component channel of one spin, as a Liouville space projector.

    Sums kron(conj(A), A) / mult over the whole matrix unit basis of that
    spin's Hilbert space factor, so that the result projects onto the part
    of a stretched density matrix that is proportional to unity on it.
    """

    # Hilbert space dimensions of the system, of the spin, and on either side of it
    dim = int(np.prod(mults))
    mult = int(mults[spin])
    left = int(np.prod(mults[:spin])) if spin > 0 else 1
    right = int(np.prod(mults[spin + 1 :])) if spin + 1 < mults.size else 1

    # Sum the projectors over every matrix unit of the spin's factor
    channel = sps.csc_matrix((dim**2, dim**2), dtype=complex)
    for p in range(mult):
        for q in range(mult):
            unit = sps.csc_matrix(([1.0], ([p], [q])), shape=(mult, mult))
            A = sps.kron(sps.kron(sps.eye(left), unit), sps.eye(right), format='csc')
            channel = channel + sps.kron(A.conj(), A, format='csc') / mult
    return channel


# DIV: 3c7d5e18ab904f62c1de70
def _numel(rho: np.ndarray | sps.spmatrix) -> int:
    """The number of array positions, stored or not."""

    # scipy's .size is the stored-element count on a sparse matrix
    return int(np.prod(rho.shape))


def correlation(
    spin_system: dict,
    rho: np.ndarray | sps.spmatrix,
    orders: int | float | np.integer | np.floating | list[int] | list[float] | tuple | np.ndarray,
    spins: str | list[int] | list[float] | np.ndarray = 'all',
) -> np.ndarray:
    """Correlation order selection function - keeps only
    the specified orders of spin correlation."""

    # Check consistency
    _grumble(spin_system, rho, orders, spins)

    # Correlation orders as a flat vector
    # DIV: 8fdd8bf4cbbce24ee53a66
    orders = np.ravel(orders, order='F')

    # Store dimension statistics
    spn_dim = spin_system['bas']['basis'].shape[0]
    if spin_system['bas']['formalism'] == 'zeeman-hilb':
        spn_dim = spn_dim**2
    spc_dim = _numel(rho) // spn_dim
    problem_dims = rho.shape

    # Fold indirect dimensions
    # DIV: 5f2a9c0be7314d8ab6c229
    if sps.issparse(rho):
        rho = rho.toarray()
    elif is_gpu(rho):
        rho = rho.copy()
    else:
        rho = np.asarray(rho).copy()
    rho = rho.reshape((spn_dim, spc_dim), order='F')

    # Parse the spin specification
    if not isinstance(spins, (list, np.ndarray)):
        if spins == 'all':
            spins = list(range(len(spin_system['comp']['isotopes'])))
        else:
            spins = [n for n, iso in enumerate(spin_system['comp']['isotopes']) if iso == spins]
    else:
        # The check has made sure the values are integral, and numpy indexes only with an integer type
        spins = np.asarray(spins).astype(int)

    # Decide how to proceed
    if spin_system['bas']['formalism'] == 'sphten-liouv':
        # Compute the order of correlation for each basis state
        orders_present = np.asarray(np.sum(spin_system['bas']['basis'][:, spins].astype(bool), axis=1)).ravel()

        # Wipe all correlation orders except those specified by the user
        state_mask = np.zeros(spin_system['bas']['basis'].shape[0], dtype=bool)
        for n in orders:
            state_mask = state_mask | (orders_present == n)

        # Apply the mask
        rho[~state_mask, :] = 0

    else:
        # Hilbert space dimension and multiplicities
        mults = np.asarray(spin_system['comp']['mults'], dtype=int)

        # Identity component channels of the selected spins
        idch = [_identity_channel(mults, k) for k in spins]

        # The channels join a device state on the device, once, before the products
        # DIV: d80cb01c00a5a2b178b7dc
        if is_gpu(rho):
            idch = to_gpu(idch)

        # Generating function samples on the roots of unity
        nsel = len(spins)
        gsam = []
        for j in range(nsel + 1):
            gs = rho
            x = np.exp(2j * np.pi * j / (nsel + 1))
            for n in range(nsel):
                gs = idch[n] @ gs + x * (gs - idch[n] @ gs)
            gsam.append(gs)

        # Discrete Fourier weights of the correlation orders to keep
        okords = np.asarray([n for n in orders if 0 <= n <= nsel], dtype=float)
        wts = np.zeros(nsel + 1, dtype=complex)
        for j in range(nsel + 1):
            wts[j] = np.sum(np.exp(-2j * np.pi * okords * j / (nsel + 1))) / (nsel + 1)

        # Assemble the projected state
        rho = wts[0] * gsam[0]
        for j in range(1, nsel + 1):
            rho = rho + wts[j] * gsam[j]

    # Unfold indirect dimensions
    rho = rho.reshape(problem_dims, order='F')

    # Report overly destructive calls
    if np.linalg.norm(rho, 1) < 1e-10:
        report(spin_system, 'WARNING - all magnetization appears to have been destroyed by this call.')

    return rho


def _grumble(
    spin_system: dict,
    rho: np.ndarray | sps.spmatrix,
    correlation_orders: int | float | np.integer | np.floating | list[int] | list[float] | tuple | np.ndarray,
    spins: str | list[int] | list[float] | np.ndarray,
) -> None:
    """Consistency enforcement for correlation."""

    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv', 'zeeman-hilb'):
        raise ValueError(
            'analytical correlation order selection is only available for '
            'sphten-liouv, zeeman-liouv, and zeeman-hilb formalisms.'
        )

    if not (isinstance(rho, np.ndarray) or issparse_any(rho) or is_gpu(rho)):
        raise ValueError('the state vector(s) must be numeric.')

    correlation_orders = np.asarray(correlation_orders)
    if not np.issubdtype(correlation_orders.dtype, np.integer) and not np.issubdtype(
        correlation_orders.dtype, np.floating
    ):
        raise ValueError('correlation_orders parameter must be a vector of non-negative integers.')

    # The correlation orders must form a non-empty vector
    # DIV: 17891497bb15fc7163258f
    if (
        correlation_orders.size == 0
        or correlation_orders.ndim > 2
        or (correlation_orders.ndim == 2 and min(correlation_orders.shape) != 1)
    ):
        raise ValueError('correlation_orders parameter must be a vector of non-negative integers.')
    if np.any(correlation_orders < 0) or np.any(correlation_orders % 1 != 0):
        raise ValueError('correlation_orders parameter must be a vector of non-negative integers.')

    # Numeric spin specifications are index lists
    # DIV: d0ab75beb952970288e9ff
    spin_indices = None
    if isinstance(spins, (list, np.ndarray)):
        try:
            candidate = np.asarray(spins)
        except (TypeError, ValueError):
            candidate = None
        if candidate is not None and np.issubdtype(candidate.dtype, np.number):
            spin_indices = candidate

    # Anything that is neither a spin index list nor a string is rejected outright
    if spin_indices is None and not isinstance(spins, str):
        raise ValueError("spins parameter must be 'all', an isotope label, or a list of spin numbers.")

    # A numeric specification must be a vector of in-range integer spin indices
    # DIV: db77921fd45ffa304b9efe
    if spin_indices is not None:
        if (
            np.issubdtype(spin_indices.dtype, np.complexfloating)
            or spin_indices.ndim != 1
            or spin_indices.size == 0
            or np.any(spin_indices < 0)
            or np.any(spin_indices >= spin_system['comp']['nspins'])
            or np.any(spin_indices % 1 != 0)
        ):
            raise ValueError('spins parameter must be a vector of valid spin numbers.')

    # A string specification must be 'all' or an isotope that is actually present
    elif spins != 'all' and spins not in spin_system['comp']['isotopes']:
        raise ValueError("spins parameter must be 'all' or an isotope label present in the system.")


# The first iteration of the Spin Dynamics course (http://spindynamics.org)
# was so difficult that every single student had dropped out by about Lecture
# 10. The rest of the course was read to Rusty, Dusty, Scratchy, Patchy and
# Scruffy, the five plastic chairs in IK's office - they made for an excel-
# lent (if a bit shy so far as questions were concerned) audience. To this
# day, the total number of students who verifiably understood the whole of
# that course can be counted on the fingers of one hand.
