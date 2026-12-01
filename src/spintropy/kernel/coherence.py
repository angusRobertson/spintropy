"""
Coherence order selection function. Keeps only the specified
orders of coherence in the state vector. This is useful as an analytical
replacement for complicated phase cycles.

Syntax:

    rho = coherence(spin_system, rho, spec)

Parameters:

    rho    - a state vector or a horizontal stack thereof;
             in zeeman-hilb, a density matrix or a horizontal
             stack thereof

    spec   - a list of lists containing the specification of
             which coherences to keep on which spins. For
             example:

                 [['13C', [1, -1]], ['1H', [-1]]]

             keeps the states that have coherence order

                 ((1 OR -1 on 13C) AND (-1 on 1H))

             spins may also be given by number, counted from
             zero: one number, or a row, column or flat vector
             of them, in any numeric type

Outputs:

    rho    - the state vector with the undesired orders of
             spin correlations zeroed out

Note: this function requires sphten-liouv, zeeman-liouv, or zeeman-
      hilb formalism; Fokker-Planck direct products are supported
      in the Liouville space formalisms. In zeeman-hilb, the densi-
      ty matrices are stretched into Liouville space, filtered the-
      re, and folded back.

Translated from coherence.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=coherence.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import iselectron, isnucleus, lin2lm, report
from spintropy.kernel.backend import is_gpu, issparse_any


def _dense_basis(basis: np.ndarray | sps.spmatrix) -> np.ndarray:
    """The basis index table as a dense float array."""

    return np.asarray(basis.toarray() if sps.issparse(basis) else basis, dtype=float)


# DIV: 8bd0c1f6e5a34b27de901c
def _numel(rho: np.ndarray | sps.spmatrix) -> int:
    """The number of array positions, stored or not."""

    # scipy's .size is the stored-element count on a sparse matrix
    return int(np.prod(rho.shape))


def coherence(spin_system: dict, rho: np.ndarray | sps.spmatrix, spec: list[list]) -> np.ndarray:
    """Coherence order selection on a state vector."""

    # Check consistency
    _grumble(spin_system, rho, spec)

    # Store dimension statistics
    spn_dim = spin_system['bas']['basis'].shape[0]
    if spin_system['bas']['formalism'] == 'zeeman-hilb':
        spn_dim = spn_dim**2
    spc_dim = _numel(rho) // spn_dim
    problem_shape = rho.shape

    # Fold indirect dimensions, on a copy so that the caller's array is untouched
    if sps.issparse(rho):
        rho = rho.toarray()
    else:
        rho = rho.copy()
    rho = rho.reshape((spn_dim, spc_dim), order='F')

    # Compute coherence order bookkeeping array
    if spin_system['bas']['formalism'] == 'sphten-liouv':
        # Projection quantum numbers of basis states
        _, M = lin2lm(spin_system['bas']['basis'])

    elif spin_system['bas']['formalism'] == 'zeeman-liouv':
        # Projection quantum numbers of ket and bra indices
        nspins = spin_system['comp']['nspins']
        spns = (np.asarray(spin_system['comp']['mults'], dtype=float) - 1) / 2
        table = _dense_basis(spin_system['bas']['basis'])
        M_ket = spns - table[:, 0:nspins] + 1
        M_bra = spns - table[:, nspins:] + 1

        # Coherence orders of stretched density matrix elements
        M = M_ket - M_bra

    elif spin_system['bas']['formalism'] == 'zeeman-hilb':
        # Projection quantum numbers of the Zeeman basis
        table = _dense_basis(spin_system['bas']['basis'])
        hdim = table.shape[0]
        spns = (np.asarray(spin_system['comp']['mults'], dtype=float) - 1) / 2
        M_lvl = spns - table + 1

        # Coherence orders of stretched density matrix elements
        M = np.tile(M_lvl, (hdim, 1)) - np.kron(M_lvl, np.ones((hdim, 1)))

    # Preallocate state mask array
    state_mask = np.zeros((spn_dim, len(spec)), dtype=bool)

    # Loop over specifications
    for n in range(len(spec)):
        # Parse spin specification
        if isinstance(spec[n][0], str):
            # Symbolic specification
            if spec[n][0] == 'all':
                spins = list(range(len(spin_system['comp']['isotopes'])))
            elif spec[n][0] == 'electrons':
                spins = [k for k, iso in enumerate(spin_system['comp']['isotopes']) if iselectron(iso)]
            elif spec[n][0] == 'nuclei':
                spins = [k for k, iso in enumerate(spin_system['comp']['isotopes']) if isnucleus(iso)]
            else:
                spins = [
                    k
                    for k in range(len(spin_system['comp']['isotopes']))
                    if spin_system['comp']['isotopes'][k] == spec[n][0]
                ]

        else:
            # Specification by spin number, one number or a vector of any orientation
            spins = np.asarray(spec[n][0]).ravel(order='F')

            # The check has made sure the values are integral, and numpy indexes only with an integer type
            if np.issubdtype(spins.dtype, np.floating):
                spins = spins.astype(np.intp)

        # Determine coherence order of each basis state
        coherence_orders_present = np.sum(M[:, spins], axis=1)

        # Wipe all coherence orders except those specified by the user
        allowed_orders = np.atleast_1d(spec[n][1])
        state_mask[:, n] = np.isin(coherence_orders_present, allowed_orders)

    # Intersect state masks
    state_mask = np.all(state_mask, axis=1)

    # Apply the state mask
    rho[~state_mask, :] = 0

    # Unfold indirect dimensions
    rho = rho.reshape(problem_shape, order='F')

    # Report overly destructive calls
    if np.linalg.norm(rho, 1) < 1e-10:
        report(spin_system, 'WARNING - all magnetization appears to have been destroyed by this call.')

    return rho


def _grumble(spin_system: dict, rho: np.ndarray | sps.spmatrix, spec: list[list]) -> None:
    """Input validation for coherence."""

    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv', 'zeeman-hilb'):
        raise ValueError(
            'analytical coherence order selection is only available for '
            'sphten-liouv, zeeman-liouv, and zeeman-hilb formalisms.'
        )

    if not (isinstance(rho, np.ndarray) or issparse_any(rho) or is_gpu(rho)):
        raise ValueError('the state vector(s) must be numeric.')

    if _numel(rho) % spin_system['bas']['basis'].shape[0] != 0:
        raise ValueError('the number of elements in rho must be a multiple of the dimension of the spin state space.')

    if not isinstance(spec, list):
        raise ValueError("spec must be a list of lists, e.g. [['13C', [1, -1]], ['1H', [-1]]]")

    for n in range(len(spec)):
        if not isinstance(spec[n], list) or len(spec[n]) != 2:
            raise ValueError('each element of spec must be a two-element list.')

        if isinstance(spec[n][0], str):
            if spec[n][0] not in ('all', 'electrons', 'nuclei') and spec[n][0] not in spin_system['comp']['isotopes']:
                raise ValueError(
                    "spec spin string must be 'all', 'electrons', 'nuclei', or an isotope present in the system."
                )
        elif isinstance(spec[n][0], (list, tuple, np.ndarray, int, float, np.integer, np.floating)):
            spins = np.atleast_1d(np.asarray(spec[n][0]))

            # The spin numbers must form a vector
            # DIV: 4cfabf78c035c7502553ec
            is_vector = spins.ndim == 1 or (spins.ndim == 2 and 1 in spins.shape)
            if (
                not is_vector
                or not np.isrealobj(spins)
                or np.any(spins < 0)
                or np.any(np.mod(spins, 1) != 0)
                or np.any(spins >= spin_system['comp']['nspins'])
            ):
                raise ValueError('spin numbers in spec must be a vector of positive integers within the system bounds.')
        else:
            raise ValueError(
                "spin specification in spec must be 'all', 'electrons', 'nuclei', an isotope string, "
                'or a vector of spin numbers.'
            )

        orders = np.atleast_1d(np.asarray(spec[n][1]))
        if not np.isrealobj(orders) or np.any(np.mod(orders, 1) != 0):
            raise ValueError('coherence orders in spec must be a vector of real integers.')


# There was a time when men were afraid that somebody would reveal
# some secret of theirs that was unknown to their fellows. Nowadays,
# they're afraid that somebody will name what everybody knows. Have
# you practical people ever thought that that's all it would take
# to blast your whole, big, complex structure, with all your laws
# and guns -- just somebody naming the exact nature of what it is
# you're doing?
#
# Ayn Rand, "Atlas Shrugged"
