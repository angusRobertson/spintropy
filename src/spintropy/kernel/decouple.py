"""
Obliterates all interactions and populations in the subspace
of states that involve the specified spins in any way. The specified
spins would not contribute to the system dynamics until the Liouvillian
is rebuilt from scratch.

Syntax:

    L, rho = decouple(spin_system, L, rho, spins)

Parameters:

    L      - Liouvillian superoperator or, in zeeman-hilb, the
             Hamiltonian; this may be set to None

    rho    - state vector or a horizontal stack thereof or, in
             zeeman-hilb, a density matrix or a horizontal stack
             thereof; this may be set to None

    spins  - spins to be wiped, specified either by name, e.g.
             ['13C', '1H'], or by a list of numbers, e.g. [0, 1]
             (0-based indexing)

Outputs:

    L      - Liouvillian superoperator with all terms involving
             the target spins set to zero

    rho    - state vector(s) with all populations of the states
             involving the target spins set to zero

Note: this function is an analytical equivalent of a perfect
      decoupling pulse sequence on the specified spins.

Note: this function requires sphten-liouv, zeeman-liouv, or zeeman-
      hilb formalism; Fokker-Planck direct products are supported in
      the Liouville space formalisms. In the Zeeman formalisms the
      operation is an exact projection onto the subspace where the
      decoupled spins carry only their identity component, because
      spin involvement is not diagonal in the Zeeman basis. In
      zeeman-hilb, the Hamiltonian and the density matrices are
      stretched into Liouville space, projected there, and folded
      back; this replaces every decoupled-spin factor of the Hamil-
      tonian by its identity component average.

Translated from decouple.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=decouple.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import Polyadic, report, clean_up, num2str


def _identity_channel(mults: np.ndarray, spin: int) -> sps.spmatrix:
    """The identity component channel of one spin, as a Liouville space projector."""

    # Dimensions of the spin and of the spaces on either side of it
    dim = int(np.prod(mults))
    mult = int(mults[spin])
    left = int(np.prod(mults[:spin])) if spin > 0 else 1
    right = int(np.prod(mults[spin + 1 :])) if spin + 1 < mults.size else 1

    # Sum over the spin's unit operators, normalised by its multiplicity
    channel = sps.csc_matrix((dim**2, dim**2), dtype=complex)
    for p in range(mult):
        for q in range(mult):
            unit = sps.csc_matrix(([1.0], ([p], [q])), shape=(mult, mult))
            A = sps.kron(sps.kron(sps.eye(left), unit), sps.eye(right), format='csc')
            channel = channel + sps.kron(A.conj(), A, format='csc') / mult
    return channel


def decouple(
    spin_system: dict,
    L: np.ndarray | sps.spmatrix | Polyadic | None,
    rho: np.ndarray | sps.spmatrix | None,
    spins: list[str] | list[int] | list[float] | np.ndarray,
) -> tuple[np.ndarray | sps.spmatrix | Polyadic | None, np.ndarray | sps.spmatrix | None]:
    """Analytical decoupling of specified spins."""

    # Return if the spin list is empty
    if spins is None or (hasattr(spins, '__len__') and (len(spins) == 0 or np.size(spins) == 0)):
        return L, rho

    # Check consistency
    _grumble(spin_system, L, rho, spins)

    # Find the spins to be decoupled
    nspins = spin_system['comp']['nspins']
    numbers = np.asarray(spins)
    if np.issubdtype(numbers.dtype, np.number):
        # Find spins by numbers
        dec_mask = np.zeros(nspins, dtype=bool)
        dec_mask[numbers.ravel(order='F').astype(int)] = True

    else:
        # Find spins by name
        dec_mask = np.array([iso in spins for iso in spin_system['comp']['isotopes']])

    # Inform the user
    report(spin_system, num2str(np.sum(dec_mask)) + ' spins to be frozen and depopulated.')

    # Get the spin space dimension
    basis = spin_system['bas']['basis']
    spn_dim = basis.shape[0]

    # Build the wipeout machinery
    formalism = spin_system['bas']['formalism']
    zero_mask = None
    P = None
    if formalism == 'sphten-liouv':
        # Get the list of states to be wiped
        zero_mask = np.asarray(np.sum(basis[:, dec_mask], axis=1) != 0).ravel()

    else:
        # Hilbert space dimension and multiplicities
        mults = np.asarray(spin_system['comp']['mults'], dtype=int)
        dim = int(np.prod(mults))

        # Identity component projector of the decoupled spins
        P = sps.eye(dim**2, format='csc', dtype=complex)
        for n in np.flatnonzero(dec_mask):
            P = P @ _identity_channel(mults, int(n))

    # Process the Liouvillian
    if L is not None:
        # Get dimension statistics
        spc_dim = L.shape[0] // spn_dim

        # Inform the user
        report(spin_system, 'space sub-problem dimension: ' + num2str(spc_dim))
        report(spin_system, 'spin sub-problem dimension:  ' + num2str(spn_dim))

        # Apply the wipeout machinery
        if formalism == 'sphten-liouv':
            # Kron the list into the Fokker-Planck space
            fp_zero_mask = np.tile(zero_mask, spc_dim).astype(bool)

            # Inform the user
            report(spin_system, 'zeroing ' + num2str(np.sum(fp_zero_mask)) + ' rows and columns in the Liouvillian.')

            # Apply the zero mask without opening implicit operators
            if isinstance(L, Polyadic):
                P = sps.diags((~fp_zero_mask).astype(float), 0, shape=L.shape, format='csc')
                P.eliminate_zeros()
                L = P @ L @ P

            # KEEP: 2ba6470cd0a45aa883afa4
            elif sps.issparse(L):
                # Copy into CSC storage with no duplicate elements
                L = L.tocsc(copy=True)
                L.sum_duplicates()

                # Zero the stored elements in the masked rows and columns, and drop them
                # KEEP: 20e8a42e1ecbe289877ee4
                in_zero_rows = fp_zero_mask[L.indices]
                in_zero_cols = np.repeat(fp_zero_mask, np.diff(L.indptr))
                L.data[in_zero_rows | in_zero_cols] = 0
                L.eliminate_zeros()

            else:
                L = L.copy()
                L[fp_zero_mask, :] = 0
                L[:, fp_zero_mask] = 0

        elif formalism == 'zeeman-liouv':
            # Kron the projector into the Fokker-Planck space
            fp_proj = sps.kron(sps.eye(spc_dim), P, format='csc')

            # Apply the projector from both sides
            L = fp_proj @ L @ fp_proj

        else:
            # Stretch, project, and fold the Hamiltonian
            L_shape = L.shape
            L_flat = (L.toarray() if sps.issparse(L) else np.asarray(L)).reshape(-1, order='F')
            L = np.asarray(P @ L_flat).reshape(L_shape, order='F')

        # Re-evaluate sparsity
        L = clean_up(spin_system, L, spin_system['tols']['liouv_zero'])

    # Process state vector stack
    if rho is not None:
        # Get dimension statistics
        spc_dim = rho.shape[0] // spn_dim

        # Inform the user
        report(spin_system, 'space sub-problem dimension: ' + num2str(spc_dim))
        report(spin_system, 'spin sub-problem dimension:  ' + num2str(spn_dim))

        # Apply the wipeout machinery
        if formalism == 'sphten-liouv':
            # Kron the list into the Fokker-Planck space
            fp_zero_mask = np.tile(zero_mask, spc_dim).astype(bool)

            # Inform the user
            report(spin_system, 'zeroing ' + num2str(np.sum(fp_zero_mask)) + ' rows in the state vector.')

            # Apply the zero mask
            # KEEP: 99a3a9585fab0d1d7dd0c5
            if sps.issparse(rho):
                # Copy into CSC storage with no duplicate elements
                rho = rho.tocsc(copy=True)
                rho.sum_duplicates()

                # Zero the stored elements in the masked rows, and drop them
                # KEEP: a51a584af6b1f741a9f456
                rho.data[fp_zero_mask[rho.indices]] = 0
                rho.eliminate_zeros()

            else:
                rho = rho.copy()
                rho[fp_zero_mask, :] = 0

        elif formalism == 'zeeman-liouv':
            # Kron the projector into the Fokker-Planck space
            fp_proj = sps.kron(sps.eye(spc_dim), P, format='csc')

            # Apply the projector
            rho = fp_proj @ rho

        else:
            # Stretch, project, and fold the state stack
            rho_shape = rho.shape
            rho_dense = rho.toarray() if sps.issparse(rho) else np.asarray(rho)
            folded = rho_dense.reshape((spn_dim**2, -1), order='F')
            rho = np.asarray(P @ folded).reshape(rho_shape, order='F')

    return L, rho


def _grumble(
    spin_system: dict,
    L: np.ndarray | sps.spmatrix | Polyadic | None,
    rho: np.ndarray | sps.spmatrix | None,
    spins: list[str] | list[int] | list[float] | np.ndarray,
) -> None:
    """Input validation for decouple."""

    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv', 'zeeman-hilb'):
        raise ValueError(
            'analytical decoupling is only available for sphten-liouv, zeeman-liouv, and zeeman-hilb formalisms.'
        )

    if (rho is not None) and (L is not None):
        if L.shape[1] != rho.shape[0]:
            raise ValueError('matrix dimensions of L and rho must agree.')

    if L is not None:
        if L.shape[0] != L.shape[1]:
            raise ValueError('Liouvillian must be a square matrix.')

    if not isinstance(spins, (list, np.ndarray)):
        raise ValueError('spins parameter must either be a list of numbers or a list of strings.')

    numbers = np.asarray(spins)
    if all(isinstance(s, str) for s in spins):
        # Strings: check they exist in the system
        for s in spins:
            if s not in spin_system['comp']['isotopes']:
                raise ValueError('the system does not contain the spins specified.')

    elif np.issubdtype(numbers.dtype, np.number):
        # Numbers: validate shape, range and type
        # DIV: 12a0d04eda57a9a0cf45a8
        extents = np.atleast_2d(numbers).shape
        if extents[0] != 1 or sum(extent != 1 for extent in extents) > 1:
            raise ValueError('if spins are specified by number, a row vector of numbers must be used.')
        if np.fmax.reduce(numbers.real, axis=None) > spin_system['comp']['nspins'] - 1:
            raise ValueError('the spin number specified is greater than the number of spins in the system.')
        if np.iscomplexobj(numbers) or np.any(numbers < 0) or np.any(np.mod(numbers, 1) != 0):
            raise ValueError('spin numbers must be real non-negative integers.')

    else:
        raise ValueError('spins parameter must either be a list of numbers or a list of strings.')


# It's not worth doing something unless you were doing something that
# someone, somewere, would much rather you weren't doing.
#
# Terry Pratchett
