"""
Emulates a strong homospoil pulse. Only zero-frequency states
with respect to the carrier frequencies (chemical shifts are not considered)
survive the process.

Syntax:

    rho = homospoil(spin_system, rho, zqc_flag)

Parameters:

    rho       - a state vector or a horizontal stack thereof

    zqc_flag  - a flag controlling the fate of zero-quantum
                coherences. If set to 'keep', causes ZQCs to
                survive the process, approximating experimental
                behaviour. If set to 'destroy', wipes the
                zero-quantum coherences - only the longitudinal
                states survive the process.

                The flag is ignored in zeeman-hilb and zeeman-
                liouv formalisms, where the effect is always
                to destroy everything except the diagonal of
                the density matrix.

Outputs:

    rho       - the state vector(s) with only the longitudinal
                or only the zero-quantum states kept

Note: this function requires sphten-liouv, zeeman-liouv, or zeeman-
      hilb formalism; Fokker-Planck direct products are supported
      in the Liouville space formalisms.

Note: this is a purely mathematical filter that only mimics - in an
      idealised way - the effect of a real homospoil pulse. Essentially,
      it searches the density matrix for any transverse state populations
      and zeroes them out. If the flag is set, zero-quantum coherences
      are also erased.

Translated from homospoil.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=homospoil.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import lin2lm, report
from spintropy.kernel.backend import is_gpu, issparse_any


# DIV: c4e91a2b70d8536fa1bc84
def _numel(rho: np.ndarray | sps.spmatrix) -> int:
    """The number of array positions, stored or not."""

    # scipy's .size is the stored-element count on a sparse matrix
    return int(np.prod(rho.shape))


def homospoil(spin_system: dict, rho: np.ndarray | sps.spmatrix, zqc_flag: str) -> np.ndarray | sps.spmatrix:
    """Emulates a strong homospoil pulse on a state vector."""

    # Check consistency
    _grumble(rho, zqc_flag)

    # In Hilbert space, only keep the diagonal
    if spin_system['bas']['formalism'] == 'zeeman-hilb':
        if sps.issparse(rho):
            rho = rho.toarray()
        dim = rho.shape[0]
        rhod = np.diag(rho)
        rho = sps.diags(rhod, 0, shape=(dim, dim), format='csc')
        return rho

    # In Zeeman basis of Liouville space, keep the spin-space diagonal of every folded block
    if spin_system['bas']['formalism'] == 'zeeman-liouv':
        spn_dim = spin_system['bas']['basis'].shape[0]
        spc_dim = _numel(rho) // spn_dim
        # DIV: 8be4c353a2fcab6fb638da
        if sps.issparse(rho):
            rho = rho.toarray()
        elif is_gpu(rho):
            rho = rho.copy()
        else:
            rho = np.asarray(rho).copy()
        problem_dims = rho.shape
        rho = rho.reshape((spn_dim, spc_dim), order='F')
        hdim = int(np.sqrt(spn_dim))
        offdiag_mask = np.ones(spn_dim, dtype=bool)
        offdiag_mask[0 : spn_dim : hdim + 1] = False
        rho[offdiag_mask, :] = 0
        rho = rho.reshape(problem_dims, order='F')
        return rho

    # Store dimension statistics
    spn_dim = spin_system['bas']['basis'].shape[0]
    spc_dim = _numel(rho) // spn_dim
    problem_shape = rho.shape

    # Fold indirect dimensions
    # DIV: 9a67f30cd1be24580ef7b2
    if sps.issparse(rho):
        rho = rho.toarray()
    elif is_gpu(rho):
        rho = rho.copy()
    else:
        rho = np.asarray(rho).copy()
    rho = rho.reshape((spn_dim, spc_dim), order='F')

    # Pull the projection information from the basis
    _, M = lin2lm(spin_system['bas']['basis'])

    # Filter the state vector
    if zqc_flag == 'keep':
        # Find the states that have zero carrier frequency and kill everything else
        basefrqs = spin_system['inter']['basefrqs']
        freq_sum = np.abs(np.sum(np.tile(basefrqs, (spin_system['bas']['basis'].shape[0], 1)) * M, axis=1))
        rho[freq_sum > 1e-6, :] = 0

    elif zqc_flag == 'destroy':
        # Find the longitudinal states and kill everything else
        rho[np.sum(np.abs(M), axis=1) > 0, :] = 0

    else:
        # Complain and bomb out
        raise ValueError('unknown ZQC flag.')

    # Unfold indirect dimensions
    rho = rho.reshape(problem_shape, order='F')

    # Report overly destructive calls
    if np.linalg.norm(rho, 1) < 1e-10:
        report(spin_system, 'WARNING - all magnetization appears to have been destroyed by this call.')

    return rho


def _grumble(rho: np.ndarray | sps.spmatrix, zqc_flag: str) -> None:
    """Input validation for homospoil."""

    if not (isinstance(rho, np.ndarray) or issparse_any(rho) or is_gpu(rho)):
        raise ValueError('the state vector(s) must be numeric.')

    if not isinstance(zqc_flag, str):
        raise ValueError('zqc_flag parameter must be a character string.')

    if zqc_flag not in ('keep', 'destroy'):
        raise ValueError("the available values for zqc_flag are 'keep' and 'destroy'.")


# Rocket science has been mythologized all out of proportion to
# its true difficulty.
#
# John Carmack
