"""
Returns the thermal equilibrium state at the current
temperature. If the anisotropic part and the orientation parameters
are not given, uses the isotropic Hamiltonian, otherwise uses the
full Hamiltonian at the specified orientation.

Syntax:

    rho = equilibrium(spin_system, H, Q, euler_angles)

Arguments:

    H            -  isotropic part of the Hamiltonian left side product
                    superoperator (in Liouville space) or Hamiltonian
                    (in Hilbert space).

    Q            -  irreducible components of the anisotropic part of
                    the Hamiltonian left side product superoperator (in
                    Liouville space) or Hamiltonian (in Hilbert space),
                    as returned by hamiltonian()

    euler_angles -  a three-element array of Euler angles (in radians)
                    specifying the system orientation relative to the
                    input orientation. If the angles are not supplied,
                    only isotropic part of the Hamiltonian is used.

Outputs:

    rho          - thermal equilibrium density matrix (Hilbert space)
                   or state vector (Liouville space).

WARNING: Liouville space calculations must supply left side product
         superoperators, not commutation superoperators.

WARNING: assumptions supplied to the hamiltonian() call that generates
         H and Q must be 'labframe'.

WARNING: spin system ground states are commonly degenerate; absolute
         zero temperatures are not supported.

Translated from equilibrium.m

MATLAB implementation author(s):

    ledwards@cbs.mpg.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=equilibrium.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import step, propagator, orientation, hamiltonian, assume, clean_up, cheap_norm
from spintropy.kernel.backend import get_backend, to_gpu, to_cpu, is_gpu


def equilibrium(
    spin_system: dict,
    H: np.ndarray | sps.spmatrix | None = None,
    Q: list | None = None,
    euler_angles: np.ndarray | list | None = None,
) -> np.ndarray | sps.spmatrix:
    """Returns the thermal equilibrium state at the current temperature."""

    # Account for the orientation
    if H is not None and Q is not None and euler_angles is not None:
        # Check consistency
        _grumble(spin_system, H, Q, euler_angles)

        # Build anisotropic Hamiltonian
        H = H + orientation(Q, euler_angles)

    elif H is not None and Q is None and euler_angles is None:
        # Check consistency
        _grumble(spin_system, H)

    elif H is None and Q is None and euler_angles is None:
        # Build the isotropic Hamiltonian
        H, _ = hamiltonian(assume(spin_system, 'labframe'), 'left')

        # Check consistency
        _grumble(spin_system, H)

    else:
        # Complain and bomb out
        raise ValueError('incorrect number of input arguments.')

    # Get the temperature factor
    beta_factor = spin_system['tols']['hbar'] / (spin_system['tols']['kbol'] * spin_system['rlx']['temperature'])

    # Decide how to proceed
    formalism = spin_system['bas']['formalism']

    if formalism in ('sphten-liouv', 'zeeman-liouv'):
        # Get the thermodynamic unit state
        if formalism == 'sphten-liouv':
            # Unit population of T(0,0) state, normalisation is
            # such because prod(spin_system['comp']['mults']) can
            # become too large for double precision arithmetic
            unit = sps.csc_matrix(([1.0], ([0], [0])), shape=(H.shape[1], 1))

        elif formalism == 'zeeman-liouv':
            # Stretched unit matrix, normalisation matched to
            # the Hilbert space because systems are small
            dim = int(np.prod(spin_system['comp']['mults']))
            unit = sps.eye(dim, format='csc')
            unit = unit.toarray().flatten(order='F').reshape(-1, 1)
            unit = sps.csc_matrix(unit)

        # Catch silly calls
        Hu = H * unit
        if sps.issparse(Hu):
            norm_val = sps.linalg.norm(Hu, ord=1)
        else:
            norm_val = np.linalg.norm(np.asarray(Hu).flatten(), ord=1)
        if norm_val < 1e-10:
            raise ValueError('H and Q must be left side product superops, not commutation superops.')

        # Propagate unit state in imaginary time
        rho = step(spin_system, H, unit, -1j * beta_factor)

        # Return to CPU if appropriate
        if is_gpu(rho):
            rho = to_cpu(rho)

        # Catch failed calls
        if sps.issparse(rho):
            if np.any(np.isnan(rho.data)):
                raise ValueError('numerical accuracy issues, temperature too low - switch to Hilbert space.')
        else:
            if np.any(np.isnan(np.asarray(rho))):
                raise ValueError('numerical accuracy issues, temperature too low - switch to Hilbert space.')

        # Divide by partition function
        if sps.issparse(unit) and sps.issparse(rho):
            partition = (unit.conj().T @ rho).toarray().item()
        elif sps.issparse(unit):
            partition = np.dot(np.asarray(unit.toarray()).flatten().conj(), np.asarray(rho).flatten())
        elif sps.issparse(rho):
            partition = np.dot(np.asarray(unit).flatten().conj(), np.asarray(rho.toarray()).flatten())
        else:
            partition = np.dot(np.asarray(unit).flatten().conj(), np.asarray(rho).flatten())
        rho = rho / partition

    elif formalism == 'zeeman-hilb':
        # Estimate the norm
        mat_norm = abs(beta_factor) * cheap_norm(H)

        # Determine scaling and squaring parameters
        # DIV: 6b1c0f4a7d92e58c3b0aa4
        with np.errstate(divide='ignore'):
            n_squarings = int(max(0.0, np.ceil(np.log2(mat_norm))))
        scaling_factor = 2**n_squarings

        # Scale the temperature factor
        if scaling_factor > 1:
            beta_factor = beta_factor / scaling_factor

        # Compute density matrix as a propagator in imaginary time
        rho = propagator(spin_system, H, -1j * beta_factor)
        if sps.issparse(rho):
            rho = rho / rho.diagonal().sum()
        else:
            rho = rho / np.trace(rho)

        # Move to GPU if appropriate
        if 'gpu' in spin_system['sys']['enable']:
            rho = to_gpu(rho)

        # Carefully square up
        if scaling_factor > 1:
            bk = get_backend()
            for n in range(n_squarings):
                rho = rho @ rho
                # Numerical stability
                if bk.issparse_any(rho):
                    rho = rho / rho.diagonal().sum()
                elif is_gpu(rho):
                    rho = rho / bk.xp.trace(rho)
                else:
                    rho = rho / np.trace(rho)
                rho = clean_up(spin_system, rho, spin_system['tols']['prop_chop'])

        # Return to CPU if appropriate
        if is_gpu(rho):
            rho = to_cpu(rho)

    return rho


def _grumble(
    spin_system: dict,
    H: np.ndarray | sps.spmatrix,
    Q: list | None = None,
    euler_angles: np.ndarray | list | None = None,
) -> None:
    """Input validation for equilibrium."""
    if not (sps.issparse(H) or isinstance(H, np.ndarray)):
        raise ValueError('Hamiltonian must be numeric.')
    if spin_system['rlx']['temperature'] is None or spin_system['rlx']['temperature'] == 0:
        if spin_system['rlx']['temperature'] is None:
            raise ValueError('temperature must be specified in inter.temperature')
        raise ValueError('absolute zero temperature is not supported.')
    if spin_system['rlx']['temperature'] == 0:
        raise ValueError('absolute zero temperature is not supported.')
    if Q is not None and euler_angles is not None:
        if not isinstance(Q, list):
            raise ValueError('Q must be a cell array.')
        euler_arr = np.asarray(euler_angles, dtype=float)
        if not np.all(np.isreal(euler_arr)) or euler_arr.size != 3:
            raise ValueError('euler_angles must be a real three-element vector.')


# Compassion is a wonderful thing. It's what one feels when one looks at
# a squashed caterpillar. An elevating experience. One can let oneself go
# and spread - you know, like taking a girdle off. You don't have to hold
# your stomach, your heart or your spirit up -- when you feel compassion.
# All you have to do is look down. It's much easier. When you look up, you
# get a pain in the neck. [...] Oh, it has an antithesis - but such a hard,
# demanding one... admiration, Mrs. Jones, admiration. But that takes more
# than a girdle. So I say that anyone for whom we can't feel sorry is a
# vicious person.
#
# Ayn Rand, "The Fountainhead"
