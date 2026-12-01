"""
Krylov propagation function. Avoids matrix exponentiation,
but can be slow. Should be used when the Liouvillian exponential does
not fit into the system memory, but the Liouvillian itself does.

Syntax:

    answer = krylov(spin_system, L, coil, rho, timestep, nsteps, output)

Arguments:

    L      - the Liouvillian to be used during evolution

    rho    - the initial state vector or a horizontal stack thereof

    output - a string giving the type of evolution that is required

               'final' - returns the final state vector or a horizontal
                         stack thereof.

               'trajectory' - returns the stack of state vectors giving
                              the trajectory of the system starting from
                              rho with the user-specified number of steps
                              and step length.

               'refocus' - evolves the first vector for zero steps,
                           second vector for one step, third vector for
                           two steps, etc., consistent with the second
                           stage of evolution in the indirect dimension
                           after a refocusing pulse.

               'observable' - returns the time dynamics of an observable
                              as a vector (if starting from a single ini-
                              tial state) or a matrix (if starting from a
                              stack of initial states).

               'multichannel' - returns the time dynamics of several
                                observables as rows of a matrix (if
                                starting from a single initial state)
                                or as a channels-by-time-by-states
                                array (if starting from a stack of
                                initial states). Note that destination
                                state screening may be less efficient
                                when there are multiple destinations
                                to screen against.

    coil   - the detection state, used when 'observable' is specified as
             the output option. If 'multichannel' is selected, the coil
             should contain multiple columns corresponding to individual
             observable vectors.

Outputs:

    answer - a vector, a matrix, or a channels-by-time-by-states
             array, depending on the options set during the call.

Note: this function does not support the zeeman-hilb formalism; in
      zeeman-wavef, L is the Hamiltonian matrix, rho is a wavefunc-
      tion or a horizontal stack thereof, coil is a reference wave-
      function, and observables are overlap trajectories.

Note: we initially had a faithful implementation of the Krylov process
      here - subspace, orthogonalisation, projection, etc., but in all
      our testing it was much inferior to the reordered Taylor process
      that is currently implemented below.

Translated from krylov.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=krylov.m

"""

from __future__ import annotations

import time
import numpy as np
import scipy.sparse as sps

from spintropy import step, report, num2str
from spintropy.kernel.backend import to_gpu, to_cpu, is_gpu, issparse_any


def krylov(
    spin_system: dict,
    L: np.ndarray | sps.spmatrix,
    coil: np.ndarray | sps.spmatrix | None,
    rho: np.ndarray | sps.spmatrix,
    timestep: int | float | np.integer | np.floating,
    nsteps: int | float | np.integer | np.floating | None,
    output: str,
) -> np.ndarray:
    """Krylov propagation function."""

    # Check consistency
    _grumble(spin_system, L, coil, rho, timestep, nsteps, output)

    # A whole-valued float counts steps as the integer it equals; 'final' only multiplies by it
    # DIV: 6d6f1fa579083ace59ddd5
    if output != 'final' and isinstance(nsteps, (float, np.floating)) and float(nsteps).is_integer():
        nsteps = int(nsteps)

    # Upload data to GPU or optimise layout
    want_gpu = 'gpu' in spin_system['sys']['enable']
    if want_gpu:
        L = to_gpu(L)
        if issparse_any(rho):
            rho = rho.toarray()
        rho = to_gpu(rho.astype(complex, copy=False) if is_gpu(rho) else np.asarray(rho, dtype=complex))
        if coil is not None:
            if issparse_any(coil):
                coil = coil.toarray()
            coil = to_gpu(coil.astype(complex, copy=False) if is_gpu(coil) else np.asarray(coil, dtype=complex))
        location = 'GPU'
    else:
        location = 'CPU'
        if issparse_any(rho):
            rho = rho.toarray()

    # Ensure rho is 2D
    rho = np.asarray(rho) if not want_gpu else rho
    if rho.ndim == 1:
        rho = rho.reshape(-1, 1)

    # Start feedback timer
    feedback = time.time()

    # Decide the output type
    if output == 'final':
        # Take the step, ignoring user settings
        rho = step(spin_system, L, rho, timestep * nsteps)

        # Assign the answer
        answer = to_cpu(rho) if want_gpu else rho

    elif output == 'trajectory':
        # Preallocate the answer and set the starting point
        answer = np.zeros((rho.shape[0], nsteps + 1), dtype=complex)
        answer[:, 0] = (to_cpu(rho) if want_gpu else rho).ravel()

        # Loop over steps
        for n in range(1, nsteps + 1):
            # Take next step
            rho = step(spin_system, L, rho, timestep)

            # Assign the answer
            answer[:, n] = (to_cpu(rho) if want_gpu else rho).ravel()

            # Inform the user
            if (n == nsteps) or (time.time() - feedback > 1):
                report(spin_system, location + ' Krylov step ' + num2str(n) + ' out of ' + num2str(nsteps) + ' done.')
                feedback = time.time()

    elif output == 'refocus':
        # Number of steps is fixed
        nsteps_ref = rho.shape[1]

        # Evolve a copy of the stack
        # DIV: d62080afbee649def4908a
        rho = rho.copy()

        # Loop over steps, the first column being the initial state
        for n in range(1, nsteps_ref):
            # Take next step
            rho_next = step(spin_system, L, rho[:, n:], timestep)

            # Store it; the stack is complex only while an imaginary part is non-zero
            # DIV: 65c2d34b3acffe769f5bb7
            if np.iscomplexobj(rho_next) and not np.iscomplexobj(rho):
                rho = rho.astype(complex)
            rho[:, n:] = rho_next
            if np.iscomplexobj(rho) and not want_gpu and not rho.imag.any():
                rho = rho.real.copy()

            # Inform the user
            if (n == nsteps_ref - 1) or (time.time() - feedback > 1):
                report(
                    spin_system,
                    location + ' Krylov step ' + num2str(n + 1) + ' out of ' + num2str(nsteps_ref) + ' done.',
                )
                feedback = time.time()

        # Assign the answer
        answer = to_cpu(rho) if want_gpu else rho

    elif output == 'observable':
        # Preallocate the answer
        answer = np.zeros((nsteps + 1, rho.shape[1]), dtype=complex)

        # Set the initial point
        obs = coil.conj().T @ rho
        answer[0, :] = (to_cpu(obs) if want_gpu else obs).ravel()

        # Loop over steps
        for n in range(1, nsteps + 1):
            # Take next step
            rho = step(spin_system, L, rho, timestep)

            # Assign the answer
            obs = coil.conj().T @ rho
            answer[n, :] = (to_cpu(obs) if want_gpu else obs).ravel()

            # Inform the user
            if (n == nsteps) or (time.time() - feedback > 1):
                report(spin_system, location + ' Krylov step ' + num2str(n) + ' out of ' + num2str(nsteps) + ' done.')
                feedback = time.time()

    elif output == 'multichannel':
        # Preallocate the answer
        answer = np.zeros((coil.shape[1], nsteps + 1, rho.shape[1]), dtype=complex)

        # Set the initial point
        obs = coil.conj().T @ rho
        answer[:, 0, :] = to_cpu(obs) if want_gpu else obs

        # Loop over steps
        for n in range(1, nsteps + 1):
            # Take next step
            rho = step(spin_system, L, rho, timestep)

            # Assign the answer
            obs = coil.conj().T @ rho
            answer[:, n, :] = to_cpu(obs) if want_gpu else obs

            # Inform the user
            if (n == nsteps) or (time.time() - feedback > 1):
                report(spin_system, location + ' Krylov step ' + num2str(n) + ' out of ' + num2str(nsteps) + ' done.')
                feedback = time.time()

        # A single initial state gives a channels-by-time matrix
        # DIV: d9ef57996b2f6b43b678c8
        if np.size(answer, 2) == 1:
            answer = answer[:, :, 0]

    else:
        # Complain and bomb out
        raise ValueError('unknown output option.')

    return answer


def _grumble(
    spin_system: dict,
    L: np.ndarray | sps.spmatrix,
    coil: np.ndarray | sps.spmatrix | None,
    rho: np.ndarray | sps.spmatrix | list,
    timestep: int | float | np.integer | np.floating,
    nsteps: int | float | np.integer | np.floating | None,
    output: str,
) -> None:
    """Input validation for krylov."""

    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv', 'zeeman-wavef'):
        raise ValueError('this function requires a state vector based formalism.')

    if not (isinstance(L, np.ndarray) or sps.issparse(L) or hasattr(L, '__matmul__')):
        raise ValueError('Liouvillian must be numeric.')

    if coil is not None:
        if not (isinstance(coil, np.ndarray) or issparse_any(coil) or is_gpu(coil)):
            raise ValueError('coil argument must be numeric.')

    if not (isinstance(rho, np.ndarray) or issparse_any(rho) or is_gpu(rho) or isinstance(rho, list)):
        raise ValueError('rho argument must either be numeric or a cell array')

    if not isinstance(timestep, (int, float, np.integer, np.floating)):
        raise ValueError('timestep argument must be numeric.')

    if nsteps is not None:
        if not isinstance(nsteps, (int, float, np.integer, np.floating)):
            raise ValueError('nsteps must be numeric.')

    if not isinstance(output, str) or output not in (
        'observable',
        'final',
        'trajectory',
        'total',
        'multichannel',
        'refocus',
    ):
        raise ValueError('observable argument must be a valid character string.')


# Freedom can be achieved and retained only by sober men who
# take humanity as it is, not as humanity should be.
#
# Russell Kirk
