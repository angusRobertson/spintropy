"""
Two-pulse echo-detected frequency-swept experiment, static or under
magic angle spinning, in Hilbert space, written for the EPR case of
a spinning P1 centre in diamond. Two pulses of equal duration are
separated by a delay, the carrier is stepped across the sweep, and
the complex echo integral is returned at each carrier offset. The
sequence steps through the Hamiltonian rotor stack supplied by the
singlerot context: at each time step, the stack element nearest
to the rotor phase at the middle of the step is used, the phase de-
creasing with time for a positive rate as in the Liouville space
branch of singlerot, and only the elements visited are exponen-
tiated. The rotor phase at the start of the sequence, which stands
in for the crystallite azimuth about the rotor axis, is averaged
over. The coherence pathway of the pulsed spin (-1 after the first
pulse, +1 after the second) is selected in place of a phase cycle.

Syntax:

    echo = echo_sweep(spin_system, parameters, H, R, K)

Parameters:

    parameters['spins']     - one-element list naming the spin
                              the pulses are applied to, e.g. ['E']

    parameters['rho0']      - initial state, a density matrix

    parameters['coil']      - detection state, a density matrix

    parameters['pulse_dur'] - duration of each pulse, seconds

    parameters['pulse_frq'] - nutation frequency of the pulses, Hz

    parameters['tau']       - delay between the end of the first
                              pulse and the start of the second
                              pulse, seconds

    parameters['echo_win']  - echo integration window after the end
                              of the second pulse, seconds

    parameters['timestep']  - propagation time step, seconds; the
                              pulses, the delay, and the echo win-
                              dow are rounded to whole steps

    parameters['rate']      - spinning rate, Hz, zero for a static
                              sample

    parameters['nphases']   - number of rotor phases at the start
                              of the sequence to average over

    parameters['sweep']     - width of the carrier sweep, Hz

    parameters['npoints']   - number of carrier offsets, placed on
                              the ft_axis grid of the sweep

    parameters['spc_dim']   - number of elements in the rotor stack,
                              received from context function

    H  - list of Hamiltonian matrices, one for each rotor phase,
         received from context function

    R  - relaxation superoperator, received from context function,
         not used

    K  - kinetics superoperator, received from context function,
         not used

Outputs:

    echo - complex echo signal integrated over the echo window (a
           sum over the time steps multiplied by the time step) and
           averaged over the rotor phases at the start of the sequ-
           ence, at each carrier offset, a vector with
           parameters['npoints'] elements

Note: the elements of the rotor stack must commute with the Lz op-
      erator of the pulsed spin, as they do for an electron under
      the 'esr' assumption set, because the carrier offset is app-
      lied as a separate propagator and only the pulse propagators
      are rebuilt at each carrier offset.

Note: the rotor stack is a table of the Hamiltonian against the
      rotor phase, its resolution should match the time step at
      the fastest spinning rate used, parameters['max_rank'] of the
      context function of about 1/(2*abs(rate)*timestep) there;
      a finer stack costs propagators without gaining accuracy be-
      yond the time step, a coarser one loses rotor phase resolu-
      tion. At slower rates, consecutive steps reuse elements.

Translated from echo_sweep.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=echo_sweep.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from spintropy import coherence, ft_axis, operator, propagator


# DIV: cee0b12d5abac46a4dfc2f
def echo_sweep(
    spin_system: dict,
    parameters: dict,
    H: list[sps.spmatrix | np.ndarray],
    R: object = None,
    K: object = None,
) -> np.ndarray:
    """Two-pulse echo-detected frequency-swept experiment on a rotor stack.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system dictionary, zeeman-hilb formalism.
    parameters : dict
        Sequence parameters (see module docstring).
    H : list
        Hamiltonian rotor stack, one matrix per rotor phase.
    R : object
        Relaxation superoperator, not used.
    K : object
        Kinetics superoperator, not used.

    Returns
    -------
    echo : ndarray
        Complex echo integral at each carrier offset, shape (npoints,).
    """

    # Check consistency
    _grumble(spin_system, parameters, H)

    # Carrier offsets across the sweep
    offsets = ft_axis(0, parameters['sweep'], int(parameters['npoints']))

    # Pulse and offset operators
    sx = operator(spin_system, 'Lx', parameters['spins'][0])
    sz = operator(spin_system, 'Lz', parameters['spins'][0])

    # Step counts of the pulses, the delay, and the echo window
    # DIV: 8ceaa9c0d05d94220f5a1a
    pulse_steps = int(_round_half_away(parameters['pulse_dur'] / parameters['timestep']))
    delay_steps = int(_round_half_away(parameters['tau'] / parameters['timestep']))
    echo_steps = int(_round_half_away(parameters['echo_win'] / parameters['timestep']))
    nsteps = 2 * pulse_steps + delay_steps + echo_steps

    # Rotor stack shift at the middle of each time step
    stack_shift = _round_half_away(
        parameters['rate'] * parameters['timestep'] * (np.arange(1, nsteps + 1) - 1 / 2) * parameters['spc_dim']
    )

    # Rotor stack indices at the start of the sequence
    start_idx = np.floor(np.arange(parameters['nphases']) * parameters['spc_dim'] / parameters['nphases'])

    # Rotor stack indices at each time step for each start phase
    # DIV: d48baff8dd0ee28e013828
    idx = np.mod(start_idx[:, np.newaxis] - stack_shift[np.newaxis, :], parameters['spc_dim']).astype(int)

    # Rotor stack elements visited by the sequence
    used = np.unique(idx)

    # Free evolution propagators at the rotor phases visited
    p_free: list = [None] * int(parameters['spc_dim'])
    for n in used:
        p_free[n] = propagator(spin_system, H[n], parameters['timestep'])

    # Preallocate the answer
    # KEEP: 2b5fab8aade09f1aa72040
    echo = np.zeros(int(parameters['npoints']), dtype=complex)

    # Loop over carrier offsets
    for k in range(int(parameters['npoints'])):
        # Carrier offset propagator
        p_off = propagator(spin_system, 2 * np.pi * offsets[k] * sz, parameters['timestep'])

        # Pulse propagators at the rotor phases visited
        p_pulse: list = [None] * int(parameters['spc_dim'])
        for n in used:
            p_pulse[n] = propagator(
                spin_system,
                H[n] + 2 * np.pi * offsets[k] * sz + 2 * np.pi * parameters['pulse_frq'] * sx,
                parameters['timestep'],
            )

        # Loop over rotor phases at the start of the sequence
        for j in range(int(parameters['nphases'])):
            # First pulse
            rho = parameters['rho0']
            for s in range(pulse_steps):
                rho = p_pulse[idx[j, s]] @ rho @ p_pulse[idx[j, s]].conj().T

            # Select the -1 coherence on the pulsed spin
            rho = coherence(spin_system, rho, [[parameters['spins'][0], -1]])

            # Interpulse delay
            for s in range(pulse_steps, pulse_steps + delay_steps):
                rho = p_off @ p_free[idx[j, s]] @ rho @ p_free[idx[j, s]].conj().T @ p_off.conj().T

            # Second pulse
            for s in range(pulse_steps + delay_steps, 2 * pulse_steps + delay_steps):
                rho = p_pulse[idx[j, s]] @ rho @ p_pulse[idx[j, s]].conj().T

            # Select the +1 coherence on the pulsed spin
            rho = coherence(spin_system, rho, [[parameters['spins'][0], +1]])

            # Integrate the signal over the echo window
            for s in range(2 * pulse_steps + delay_steps, nsteps):
                rho = p_off @ p_free[idx[j, s]] @ rho @ p_free[idx[j, s]].conj().T @ p_off.conj().T
                echo[k] = echo[k] + np.trace(parameters['coil'].conj().T @ rho)

    # Integrate over the echo window and average over the rotor phases
    echo = parameters['timestep'] * echo / parameters['nphases']

    return echo


# KEEP: bc85315f33a18d554b055b
def _round_half_away(values: np.ndarray | float) -> np.ndarray:
    """Round to the nearest integer, halves away from zero, where numpy sends them to even."""

    # Round the magnitudes, correcting only the exact ties
    magnitude = np.abs(values)
    floor_part = np.floor(magnitude)
    magnitude = np.where(magnitude - floor_part == 0.5, floor_part + 1.0, np.round(magnitude))

    # Restore the signs
    return np.copysign(magnitude, values)


# DIV: da6eb24bc20fea6e061a02
def _is_numeric(value: object) -> bool:
    """True for a numeric type; the test reads the type, so it is false for a boolean."""

    # Sparse matrices carry their type in the dtype
    if sps.issparse(value):
        return np.issubdtype(value.dtype, np.number)

    # Logical values are not numeric
    if isinstance(value, (bool, np.bool_)):
        return False
    if isinstance(value, (int, float, complex, np.number)):
        return True
    return isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.number)


def _is_real_scalar(value: object) -> bool:
    """True for a single number of a real numeric type."""

    # Numeric, of a real type, dense and zero-dimensional
    return _is_numeric(value) and not np.iscomplexobj(value) and not sps.issparse(value) and np.ndim(value) == 0


def _all_finite(matrix: np.ndarray | sps.spmatrix) -> bool:
    """True when every nonzero element is finite."""

    # Only the stored elements of a sparse matrix can be non-finite
    if sps.issparse(matrix):
        return bool(np.all(np.isfinite(matrix.data)))
    return bool(np.all(np.isfinite(np.asarray(matrix))))


def _ctranspose(matrix: object) -> object:
    """The conjugate transpose of a matrix or a scalar."""

    # Sparse storage keeps its own conjugate and transpose
    if sps.issparse(matrix):
        return matrix.conj().T
    return np.conj(np.asarray(matrix)).T


def _norm_one(matrix: object) -> float:
    """The 1-norm, the largest absolute column sum; a scalar is a 1x1 matrix."""

    # Sparse and dense storage have separate norm routines
    if sps.issparse(matrix):
        return float(spla.norm(matrix, 1))
    return float(np.linalg.norm(np.atleast_2d(np.asarray(matrix)), 1))


def _grumble(spin_system: dict, parameters: dict, H: list) -> None:
    """Consistency enforcement for echo_sweep inputs."""
    if spin_system['bas']['formalism'] != 'zeeman-hilb':
        raise ValueError('this function is only available in zeeman-hilb formalism.')
    if 'spc_dim' not in parameters:
        raise ValueError('rotor stack size must be specified in parameters.spc_dim field.')
    if (
        (not _is_real_scalar(parameters['spc_dim']))
        or (np.mod(parameters['spc_dim'], 1) != 0)
        or (parameters['spc_dim'] < 1)
    ):
        raise ValueError('parameters.spc_dim must be a positive real integer.')
    # DIV: 972d465d9fddd3073ecd8e
    if (
        (not isinstance(H, list))
        or (len(H) != parameters['spc_dim'])
        or (
            not all(
                _is_numeric(x) and ((np.ndim(x) == 0) or ((np.ndim(x) == 2) and (np.shape(x)[0] == np.shape(x)[1])))
                for x in H
            )
        )
    ):
        raise ValueError('H must be a vector cell array of parameters.spc_dim square matrices.')
    if not all(np.shape(x) == np.shape(H[0]) for x in H):
        raise ValueError('all matrices in H must have the same dimension.')
    if not all(_all_finite(x) for x in H):
        raise ValueError('the elements of H must have finite entries.')
    if any(_norm_one(x - _ctranspose(x)) > spin_system['tols']['liouv_zero'] * _norm_one(x) for x in H):
        raise ValueError('the elements of H must be Hermitian.')
    if 'spins' not in parameters:
        raise ValueError('the pulsed spin must be specified in parameters.spins field.')
    if (
        (not isinstance(parameters['spins'], list))
        or (len(parameters['spins']) != 1)
        or (not isinstance(parameters['spins'][0], str))
    ):
        raise ValueError('parameters.spins must be a one-element cell array of character strings.')
    sz = operator(spin_system, 'Lz', parameters['spins'][0])
    if np.shape(H[0]) != sz.shape:
        raise ValueError('the elements of H must have the dimension of the spin system.')
    if any(_norm_one(x @ sz - sz @ x) > spin_system['tols']['liouv_zero'] for x in H):
        raise ValueError('the elements of H must commute with the Lz operator of the pulsed spin.')
    if 'rho0' not in parameters:
        raise ValueError('initial state must be specified in parameters.rho0 field.')
    if (
        (not _is_numeric(parameters['rho0']))
        or (np.shape(parameters['rho0']) != H[0].shape)
        or (not _all_finite(parameters['rho0']))
    ):
        raise ValueError('parameters.rho0 must be a finite matrix of the same dimension as the elements of H.')
    if 'coil' not in parameters:
        raise ValueError('detection state must be specified in parameters.coil field.')
    if (
        (not _is_numeric(parameters['coil']))
        or (np.shape(parameters['coil']) != H[0].shape)
        or (not _all_finite(parameters['coil']))
    ):
        raise ValueError('parameters.coil must be a finite matrix of the same dimension as the elements of H.')
    if 'pulse_dur' not in parameters:
        raise ValueError('pulse duration must be specified in parameters.pulse_dur field.')
    if (
        (not _is_real_scalar(parameters['pulse_dur']))
        or (not np.isfinite(parameters['pulse_dur']))
        or (parameters['pulse_dur'] <= 0)
    ):
        raise ValueError('parameters.pulse_dur must be a finite positive real scalar.')
    if 'pulse_frq' not in parameters:
        raise ValueError('pulse nutation frequency must be specified in parameters.pulse_frq field.')
    if (
        (not _is_real_scalar(parameters['pulse_frq']))
        or (not np.isfinite(parameters['pulse_frq']))
        or (parameters['pulse_frq'] <= 0)
    ):
        raise ValueError('parameters.pulse_frq must be a finite positive real scalar.')
    if 'tau' not in parameters:
        raise ValueError('interpulse delay must be specified in parameters.tau field.')
    if (not _is_real_scalar(parameters['tau'])) or (not np.isfinite(parameters['tau'])) or (parameters['tau'] < 0):
        raise ValueError('parameters.tau must be a finite non-negative real scalar.')
    if 'echo_win' not in parameters:
        raise ValueError('echo integration window must be specified in parameters.echo_win field.')
    if (
        (not _is_real_scalar(parameters['echo_win']))
        or (not np.isfinite(parameters['echo_win']))
        or (parameters['echo_win'] <= 0)
    ):
        raise ValueError('parameters.echo_win must be a finite positive real scalar.')
    if 'timestep' not in parameters:
        raise ValueError('propagation time step must be specified in parameters.timestep field.')
    if (
        (not _is_real_scalar(parameters['timestep']))
        or (not np.isfinite(parameters['timestep']))
        or (parameters['timestep'] <= 0)
    ):
        raise ValueError('parameters.timestep must be a finite positive real scalar.')
    if parameters['pulse_dur'] < parameters['timestep']:
        raise ValueError('parameters.pulse_dur must not be shorter than parameters.timestep.')
    if parameters['echo_win'] < parameters['timestep']:
        raise ValueError('parameters.echo_win must not be shorter than parameters.timestep.')
    if 'rate' not in parameters:
        raise ValueError('spinning rate must be specified in parameters.rate field.')
    if (not _is_real_scalar(parameters['rate'])) or (not np.isfinite(parameters['rate'])):
        raise ValueError('parameters.rate must be a finite real scalar.')
    if 'nphases' not in parameters:
        raise ValueError('number of rotor phases must be specified in parameters.nphases field.')
    if (
        (not _is_real_scalar(parameters['nphases']))
        or (np.mod(parameters['nphases'], 1) != 0)
        or (parameters['nphases'] < 1)
        or (parameters['nphases'] > parameters['spc_dim'])
    ):
        raise ValueError('parameters.nphases must be a positive real integer not exceeding parameters.spc_dim.')
    if 'sweep' not in parameters:
        raise ValueError('carrier sweep width must be specified in parameters.sweep field.')
    if (
        (not _is_real_scalar(parameters['sweep']))
        or (not np.isfinite(parameters['sweep']))
        or (parameters['sweep'] <= 0)
    ):
        raise ValueError('parameters.sweep must be a finite positive real scalar.')
    if 'npoints' not in parameters:
        raise ValueError('number of carrier offsets must be specified in parameters.npoints field.')
    if (
        (not _is_real_scalar(parameters['npoints']))
        or (np.mod(parameters['npoints'], 1) != 0)
        or (parameters['npoints'] <= 2)
    ):
        raise ValueError('parameters.npoints must be a real integer greater than 2.')
