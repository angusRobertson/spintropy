"""
Two-pulse echo-detected frequency-swept experiment, static or under
magic angle spinning, in Hilbert or Liouville space, for the EPR case of
a spinning P1 centre in diamond. Two pulses of equal duration are
separated by a delay, the carrier is stepped across the sweep, and
the complex echo integral is returned at each carrier offset.
In Hilbert space the sequence steps through the Hamiltonian stack
supplied by singlerot: at each time step, the stack element nearest
to the rotor phase at the middle of the step is used, the phase de-
creasing with time for a positive rate as in the Liouville space
branch of singlerot, and only the elements visited are exponen-
tiated. The rotor phase at the start of the sequence, which stands
in for the crystallite azimuth about the rotor axis, is averaged
over. In Liouville space, singlerot builds the Fokker-Planck
generator and handles powder rotor-phase averaging; only the echo
detection window is sampled. The coherence pathway (-1 after the first
pulse, +1 after the second) is selected in place of a phase cycle.

Syntax:

    echo = echo_sweep(spin_system, parameters, H, R, K)

Parameters:

    parameters['spins']     - one-element list naming the spin
                              the pulses are applied to, e.g. ['E']

    parameters['rho0']      - initial density matrix (Hilbert) or state
                              vector (Liouville)

    parameters['coil']      - detection matrix (Hilbert) or vector
                              (Liouville)

    parameters['pulse_dur'] - duration of each pulse, seconds

    parameters['pulse_frq'] - nutation frequency of the pulses, Hz

    parameters['tau']       - delay between the end of the first
                              pulse and the start of the second
                              pulse, seconds

    parameters['echo_win']  - echo integration window after the end
                              of the second pulse, seconds

    parameters['timestep']  - time step, seconds; in Hilbert space
                              pulses, delay, and window are rounded
                              to steps; in Liouville space only the
                              echo window is sampled

    parameters['rate']      - spinning rate, Hz, zero for a static
                              sample

    parameters['nphases']   - Hilbert only: number of initial rotor
                              phases to average over

    parameters['sweep']     - width of the carrier sweep, Hz

    parameters['npoints']   - number of carrier offsets, placed on
                              the ft_axis grid of the sweep

    parameters['spc_dim']   - number of rotor grid points supplied
                              by singlerot

    H  - Hilbert: list of rotor-phase Hamiltonians; Liou-
         ville: rotor-augmented Fokker-Planck generator

    R  - relaxation superoperator, used in Liouville space

    K  - kinetics superoperator, used in Liouville space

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

from spintropy import Polyadic, cheap_norm, coherence, ft_axis, operator, propagator, step
from spintropy.kernel.backend import get_backend, is_gpu, issparse_any, to_cpu, to_gpu
from spintropy.kernel.overloads.polyadic.allfinite import allfinite


def echo_sweep(
    spin_system: dict,
    parameters: dict,
    H: list[sps.spmatrix | np.ndarray] | sps.spmatrix | np.ndarray | Polyadic,
    R: object,
    K: object,
) -> np.ndarray:
    """Two-pulse echo-detected frequency-swept experiment on a rotor stack or a Fokker-Planck generator.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system dictionary, zeeman-hilb, zeeman-liouv or sphten-liouv formalism.
    parameters : dict
        Sequence parameters (see module docstring).
    H : list, matrix or Polyadic
        Hilbert space: Hamiltonian rotor stack, one matrix per rotor phase.
        Liouville space: rotor-augmented Fokker-Planck generator.
    R : object
        Relaxation superoperator, used in Liouville space.
    K : object
        Kinetics superoperator, used in Liouville space.

    Returns
    -------
    echo : ndarray
        Complex echo integral at each carrier offset, shape (npoints,).
    """

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Fokker-Planck singlerot supplies a rotor-augmented Liouvillian
    if spin_system['bas']['formalism'] in ('sphten-liouv', 'zeeman-liouv'):
        # Carrier offsets and microwave operators in the rotor-augmented space
        # DIV: e786f832db08fefa06d895
        npoints = int(parameters['npoints'])
        offsets = ft_axis(0, parameters['sweep'], npoints)
        spc_unit = sps.eye(int(parameters['spc_dim']), format='csc')
        sx = sps.kron(spc_unit, operator(spin_system, 'Lx', parameters['spins'][0]), format='csc')
        sz = sps.kron(spc_unit, operator(spin_system, 'Lz', parameters['spins'][0]), format='csc')
        L = H + 1j * R + 1j * K

        # Keep the detection state and accumulator on the propagator device
        # KEEP: dd0486dc5494be84a10845
        coil = parameters['coil']
        echo = np.zeros(npoints, dtype=complex)
        if 'gpu' in spin_system['sys']['enable']:
            coil = to_gpu(coil)
            echo = to_gpu(echo)
        echo_steps = int(_round_half_away(parameters['echo_win'] / parameters['timestep']))
        for k in range(npoints):
            # The free generator and the finite-pulse generator at this carrier
            L0 = L + 2 * np.pi * offsets[k] * sz
            Lp = L0 + 2 * np.pi * parameters['pulse_frq'] * sx

            # First pulse, coherence selection, and interpulse delay
            rho = step(spin_system, Lp, parameters['rho0'], parameters['pulse_dur'])
            rho = coherence(spin_system, rho, [[parameters['spins'][0], -1]])
            if parameters['tau'] > 0:
                # Match the CPU or GPU norm used by step for long delays
                if ('gpu' in spin_system['sys']['enable']) and (not isinstance(L0, Polyadic)):
                    generator_norm = _norm_inf(L0)
                else:
                    generator_norm = cheap_norm(L0)
                nsteps = max(1, int(np.ceil(generator_norm * parameters['tau'] / 2e4)))
                for n in range(nsteps):
                    rho = step(spin_system, L0, rho, parameters['tau'] / nsteps)

            # Second pulse and refocused coherence
            rho = step(spin_system, Lp, rho, parameters['pulse_dur'])
            rho = coherence(spin_system, rho, [[parameters['spins'][0], +1]])

            # Only the finite detection window requires time samples
            for n in range(echo_steps):
                rho = step(spin_system, L0, rho, parameters['timestep'])
                echo[k] = echo[k] + _overlap(coil, rho)

        # Echo integral has units of signal times seconds
        echo = echo * parameters['timestep']

        # Return the completed spectrum to CPU memory for powder averaging
        if is_gpu(echo):
            echo = to_cpu(echo)

        return echo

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


# DIV: 85b5c274212f01b334a369
def _overlap(coil: object, rho: object) -> object:
    """The scalar product of the detection state with the state, as one number on the device of the state."""

    # The product of a conjugated column with a column has one element
    return (coil.conj().T @ rho).reshape(-1)[0]


def _norm_inf(matrix: object) -> float:
    """The infinity-norm, the largest absolute row sum."""

    # Sparse and dense storage have separate norm routines, and the cheapest norm of a device array is this one
    if sps.issparse(matrix):
        return float(spla.norm(matrix, np.inf))
    if is_gpu(matrix):
        return float(cheap_norm(matrix))
    return float(np.linalg.norm(np.asarray(matrix), np.inf))


# DIV: da6eb24bc20fea6e061a02
def _is_numeric(value: object) -> bool:
    """True for a numeric type; the test reads the type, so it is false for a boolean."""

    # A polyadic stands for a numeric matrix
    if isinstance(value, Polyadic):
        return True

    # Sparse matrices and device arrays carry their type in the dtype
    if issparse_any(value) or is_gpu(value):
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


def _all_finite(matrix: object) -> bool:
    """True when every nonzero element is finite."""

    # A polyadic answers for its cores, prefixes and suffixes
    if isinstance(matrix, Polyadic):
        return bool(allfinite(matrix))

    # Only the stored elements of a sparse matrix can be non-finite
    if sps.issparse(matrix):
        return bool(np.all(np.isfinite(matrix.data)))

    # A device array is tested where it lives
    if is_gpu(matrix):
        xp = get_backend().xp
        return bool(xp.all(xp.isfinite(matrix.data if issparse_any(matrix) else matrix)))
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


def _is_square_matrix(value: object) -> bool:
    """True for a numeric matrix, sparse matrix or polyadic with two equal dimensions."""

    # A matrix has a two-element shape
    if (not _is_numeric(value)) or (not hasattr(value, 'shape')) or (len(value.shape) != 2):
        return False
    return value.shape[0] == value.shape[1]


def _is_finite_real_scalar(value: object) -> bool:
    """True for a single finite number of a real numeric type."""

    # Finiteness is only asked of a scalar
    return _is_real_scalar(value) and bool(np.isfinite(value))


def _grumble(spin_system: dict, parameters: dict, H: object, R: object, K: object) -> None:
    """Consistency enforcement for echo_sweep inputs."""
    if spin_system['bas']['formalism'] in ('sphten-liouv', 'zeeman-liouv'):
        # DIV: c726b92c6916ab7a1b2542
        if (
            (not _is_square_matrix(H))
            or (not _is_square_matrix(R))
            or (not _is_square_matrix(K))
            or (tuple(H.shape) != tuple(R.shape))
            or (tuple(H.shape) != tuple(K.shape))
            or (not _all_finite(H))
            or (not _all_finite(R))
            or (not _all_finite(K))
        ):
            raise ValueError('H, R, and K must be finite, square, equal-sized matrices.')

        required = [
            'spc_dim',
            'spins',
            'rho0',
            'coil',
            'pulse_dur',
            'pulse_frq',
            'tau',
            'echo_win',
            'timestep',
            'sweep',
            'npoints',
        ]
        for name in required:
            if name not in parameters:
                raise ValueError(f'parameters.{name} is required for echo_sweep.')
        # DIV: f7316cd547e03247ce5909
        if (
            (not _is_finite_real_scalar(parameters['spc_dim']))
            or (np.mod(parameters['spc_dim'], 1) != 0)
            or (parameters['spc_dim'] <= 0)
        ):
            raise ValueError('parameters.spc_dim must be a positive real integer.')
        if (
            (not isinstance(parameters['spins'], list))
            or (len(parameters['spins']) != 1)
            or (not isinstance(parameters['spins'][0], str))
            or (len(parameters['spins'][0]) == 0)
        ):
            raise ValueError('parameters.spins must contain one pulsed isotope.')
        if np.mod(H.shape[0], parameters['spc_dim']) != 0:
            raise ValueError('Liouvillian dimension must be divisible by parameters.spc_dim.')
        for name in ('rho0', 'coil'):
            # DIV: 5462a9d4a91aa84bf7a873
            state_vec = parameters[name]
            if (
                (not _is_numeric(state_vec))
                or (not hasattr(state_vec, 'shape'))
                or (not ((len(state_vec.shape) == 1) or ((len(state_vec.shape) == 2) and (state_vec.shape[1] == 1))))
                or (state_vec.shape[0] != H.shape[0])
                or (not _all_finite(state_vec))
            ):
                raise ValueError(f'parameters.{name} must be a finite rotor-augmented state.')
        for name in ('pulse_dur', 'pulse_frq', 'echo_win', 'timestep', 'sweep'):
            if (not _is_finite_real_scalar(parameters[name])) or (parameters[name] <= 0):
                raise ValueError(f'parameters.{name} must be a finite positive real scalar.')
        if (not _is_finite_real_scalar(parameters['tau'])) or (parameters['tau'] < 0):
            raise ValueError('parameters.tau must be a finite non-negative real scalar.')
        if (
            (not _is_finite_real_scalar(parameters['npoints']))
            or (np.mod(parameters['npoints'], 1) != 0)
            or (parameters['npoints'] <= 2)
        ):
            raise ValueError('parameters.npoints must be a real integer greater than 2.')
        if _round_half_away(parameters['echo_win'] / parameters['timestep']) < 1:
            raise ValueError('parameters.echo_win must contain at least one time sample.')

        return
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
