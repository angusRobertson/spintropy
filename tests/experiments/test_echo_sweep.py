"""Contract tests for experiments/echo_sweep.py.

`echo_sweep.m` is a Hilbert-space pulse sequence that steps through the
Hamiltonian rotor stack `singlerot.m` hands it. Nothing in it is hard physics;
everything in it is bookkeeping, and every piece of bookkeeping is a place an
implementation can be wrong and still return a plausible-looking complex vector:

- **Four MATLAB `round()` calls.** Three turn durations into step counts and
  one turns the rotor phase at the middle of each step into a stack shift that
  can be NEGATIVE. MATLAB rounds halves away from zero and `np.round` rounds
  them to even. The time step here is a power of two, so the ratios 2.5 and 0.5
  and the shifts `s-1/2` are exact ties and the two roundings disagree on them.
- **1-based to 0-based index arithmetic.** `idx=mod(start_idx'-stack_shift,
  spc_dim)+1` loses its `+1`; `start_idx` is a `floor`, not a `round`.
- **The coherence pathway** -1 after the first pulse, +1 after the second. The
  second selection is invisible to an `L+` coil, so the tests that pin it use
  a coil with both signs of coherence in it.
- **`trace(coil'*rho)`** is a conjugate transpose; a complex coil pins the
  conjugate.
- **The answer is complex**, and a real preallocation discards the imaginary
  part with no more than a warning.

The reference every numerical test compares against is `reference_echo()`,
written here with `scipy.linalg.expm` on dense matrices built by hand with
`np.kron`. It calls nothing in `echo_sweep.py`: its offsets are worked out from
the ft_axis formula by hand, its stack indices are closed forms, its step
counts are passed in as integers, its coherence masks come from the diagonal of
a hand-built Lz, and it exponentiates the stack element and the carrier offset
TOGETHER where echo_sweep multiplies two propagators -- which agree only because
every stack element commutes with the electron Lz.

There is also one analytic identity: with a zero rotor stack, at zero offset,
the echo integral of a two-pulse sequence is
``dt*echo_steps*(-1i/2)*sin(theta1)*(1-cos(theta2))/2*trace(L-L+)``.

Coverage: every grumble message and the order the .m checks them in, the legal
edges of the grumble, what counts as a scalar, the four roundings and their ties, the index
arithmetic for static, positive and negative rates, the phase average, the
pathway selection, the detection trace, dtype and shape of the answer, the
propagators actually computed, sparse and dense operands, integer-valued
floats, and the hand-off from `singlerot` on the P1 centre.
"""

from __future__ import annotations

import decimal

import numpy as np
import pytest
import scipy.sparse as sps
from scipy.linalg import expm

import spintropy.experiments.echo_sweep as module
from spintropy import basis, create, diamond_p1, echo_sweep, operator, singlerot, state

# A power-of-two time step makes 2.5*DT/DT and 0.5*DT/DT exact ties
DT = 2.0**-27

# Rotor stack size used throughout
SPC_DIM = 8

# Hand-built single-spin operators, spin 1/2, Zeeman basis ordered (alpha, beta)
SX = np.array([[0.0, 0.5], [0.5, 0.0]], dtype=complex)
SZ = np.diag([0.5, -0.5]).astype(complex)
SP = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
ID2 = np.eye(2, dtype=complex)

# Electron-proton product operators, electron first as create() orders them
EX = np.kron(SX, ID2)
EZ = np.kron(SZ, ID2)
EP = np.kron(SP, ID2)
NX = np.kron(ID2, SX)
NZ = np.kron(ID2, SZ)

# Electron coherence order of every density matrix element, ket minus bra
ORDER = np.real(np.diag(EZ))[:, np.newaxis] - np.real(np.diag(EZ))[np.newaxis, :]


def dense(matrix):
    """Whatever came in, as a dense complex array."""
    return np.asarray(matrix.toarray() if sps.issparse(matrix) else matrix, dtype=complex)


def make_stack(spc_dim=SPC_DIM, sparse=True):
    """A rotor stack whose elements all differ and all commute with the electron Lz.

    Secular and pseudosecular hyperfine plus an electron offset that vary with
    the stack index, and a fixed nuclear Zeeman term.
    """
    stack = []
    for n in range(spc_dim):
        phase = 2 * np.pi * n / spc_dim
        hamiltonian = (
            2
            * np.pi
            * (
                3e6 * np.cos(phase + 0.3) * EZ
                + 8e6 * np.sin(phase + 0.7) * (EZ @ NZ)
                + 2e6 * (1 + n / spc_dim) * (EZ @ NX)
                + 1e6 * NZ
            )
        )
        stack.append(sps.csc_matrix(hamiltonian) if sparse else hamiltonian)
    return stack


def base_parameters(**changes):
    """A small valid parameter set: 3 + 2 + 3 + 4 = 12 steps, 3 phases, 3 offsets."""
    parameters = {
        'spins': ['E'],
        'rho0': EZ.copy(),
        'coil': EP.copy(),
        'pulse_dur': 3 * DT,
        'pulse_frq': 10e6,
        'tau': 2 * DT,
        'echo_win': 4 * DT,
        'timestep': DT,
        'rate': 0,
        'nphases': 3,
        'sweep': 12e6,
        'npoints': 3,
        'spc_dim': SPC_DIM,
    }
    parameters.update(changes)
    return parameters


def hand_offsets(sweep, npoints):
    """ft_axis(0,sweep,npoints) by hand: odd counts centred on zero, even ones start at -sweep/2."""
    step = sweep / npoints
    if npoints % 2 == 1:
        return step * (np.arange(npoints) - (npoints - 1) / 2)
    return -sweep / 2 + step * np.arange(npoints)


def start_of(j, spc_dim, nphases):
    """floor(j*spc_dim/nphases), in integer arithmetic."""
    return (j * spc_dim) // nphases


def matlab_round(value):
    """MATLAB round() through the decimal module: exact binary value, ties away from zero."""
    return int(decimal.Decimal(value).quantize(decimal.Decimal(1), rounding=decimal.ROUND_HALF_UP))


def reference_echo(stack, parameters, steps, stack_index, orders=(-1, +1)):
    """The sequence written out one step at a time with scipy's expm.

    `steps` is (pulse_steps, delay_steps, echo_steps), worked out by hand by
    the caller. `stack_index(j, s)` is the 0-based stack element for start
    phase j at the 1-based step s. `orders` are the two coherence selections,
    or None for no selection at all.
    """
    pulse_steps, delay_steps, echo_steps = steps
    nsteps = 2 * pulse_steps + delay_steps + echo_steps
    dt = parameters['timestep']
    rho0 = dense(parameters['rho0'])
    coil = dense(parameters['coil'])
    offsets = hand_offsets(parameters['sweep'], int(parameters['npoints']))
    echo = np.zeros(len(offsets), dtype=complex)
    for k, offset in enumerate(offsets):
        for j in range(int(parameters['nphases'])):
            rho = rho0.copy()
            for s in range(1, nsteps + 1):
                generator = dense(stack[stack_index(j, s)]) + 2 * np.pi * offset * EZ
                if s <= pulse_steps or pulse_steps + delay_steps < s <= 2 * pulse_steps + delay_steps:
                    generator = generator + 2 * np.pi * parameters['pulse_frq'] * EX
                step_prop = expm(-1j * dt * generator)
                rho = step_prop @ rho @ step_prop.conj().T
                if orders is not None and s == pulse_steps:
                    rho = np.where(ORDER == orders[0], rho, 0)
                if orders is not None and s == 2 * pulse_steps + delay_steps:
                    rho = np.where(ORDER == orders[1], rho, 0)
                if s > 2 * pulse_steps + delay_steps:
                    echo[k] = echo[k] + np.trace(coil.conj().T @ rho)
    return dt * echo / int(parameters['nphases'])


def static_index(parameters):
    """Rate zero: every step uses the start element."""
    return lambda j, s: start_of(j, int(parameters['spc_dim']), int(parameters['nphases']))


def relative_gap(a, b):
    """max|a-b| over max|b|."""
    return np.max(np.abs(a - b)) / np.max(np.abs(b))


@pytest.fixture(scope='module')
def spin_system():
    """An electron and a proton in zeeman-hilb; the Hamiltonian comes from make_stack()."""
    sys = {'isotopes': ['E', '1H'], 'magnet': 3.4, 'output': 'hush'}
    inter = {'zeeman': {'scalar': [2.0023, 0.0]}}
    return basis(create(sys, inter), {'formalism': 'zeeman-hilb', 'approximation': 'none'})


class TestTheFixture:
    """The hand-built operators ARE the ones create() makes, so the reference is about the right system."""

    @pytest.mark.parametrize(('name', 'expected'), [('Lx', EX), ('Lz', EZ), ('L+', EP)])
    def test_electron_operators_match(self, spin_system, name, expected):
        assert np.allclose(dense(operator(spin_system, name, 'E')), expected, rtol=0, atol=1e-15)

    def test_the_proton_is_the_second_factor(self, spin_system):
        assert np.allclose(dense(operator(spin_system, 'Lz', '1H')), NZ, rtol=0, atol=1e-15)

    def test_every_stack_element_commutes_with_the_electron_lz(self):
        for element in make_stack(sparse=False):
            assert np.max(np.abs(element @ EZ - EZ @ element)) == 0.0

    def test_the_stack_elements_differ(self):
        """If they did not, no index arithmetic could be tested with this stack."""
        stack = make_stack(sparse=False)
        for n in range(1, SPC_DIM):
            assert np.max(np.abs(stack[n] - stack[0])) > 1e5


class TestTheRounding:
    """MATLAB round() is halves away from zero; np.round is halves to even."""

    def test_the_helper_breaks_ties_away_from_zero(self):
        values = np.array([0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, 2.4, -2.6, 0.49999999999999994])
        expected = np.array([1, 2, 3, 4, -1, -2, -3, 2, -3, 0])
        assert np.array_equal(module._round_half_away(values), expected)
        assert not np.array_equal(np.round(values), expected)

    def test_the_helper_takes_a_scalar(self):
        assert module._round_half_away(2.5) == 3.0
        assert module._round_half_away(-2.5) == -3.0

    def test_step_counts_are_rounded_away_from_zero(self, spin_system):
        """2.5 steps of pulse, 0.5 of delay, 2.5 of echo: MATLAB gives 3, 1, 3 and numpy 2, 0, 2."""
        stack = make_stack()
        parameters = base_parameters(pulse_dur=2.5 * DT, tau=0.5 * DT, echo_win=2.5 * DT)
        assert parameters['pulse_dur'] / parameters['timestep'] == 2.5
        assert parameters['tau'] / parameters['timestep'] == 0.5
        got = echo_sweep(spin_system, parameters, stack)
        expected = reference_echo(stack, parameters, (3, 1, 3), static_index(parameters))
        wrong = reference_echo(stack, parameters, (2, 0, 2), static_index(parameters))
        assert relative_gap(got, expected) < 1e-9
        assert relative_gap(wrong, expected) > 1e-2

    def test_a_zero_delay_is_legal(self, spin_system):
        stack = make_stack()
        parameters = base_parameters(tau=0.0)
        got = echo_sweep(spin_system, parameters, stack)
        expected = reference_echo(stack, parameters, (3, 0, 4), static_index(parameters))
        assert relative_gap(got, expected) < 1e-9


class TestTheStaticCase:
    """Rate zero: the stack index is the start index at every step."""

    def test_matches_the_reference(self, spin_system):
        stack = make_stack()
        parameters = base_parameters()
        got = echo_sweep(spin_system, parameters, stack)
        expected = reference_echo(stack, parameters, (3, 2, 4), static_index(parameters))
        assert relative_gap(got, expected) < 1e-9

    def test_start_phases_are_floored(self, spin_system):
        """floor((0:2)*8/3) = [0 2 5]; round would give [0 3 5] and spc_dim//nphases steps [0 2 4]."""
        stack = make_stack()
        parameters = base_parameters()
        got = echo_sweep(spin_system, parameters, stack)
        for wrong_starts in ([0, 3, 5], [0, 2, 4]):
            wrong = reference_echo(stack, parameters, (3, 2, 4), lambda j, s: wrong_starts[j])
            assert relative_gap(got, wrong) > 1e-2

    def test_the_phase_average_divides_by_nphases(self, spin_system):
        """One phase is element 0 alone; the answer is its echo, not a third of it."""
        stack = make_stack()
        parameters = base_parameters(nphases=1)
        got = echo_sweep(spin_system, parameters, stack)
        expected = reference_echo(stack, parameters, (3, 2, 4), lambda j, s: 0)
        assert relative_gap(got, expected) < 1e-9

    def test_even_point_counts_start_at_minus_half_the_sweep(self, spin_system):
        stack = make_stack()
        parameters = base_parameters(npoints=4)
        got = echo_sweep(spin_system, parameters, stack)
        expected = reference_echo(stack, parameters, (3, 2, 4), static_index(parameters))
        assert relative_gap(got, expected) < 1e-9


class TestTheRotorStepping:
    """The stack index advances with the rotor, and it is reached."""

    TIE_RATE = 1 / (DT * SPC_DIM)

    def test_the_tie_rate_puts_every_step_on_a_tie(self):
        """rate*timestep*(s-1/2)*spc_dim is exactly s-1/2, so MATLAB shifts by s and numpy by 0,2,2,4,4,..."""
        shifts = self.TIE_RATE * DT * (np.arange(1, 13) - 1 / 2) * SPC_DIM
        assert np.array_equal(shifts, np.arange(1, 13) - 0.5)

    def test_positive_rate_steps_backwards_through_the_stack(self, spin_system):
        stack = make_stack()
        parameters = base_parameters(rate=self.TIE_RATE)
        got = echo_sweep(spin_system, parameters, stack)
        expected = reference_echo(stack, parameters, (3, 2, 4), lambda j, s: (start_of(j, 8, 3) - s) % 8)
        assert relative_gap(got, expected) < 1e-9

    def test_negative_rate_steps_forwards_through_the_stack(self, spin_system):
        """round(-(s-1/2)) is -s in MATLAB; numpy would give -0,-2,-2,-4,..."""
        stack = make_stack()
        parameters = base_parameters(rate=-self.TIE_RATE)
        got = echo_sweep(spin_system, parameters, stack)
        expected = reference_echo(stack, parameters, (3, 2, 4), lambda j, s: (start_of(j, 8, 3) + s) % 8)
        assert relative_gap(got, expected) < 1e-9

    def test_the_rotating_answer_is_not_the_static_one(self, spin_system):
        """The premise of the two tests above: an implementation that never advanced the stack fails them."""
        stack = make_stack()
        parameters = base_parameters(rate=self.TIE_RATE)
        rotating = echo_sweep(spin_system, parameters, stack)
        frozen = reference_echo(stack, parameters, (3, 2, 4), static_index(parameters))
        assert relative_gap(rotating, frozen) > 1e-2

    def test_banker_rounding_of_the_shift_would_be_caught(self, spin_system):
        stack = make_stack()
        parameters = base_parameters(rate=self.TIE_RATE)
        got = echo_sweep(spin_system, parameters, stack)
        wrong = reference_echo(
            stack, parameters, (3, 2, 4), lambda j, s: (start_of(j, 8, 3) - int(np.round(s - 0.5))) % 8
        )
        assert relative_gap(got, wrong) > 1e-2

    @pytest.mark.parametrize('sign', [+1, -1])
    def test_a_generic_rate_samples_the_middle_of_each_step(self, spin_system, sign):
        """0.37 stack elements per step, no ties; the shift is taken at s-1/2, not at s."""
        stack = make_stack()
        rate = sign * 0.37 / (DT * SPC_DIM)
        parameters = base_parameters(rate=rate)
        shifts = [rate * DT * (s - 0.5) * SPC_DIM for s in range(1, 13)]
        assert min(abs(abs(x) % 1 - 0.5) for x in shifts) > 1e-3
        got = echo_sweep(spin_system, parameters, stack)
        expected = reference_echo(
            stack,
            parameters,
            (3, 2, 4),
            lambda j, s: (start_of(j, 8, 3) - matlab_round(rate * DT * (s - 0.5) * SPC_DIM)) % 8,
        )
        at_the_end = reference_echo(
            stack,
            parameters,
            (3, 2, 4),
            lambda j, s: (start_of(j, 8, 3) - matlab_round(rate * DT * s * SPC_DIM)) % 8,
        )
        assert relative_gap(got, expected) < 1e-9
        assert relative_gap(got, at_the_end) > 1e-3


class TestThePropagatorsComputed:
    """Only the stack elements the sequence visits are exponentiated."""

    def count_calls(self, spin_system, parameters, stack, monkeypatch):
        calls = []
        real = module.propagator

        def counting(spin_system, generator, timestep):
            calls.append(generator)
            return real(spin_system, generator, timestep)

        monkeypatch.setattr(module, 'propagator', counting)
        echo_sweep(spin_system, parameters, stack)
        return len(calls)

    def test_static_visits_the_three_start_elements(self, spin_system, monkeypatch):
        """3 free propagators, then per offset 1 carrier and 3 pulse propagators."""
        count = self.count_calls(spin_system, base_parameters(), make_stack(), monkeypatch)
        assert count == 3 + 3 * (1 + 3)

    def test_rotation_visits_the_whole_stack(self, spin_system, monkeypatch):
        parameters = base_parameters(rate=1 / (DT * SPC_DIM))
        count = self.count_calls(spin_system, parameters, make_stack(), monkeypatch)
        assert count == 8 + 3 * (1 + 8)

    def test_an_unvisited_element_does_not_touch_the_answer(self, spin_system):
        stack = make_stack()
        altered = list(stack)
        altered[1] = sps.csc_matrix(2 * np.pi * 5e7 * (EZ @ NZ))
        parameters = base_parameters()
        assert np.array_equal(echo_sweep(spin_system, parameters, stack), echo_sweep(spin_system, parameters, altered))


class TestTheCoherencePathway:
    """-1 on the electron after the first pulse, +1 after the second."""

    def test_both_selections_are_load_bearing(self, spin_system):
        """With an Lx coil, which sees +1 and -1 alike, dropping either selection changes the answer."""
        stack = make_stack()
        parameters = base_parameters(coil=EX.copy())
        got = echo_sweep(spin_system, parameters, stack)
        expected = reference_echo(stack, parameters, (3, 2, 4), static_index(parameters))
        assert relative_gap(got, expected) < 1e-9
        for wrong_orders in (None, (-1, -1), (+1, +1), (+1, -1), (0, +1)):
            wrong = reference_echo(stack, parameters, (3, 2, 4), static_index(parameters), orders=wrong_orders)
            assert relative_gap(got, wrong) > 1e-2

    def test_the_first_selection_is_load_bearing_for_an_l_plus_coil(self, spin_system):
        stack = make_stack()
        parameters = base_parameters()
        got = echo_sweep(spin_system, parameters, stack)
        unselected = reference_echo(stack, parameters, (3, 2, 4), static_index(parameters), orders=None)
        assert relative_gap(got, unselected) > 1e-2


class TestTheDetection:
    """echo(k)=echo(k)+trace(parameters.coil'*rho), then timestep*echo/nphases."""

    def test_a_complex_coil_is_conjugated(self, spin_system):
        stack = make_stack()
        coil = (1 + 2j) * EP + (0.5 - 1j) * EX
        parameters = base_parameters(coil=coil)
        got = echo_sweep(spin_system, parameters, stack)
        expected = reference_echo(stack, parameters, (3, 2, 4), static_index(parameters))
        transposed_only = reference_echo(stack, base_parameters(coil=coil.conj()), (3, 2, 4), static_index(parameters))
        assert relative_gap(got, expected) < 1e-9
        assert relative_gap(got, transposed_only) > 1e-2

    def test_the_answer_is_a_complex_vector_of_npoints(self, spin_system):
        got = echo_sweep(spin_system, base_parameters(), make_stack())
        assert got.shape == (3,)
        assert np.iscomplexobj(got)
        assert np.max(np.abs(got.imag)) > 0.1 * np.max(np.abs(got))
        assert np.max(np.abs(got.real)) > 0.1 * np.max(np.abs(got))

    def test_the_two_pulse_echo_identity(self, spin_system):
        """Zero stack, zero offset, 90 degree pulses: trace(L-L+) is 2 with the proton along,
        so the echo integral is dt*echo_steps*(-1i/4)*2."""
        stack = [sps.csc_matrix((4, 4), dtype=complex) for _ in range(SPC_DIM)]
        pulse_frq = 1 / (4 * 3 * DT)
        parameters = base_parameters(pulse_frq=pulse_frq)
        got = echo_sweep(spin_system, parameters, stack)
        theta = 2 * np.pi * pulse_frq * 3 * DT
        expected = DT * 4 * (-1j / 2) * np.sin(theta) * (1 - np.cos(theta)) / 2 * 2
        assert theta == pytest.approx(np.pi / 2, rel=1e-15)
        assert got[1] == pytest.approx(expected, rel=1e-12)


class TestOperandForms:
    """Sparse or dense, int or integer-valued float: the same answer."""

    def test_dense_and_sparse_operands_agree(self, spin_system):
        sparse_answer = echo_sweep(spin_system, base_parameters(), make_stack(sparse=True))
        dense_answer = echo_sweep(
            spin_system,
            base_parameters(rho0=sps.csc_matrix(EZ), coil=sps.csc_matrix(EP)),
            make_stack(sparse=False),
        )
        assert relative_gap(dense_answer, sparse_answer) < 1e-12

    def test_state_built_operands_agree_with_hand_built_ones(self, spin_system):
        hand = echo_sweep(spin_system, base_parameters(), make_stack())
        built = echo_sweep(
            spin_system,
            base_parameters(rho0=state(spin_system, 'Lz', 'E'), coil=state(spin_system, 'L+', 'E')),
            make_stack(),
        )
        assert relative_gap(built, hand) < 1e-12

    def test_integer_valued_floats_are_accepted(self, spin_system):
        """MATLAB has only doubles; grumble accepts 8.0, and the answer is unchanged."""
        as_ints = echo_sweep(spin_system, base_parameters(rate=1 / (DT * SPC_DIM)), make_stack())
        as_floats = echo_sweep(
            spin_system,
            base_parameters(rate=1 / (DT * SPC_DIM), spc_dim=8.0, nphases=3.0, npoints=3.0),
            make_stack(),
        )
        assert np.array_equal(as_ints, as_floats)

    def test_r_and_k_are_optional_and_ignored(self, spin_system):
        stack = make_stack()
        without = echo_sweep(spin_system, base_parameters(), stack)
        with_them = echo_sweep(spin_system, base_parameters(), stack, 'not a matrix', None)
        assert np.array_equal(without, with_them)


def _hilbert_system():
    """The P1 centre in zeeman-hilb, as the example builds it."""
    sys, inter = diamond_p1({'orientation': '111', 'nitrogen': '14N'})
    sys['magnet'] = 6.9156
    sys['output'] = 'hush'
    return basis(create(sys, inter), {'formalism': 'zeeman-hilb', 'approximation': 'none'})


class TestTheSinglerotHandOff:
    """singlerot's zeeman-hilb branch hands over a list of spc_dim sparse matrices and parameters.spc_dim."""

    def test_singlerot_runs_the_sequence_on_the_p1_centre(self):
        spin_system = _hilbert_system()
        parameters = {
            'axis': [1, 1, 1],
            'max_rank': 2,
            'spins': ['E'],
            'rho0': state(spin_system, 'Lz', 'E'),
            'coil': state(spin_system, 'L+', 'E'),
            'pulse_dur': 10e-9,
            'pulse_frq': 416e3,
            'tau': 5e-9,
            'echo_win': 10e-9,
            'timestep': 5e-9,
            'nphases': 2,
            'offset': 0,
            'sweep': 3e8,
            'npoints': 3,
            'grid': 'single_crystal',
            'verbose': 0,
            'rate': 37e3,
            'serial': True,
        }
        answer = singlerot(spin_system, echo_sweep, parameters, 'esr')
        assert answer.shape == (3,)
        assert np.iscomplexobj(answer)
        assert np.all(np.isfinite(answer))
        assert np.max(np.abs(answer)) > 0


# The grumble, clause by clause, in the order the .m checks them
GRUMBLE_CASES = [
    ('spc_dim', 'drop', 'rotor stack size must be specified in parameters.spc_dim field.'),
    *[
        ('spc_dim', value, 'parameters.spc_dim must be a positive real integer.')
        for value in (
            0,
            -8,
            7.5,
            np.nan,
            np.inf,
            True,
            8 + 0j,
            '8',
            [8],
            np.array([8, 8]),
            np.array([8]),
            sps.csc_matrix([[8]]),
        )
    ],
    ('spins', 'drop', 'the pulsed spin must be specified in parameters.spins field.'),
    *[
        ('spins', value, 'parameters.spins must be a one-element cell array of character strings.')
        for value in ('E', ['E', '1H'], [1], ('E',))
    ],
    ('rho0', 'drop', 'initial state must be specified in parameters.rho0 field.'),
    *[
        ('rho0', value, 'parameters.rho0 must be a finite matrix of the same dimension as the elements of H.')
        for value in (
            EZ.tolist(),
            np.eye(2),
            EZ.ravel(),
            np.where(EZ != 0, np.nan, 0),
            np.eye(4, dtype=bool),
            sps.csc_matrix(np.diag([np.inf, 1, 1, 1])),
        )
    ],
    ('coil', 'drop', 'detection state must be specified in parameters.coil field.'),
    *[
        ('coil', value, 'parameters.coil must be a finite matrix of the same dimension as the elements of H.')
        for value in (EP.tolist(), np.eye(2), np.where(EP != 0, np.inf, 0), np.eye(4, dtype=bool))
    ],
    ('pulse_dur', 'drop', 'pulse duration must be specified in parameters.pulse_dur field.'),
    *[
        ('pulse_dur', value, 'parameters.pulse_dur must be a finite positive real scalar.')
        for value in (0.0, -DT, np.inf, np.nan, 3 * DT + 0j, '1', [3 * DT, DT], True, np.array([3 * DT]))
    ],
    ('pulse_frq', 'drop', 'pulse nutation frequency must be specified in parameters.pulse_frq field.'),
    *[
        ('pulse_frq', value, 'parameters.pulse_frq must be a finite positive real scalar.')
        for value in (0.0, -1e6, np.inf, np.nan, 1e6 + 1j, 'x')
    ],
    ('tau', 'drop', 'interpulse delay must be specified in parameters.tau field.'),
    *[
        ('tau', value, 'parameters.tau must be a finite non-negative real scalar.')
        for value in (-DT, np.inf, np.nan, DT + 0j, 'x', True)
    ],
    ('echo_win', 'drop', 'echo integration window must be specified in parameters.echo_win field.'),
    *[
        ('echo_win', value, 'parameters.echo_win must be a finite positive real scalar.')
        for value in (0.0, -DT, np.inf, np.nan, 'x')
    ],
    ('timestep', 'drop', 'propagation time step must be specified in parameters.timestep field.'),
    *[
        ('timestep', value, 'parameters.timestep must be a finite positive real scalar.')
        for value in (0.0, -DT, np.inf, np.nan, DT + 0j, None, np.array([DT]))
    ],
    ('pulse_dur', 0.5 * DT, 'parameters.pulse_dur must not be shorter than parameters.timestep.'),
    ('echo_win', 0.5 * DT, 'parameters.echo_win must not be shorter than parameters.timestep.'),
    ('rate', 'drop', 'spinning rate must be specified in parameters.rate field.'),
    *[
        ('rate', value, 'parameters.rate must be a finite real scalar.')
        for value in (np.inf, -np.inf, np.nan, 1e3 + 1j, '0', True, [0, 0], np.array([0.0]), sps.csc_matrix([[0.0]]))
    ],
    ('nphases', 'drop', 'number of rotor phases must be specified in parameters.nphases field.'),
    *[
        ('nphases', value, 'parameters.nphases must be a positive real integer not exceeding parameters.spc_dim.')
        for value in (0, 1.5, 9, True, 3 + 0j, np.nan, '3', np.array([3]))
    ],
    ('sweep', 'drop', 'carrier sweep width must be specified in parameters.sweep field.'),
    *[
        ('sweep', value, 'parameters.sweep must be a finite positive real scalar.')
        for value in (0.0, -1e6, np.inf, np.nan, 1e6j, np.array([12e6]))
    ],
    ('npoints', 'drop', 'number of carrier offsets must be specified in parameters.npoints field.'),
    *[
        ('npoints', value, 'parameters.npoints must be a real integer greater than 2.')
        for value in (2, 1, 3.5, True, 3 + 0j, np.inf, '3', np.array([3]))
    ],
]


class TestTheGrumble:
    """Every message, verbatim from echo_sweep.m, each one reached by breaking only its own clause;
    then all of them at once, repaired in the .m's order; and the legal edges of each boundary."""

    @pytest.mark.parametrize(('key', 'value', 'message'), GRUMBLE_CASES)
    def test_parameter_clauses(self, spin_system, key, value, message):
        parameters = base_parameters()
        if isinstance(value, str) and value == 'drop':
            del parameters[key]
        else:
            parameters[key] = value
        with pytest.raises(ValueError) as caught:
            echo_sweep(spin_system, parameters, make_stack())
        assert str(caught.value) == message

    def test_the_formalism_is_checked_first(self, spin_system):
        liouville = dict(spin_system)
        liouville['bas'] = dict(spin_system['bas'])
        liouville['bas']['formalism'] = 'sphten-liouv'
        parameters = base_parameters()
        del parameters['spc_dim']
        with pytest.raises(ValueError) as caught:
            echo_sweep(liouville, parameters, make_stack())
        assert str(caught.value) == 'this function is only available in zeeman-hilb formalism.'

    @pytest.mark.parametrize(
        'stack',
        [
            tuple(make_stack()),
            make_stack()[:-1],
            make_stack() + make_stack()[:1],
            make_stack()[:-1] + [np.zeros((4, 3))],
            make_stack()[:-1] + [np.zeros((4, 4, 1))],
            make_stack()[:-1] + [np.eye(4, dtype=bool)],
            make_stack()[:-1] + [np.eye(4).tolist()],
            make_stack()[:-1] + [None],
        ],
        ids=['tuple', 'short', 'long', 'rectangular', 'three_d', 'logical', 'nested_list', 'none'],
    )
    def test_h_must_be_a_list_of_spc_dim_square_matrices(self, spin_system, stack):
        with pytest.raises(ValueError) as caught:
            echo_sweep(spin_system, base_parameters(), stack)
        assert str(caught.value) == 'H must be a vector cell array of parameters.spc_dim square matrices.'

    def test_h_elements_must_share_a_dimension(self, spin_system):
        stack = make_stack()[:-1] + [np.zeros((2, 2))]
        with pytest.raises(ValueError) as caught:
            echo_sweep(spin_system, base_parameters(), stack)
        assert str(caught.value) == 'all matrices in H must have the same dimension.'

    @pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize('sparse', [True, False])
    def test_h_elements_must_be_finite(self, spin_system, bad, sparse):
        element = np.diag([bad, 1.0, 1.0, 1.0]).astype(complex)
        stack = make_stack()[:-1] + [sps.csc_matrix(element) if sparse else element]
        with pytest.raises(ValueError) as caught:
            echo_sweep(spin_system, base_parameters(), stack)
        assert str(caught.value) == 'the elements of H must have finite entries.'

    @pytest.mark.parametrize('sparse', [True, False])
    def test_h_elements_must_be_hermitian(self, spin_system, sparse):
        element = dense(make_stack()[3]) + 1j * 2 * np.pi * 1e5 * (EZ @ NX)
        stack = make_stack()
        stack[3] = sps.csc_matrix(element) if sparse else element
        with pytest.raises(ValueError) as caught:
            echo_sweep(spin_system, base_parameters(), stack)
        assert str(caught.value) == 'the elements of H must be Hermitian.'

    def test_hermiticity_is_judged_relative_to_the_norm(self, spin_system):
        """norm(x-x',1) against liouv_zero*norm(x,1): 1e-3 of anti-Hermitian part on a 1e8 matrix passes."""
        element = dense(make_stack()[3]) + 1j * 1e-3 * (EZ @ NX)
        assert np.linalg.norm(element - element.conj().T, 1) > 1e-10
        stack = make_stack()
        stack[3] = sps.csc_matrix(element)
        assert echo_sweep(spin_system, base_parameters(), stack).shape == (3,)

    def test_h_must_have_the_dimension_of_the_spin_system(self, spin_system):
        stack = [sps.csc_matrix(2 * np.pi * 1e6 * SZ) for _ in range(SPC_DIM)]
        with pytest.raises(ValueError) as caught:
            echo_sweep(spin_system, base_parameters(), stack)
        assert str(caught.value) == 'the elements of H must have the dimension of the spin system.'

    @pytest.mark.parametrize('coefficient', [2 * np.pi * 1e6, 1e-8])
    def test_h_must_commute_with_the_pulsed_spin_lz(self, spin_system, coefficient):
        """The tolerance is ABSOLUTE: a 1e-8 rad/s electron Lx term on a 1e8 rad/s matrix still fails."""
        stack = make_stack()
        stack[5] = sps.csc_matrix(dense(stack[5]) + coefficient * EX)
        with pytest.raises(ValueError) as caught:
            echo_sweep(spin_system, base_parameters(), stack)
        assert str(caught.value) == 'the elements of H must commute with the Lz operator of the pulsed spin.'

    @pytest.mark.parametrize(
        'stack',
        [[5.0] * SPC_DIM, [np.float64(5.0)] * SPC_DIM, [np.array(5.0)] * SPC_DIM],
        ids=['float', 'numpy_scalar', 'zero_d'],
    )
    def test_scalar_elements_are_1x1_matrices(self, spin_system, stack):
        """MATLAB ismatrix(5) is true and 5 is square, so H={5,...} passes the cell, size, finiteness and
        Hermiticity clauses and is refused by the dimension clause."""
        with pytest.raises(ValueError) as caught:
            echo_sweep(spin_system, base_parameters(), stack)
        assert str(caught.value) == 'the elements of H must have the dimension of the spin system.'

    def test_a_complex_scalar_element_is_checked_for_hermiticity(self, spin_system):
        with pytest.raises(ValueError) as caught:
            echo_sweep(spin_system, base_parameters(), [5.0 + 1j] * SPC_DIM)
        assert str(caught.value) == 'the elements of H must be Hermitian.'

    def test_pulse_dur_may_equal_timestep(self, spin_system):
        """pulse_dur<timestep is the clause, so one step of pulse is legal."""
        stack = make_stack()
        parameters = base_parameters(pulse_dur=DT)
        got = echo_sweep(spin_system, parameters, stack)
        expected = reference_echo(stack, parameters, (1, 2, 4), static_index(parameters))
        assert relative_gap(got, expected) < 1e-9

    def test_echo_win_may_equal_timestep(self, spin_system):
        stack = make_stack()
        parameters = base_parameters(echo_win=DT)
        got = echo_sweep(spin_system, parameters, stack)
        expected = reference_echo(stack, parameters, (3, 2, 1), static_index(parameters))
        assert relative_gap(got, expected) < 1e-9

    def test_spc_dim_may_be_one(self, spin_system):
        """spc_dim<1 is the clause; a one-element stack is a static sample at any rate."""
        stack = make_stack(1)
        parameters = base_parameters(spc_dim=1, nphases=1, rate=37e3)
        got = echo_sweep(spin_system, parameters, stack)
        expected = reference_echo(stack, parameters, (3, 2, 4), lambda j, s: 0)
        assert relative_gap(got, expected) < 1e-9

    @pytest.mark.parametrize(
        'key', ['spc_dim', 'pulse_dur', 'pulse_frq', 'tau', 'echo_win', 'rate', 'nphases', 'npoints']
    )
    def test_zero_dimensional_arrays_are_scalars(self, spin_system, key):
        """A Python scalar is 0-d: np.array(8) is accepted, and the answer is bit-identical."""
        parameters = base_parameters(rate=1 / (DT * SPC_DIM))
        expected = echo_sweep(spin_system, parameters, make_stack())
        parameters[key] = np.array(parameters[key])
        assert np.array_equal(echo_sweep(spin_system, parameters, make_stack()), expected)

    def test_a_zero_dimensional_sweep_is_refused_by_the_kernel(self, spin_system):
        """The grumble passes it; ft_axis() tests np.isscalar and refuses, with a ValueError of its own
        rather than a TypeError."""
        parameters = base_parameters()
        parameters['sweep'] = np.array(parameters['sweep'])
        with pytest.raises(ValueError) as caught:
            echo_sweep(spin_system, parameters, make_stack())
        assert str(caught.value) == 'sweep must be a positive real scalar.'

    def test_a_zero_dimensional_timestep_gives_the_answer_of_the_number(self, spin_system):
        """propagator() reads a numeric array of one element as the .m reads a scalar."""
        expected = echo_sweep(spin_system, base_parameters(), make_stack())
        parameters = base_parameters()
        parameters['timestep'] = np.array(parameters['timestep'])
        np.testing.assert_array_equal(echo_sweep(spin_system, parameters, make_stack()), expected)

    def test_nphases_may_equal_spc_dim(self, spin_system):
        assert echo_sweep(spin_system, base_parameters(nphases=SPC_DIM), make_stack()).shape == (3,)

    def test_a_negative_rate_is_legal(self, spin_system):
        assert echo_sweep(spin_system, base_parameters(rate=-37e3), make_stack()).shape == (3,)

    def test_every_clause_in_the_order_of_the_m(self, spin_system):
        """Break every clause at once, then repair them one at a time in the .m's order.

        Each message must be the next one down the .m: a grumble that checks
        pulse_frq before pulse_dur, or spins before H, reports the wrong one.
        """
        liouville = dict(spin_system)
        liouville['bas'] = dict(spin_system['bas'])
        liouville['bas']['formalism'] = 'sphten-liouv'
        stack = make_stack()
        state = {'spin_system': liouville, 'H': tuple(stack), 'parameters': {}}
        wrong_hermitian = stack[:-1] + [sps.csc_matrix(dense(stack[-1]) + 1j * 2 * np.pi * 1e5 * (EZ @ NX))]
        noncommuting = stack[:-1] + [sps.csc_matrix(dense(stack[-1]) + 2 * np.pi * 1e6 * EX)]

        def setp(**changes):
            return lambda st: st['parameters'].update(changes)

        def seth(value):
            return lambda st: st.update(H=value)

        stages = [
            (
                'this function is only available in zeeman-hilb formalism.',
                lambda st: st.update(spin_system=spin_system),
            ),
            ('rotor stack size must be specified in parameters.spc_dim field.', setp(spc_dim=0)),
            ('parameters.spc_dim must be a positive real integer.', setp(spc_dim=SPC_DIM)),
            (
                'H must be a vector cell array of parameters.spc_dim square matrices.',
                seth(stack[:-1] + [np.zeros((2, 2))]),
            ),
            ('all matrices in H must have the same dimension.', seth(stack[:-1] + [np.diag([np.nan, 1, 1, 1])])),
            ('the elements of H must have finite entries.', seth(wrong_hermitian)),
            ('the elements of H must be Hermitian.', seth([sps.csc_matrix(2 * np.pi * 1e6 * SZ)] * SPC_DIM)),
            ('the pulsed spin must be specified in parameters.spins field.', setp(spins='E')),
            ('parameters.spins must be a one-element cell array of character strings.', setp(spins=['E'])),
            ('the elements of H must have the dimension of the spin system.', seth(noncommuting)),
            ('the elements of H must commute with the Lz operator of the pulsed spin.', seth(stack)),
            ('initial state must be specified in parameters.rho0 field.', setp(rho0=np.eye(2))),
            (
                'parameters.rho0 must be a finite matrix of the same dimension as the elements of H.',
                setp(rho0=EZ.copy()),
            ),
            ('detection state must be specified in parameters.coil field.', setp(coil=np.eye(2))),
            (
                'parameters.coil must be a finite matrix of the same dimension as the elements of H.',
                setp(coil=EP.copy()),
            ),
            ('pulse duration must be specified in parameters.pulse_dur field.', setp(pulse_dur=-DT)),
            ('parameters.pulse_dur must be a finite positive real scalar.', setp(pulse_dur=0.5 * DT)),
            ('pulse nutation frequency must be specified in parameters.pulse_frq field.', setp(pulse_frq=0.0)),
            ('parameters.pulse_frq must be a finite positive real scalar.', setp(pulse_frq=10e6)),
            ('interpulse delay must be specified in parameters.tau field.', setp(tau=-DT)),
            ('parameters.tau must be a finite non-negative real scalar.', setp(tau=2 * DT)),
            ('echo integration window must be specified in parameters.echo_win field.', setp(echo_win=np.nan)),
            ('parameters.echo_win must be a finite positive real scalar.', setp(echo_win=0.5 * DT)),
            ('propagation time step must be specified in parameters.timestep field.', setp(timestep=0.0)),
            ('parameters.timestep must be a finite positive real scalar.', setp(timestep=DT)),
            ('parameters.pulse_dur must not be shorter than parameters.timestep.', setp(pulse_dur=3 * DT)),
            ('parameters.echo_win must not be shorter than parameters.timestep.', setp(echo_win=4 * DT)),
            ('spinning rate must be specified in parameters.rate field.', setp(rate=np.inf)),
            ('parameters.rate must be a finite real scalar.', setp(rate=0)),
            ('number of rotor phases must be specified in parameters.nphases field.', setp(nphases=SPC_DIM + 1)),
            (
                'parameters.nphases must be a positive real integer not exceeding parameters.spc_dim.',
                setp(nphases=3),
            ),
            ('carrier sweep width must be specified in parameters.sweep field.', setp(sweep=-1.0)),
            ('parameters.sweep must be a finite positive real scalar.', setp(sweep=12e6)),
            ('number of carrier offsets must be specified in parameters.npoints field.', setp(npoints=2)),
            ('parameters.npoints must be a real integer greater than 2.', setp(npoints=3)),
        ]
        assert len(stages) == 35
        for message, repair in stages:
            with pytest.raises(ValueError) as caught:
                echo_sweep(state['spin_system'], state['parameters'], state['H'])
            assert str(caught.value) == message
            repair(state)
        assert echo_sweep(state['spin_system'], state['parameters'], state['H']).shape == (3,)

    def test_the_first_missing_field_is_the_one_reported(self, spin_system):
        """rho0 is checked before coil, as in the .m."""
        parameters = base_parameters()
        del parameters['coil']
        del parameters['rho0']
        with pytest.raises(ValueError) as caught:
            echo_sweep(spin_system, parameters, make_stack())
        assert str(caught.value) == 'initial state must be specified in parameters.rho0 field.'
