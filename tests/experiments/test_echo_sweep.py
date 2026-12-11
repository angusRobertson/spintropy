"""Contract tests for experiments/echo_sweep.py.

`echo_sweep.m` has two branches. In Hilbert space it is a pulse sequence that
steps through the Hamiltonian rotor stack `singlerot.m` hands it; in Liouville
space it propagates a state vector under the rotor-augmented Fokker-Planck
generator `singlerot.m` builds, explicit or with an implicit rotor derivative.
The Liouville branch has its own section at the end of this module.

Nothing in the Hilbert branch is hard physics;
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

The static echoes of the P1 centre through `singlerot` are also pinned to the
numbers MATLAB R2025b's `echo_sweep.m` gives, in all three formalisms.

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
from scipy.linalg import block_diag, expm

import spintropy.experiments.echo_sweep as module
from spintropy import Opium, Polyadic, basis, create, diamond_p1, fourdif, operator, singlerot, state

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


def echo_sweep(spin_system, parameters, H, R=None, K=None):
    """The sequence, with the two superoperators the Hilbert branch never reads left out by default."""
    return module.echo_sweep(spin_system, parameters, H, R, K)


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

    def test_r_and_k_are_required_and_ignored_in_hilbert_space(self, spin_system):
        """The .m names both arguments and hands both to its checks, so a three-argument call is an error."""
        stack = make_stack()
        for short_call in ([spin_system, base_parameters(), stack], [spin_system, base_parameters(), stack, None]):
            with pytest.raises(TypeError):
                module.echo_sweep(*short_call)
        with_none = module.echo_sweep(spin_system, base_parameters(), stack, None, None)
        with_junk = module.echo_sweep(spin_system, base_parameters(), stack, 'not a matrix', np.eye(3))
        assert np.array_equal(with_none, with_junk)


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
        wavefunction = dict(spin_system)
        wavefunction['bas'] = dict(spin_system['bas'])
        wavefunction['bas']['formalism'] = 'zeeman-wavef'
        parameters = base_parameters()
        del parameters['spc_dim']
        with pytest.raises(ValueError) as caught:
            echo_sweep(wavefunction, parameters, make_stack())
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
        wavefunction = dict(spin_system)
        wavefunction['bas'] = dict(spin_system['bas'])
        wavefunction['bas']['formalism'] = 'zeeman-wavef'
        stack = make_stack()
        state = {'spin_system': wavefunction, 'H': tuple(stack), 'parameters': {}}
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


# --------------------------------------------------------------------------
# The Liouville space branch
# --------------------------------------------------------------------------
#
# In sphten-liouv and zeeman-liouv the sequence receives one rotor-augmented
# Fokker-Planck generator in place of a rotor stack. It is propagated with
# step(): the two pulses and the delay as they are given, never rounded to the
# time step, and only the echo window in time steps. The reference below
# exponentiates dense superoperators built with np.kron and uses neither
# step() nor coherence().

# Rotor grid size of the Liouville space fixture
LIOUV_SPC = 3

# Spin space dimension of the electron-proton pair in Liouville space
LIOUV_SPN = 16

# Electron coherence order of every element of a column-stacked density matrix
LIOUV_ORDER = ORDER.flatten(order='F')


def stretch(matrix):
    """A density matrix as a column-stacked state vector."""
    return np.asarray(matrix, dtype=complex).flatten(order='F')


def superoperator(matrix):
    """The commutation superoperator on column-stacked density matrices."""
    unit = np.eye(matrix.shape[0])
    return np.kron(unit, matrix) - np.kron(matrix.T, unit)


def hand_derivative(npoints):
    """The first-derivative Fourier differentiation matrix on equispaced phases, by a dense transform."""
    wave = np.fft.fftfreq(npoints, 1 / npoints)
    if npoints % 2 == 0:
        wave[npoints // 2] = 0
    return np.real(np.fft.ifft(1j * wave[:, np.newaxis] * np.fft.fft(np.eye(npoints), axis=0), axis=0))


def liouville_operands(rate=2e6, sparse=True):
    """A rotor-augmented generator with a turning term, a relaxation superoperator and an empty kinetics one."""
    stack = make_stack(LIOUV_SPC, sparse=False)
    generator = block_diag(*[superoperator(element) for element in stack]) + 1j * 2 * np.pi * rate * np.kron(
        hand_derivative(LIOUV_SPC), np.eye(LIOUV_SPN)
    )
    relaxation = np.kron(np.eye(LIOUV_SPC), -np.diag(1e6 * (1 + np.arange(LIOUV_SPN) / LIOUV_SPN))).astype(complex)
    kinetics = np.zeros_like(relaxation)
    if sparse:
        return [sps.csc_matrix(generator), sps.csc_matrix(relaxation), sps.csc_matrix(kinetics)]
    return [generator, relaxation, kinetics]


def polyadic_generator(rate=2e6):
    """The generator of liouville_operands() as a polyadic whose turning term is an implicit FFT derivative."""
    stack = make_stack(LIOUV_SPC, sparse=False)
    terms = []
    for n in range(LIOUV_SPC):
        selector = sps.csc_matrix(([1.0], ([n], [n])), shape=(LIOUV_SPC, LIOUV_SPC))
        terms.append([selector, sps.csc_matrix(superoperator(stack[n]))])
    _, d_dphi = fourdif({'sys': {'enable': ['polyadic']}}, LIOUV_SPC, 1)
    return Polyadic(terms) + (1j * 2 * np.pi * rate) * Polyadic([[d_dphi, Opium(LIOUV_SPN, 1)]])


def liouville_parameters(**changes):
    """A small valid parameter set: the pulses and the delay are NOT whole numbers of time steps."""
    parameters = {
        'spins': ['E'],
        'rho0': np.kron(np.ones(LIOUV_SPC) / LIOUV_SPC, stretch(EZ)),
        'coil': np.kron(np.ones(LIOUV_SPC), stretch(EP)),
        'pulse_dur': 3.3 * DT,
        'pulse_frq': 10e6,
        'tau': 2.2 * DT,
        'echo_win': 4 * DT,
        'timestep': DT,
        'sweep': 12e6,
        'npoints': 3,
        'spc_dim': LIOUV_SPC,
    }
    parameters.update(changes)
    return parameters


def reference_liouville_echo(operands, parameters, echo_steps, orders=(-1, +1)):
    """The Liouville space sequence with scipy's expm on dense superoperators; operands are [H, R, K]."""
    generator, relaxation, kinetics = operands
    spc_dim = int(parameters['spc_dim'])
    liouvillian = dense(generator) + 1j * dense(relaxation) + 1j * dense(kinetics)
    sx = np.kron(np.eye(spc_dim), superoperator(EX))
    sz = np.kron(np.eye(spc_dim), superoperator(EZ))
    mask = np.tile(LIOUV_ORDER, spc_dim)
    rho0 = dense(parameters['rho0']).reshape(-1)
    coil = dense(parameters['coil']).reshape(-1)
    offsets = hand_offsets(parameters['sweep'], int(parameters['npoints']))
    echo = np.zeros(len(offsets), dtype=complex)
    for k, offset in enumerate(offsets):
        free = liouvillian + 2 * np.pi * offset * sz
        pulse = free + 2 * np.pi * parameters['pulse_frq'] * sx
        rho = expm(-1j * pulse * parameters['pulse_dur']) @ rho0
        if orders is not None:
            rho = np.where(mask == orders[0], rho, 0)
        rho = expm(-1j * free * parameters['tau']) @ rho
        rho = expm(-1j * pulse * parameters['pulse_dur']) @ rho
        if orders is not None:
            rho = np.where(mask == orders[1], rho, 0)
        window = expm(-1j * free * parameters['timestep'])
        for _ in range(echo_steps):
            rho = window @ rho
            echo[k] = echo[k] + np.vdot(coil, rho)
    return parameters['timestep'] * echo


def tapped(log, entry_of, real):
    """A stand-in that notes each call in a list and then does the real work."""

    def stand_in(*args, **kwargs):
        log.append(entry_of(*args, **kwargs))
        return real(*args, **kwargs)

    return stand_in


def with_enable(spin_system, enable):
    """The spin system with another option list, the original left alone."""
    return {**spin_system, 'sys': {**spin_system['sys'], 'enable': list(enable)}}


@pytest.fixture(scope='module')
def liouville_system():
    """The electron and the proton of the Hilbert space fixture, in zeeman-liouv."""
    sys = {'isotopes': ['E', '1H'], 'magnet': 3.4, 'output': 'hush'}
    inter = {'zeeman': {'scalar': [2.0023, 0.0]}}
    return basis(create(sys, inter), {'formalism': 'zeeman-liouv', 'approximation': 'none'})


@pytest.fixture
def step_log(monkeypatch):
    """Every step() call the sequence makes, as (generator, time step), with the real step() doing the work."""
    calls = []
    real_step = module.step

    def recording_step(spin_system, generator, rho, time_step):
        calls.append((generator, time_step))
        return real_step(spin_system, generator, rho, time_step)

    monkeypatch.setattr(module, 'step', recording_step)
    return calls


class TestTheLiouvilleFixture:
    """The hand-built superoperators and stretched states ARE the ones the kernel makes."""

    @pytest.mark.parametrize(('name', 'expected'), [('Lx', EX), ('Lz', EZ)])
    def test_commutation_superoperators_match(self, liouville_system, name, expected):
        assert np.allclose(dense(operator(liouville_system, name, 'E')), superoperator(expected), rtol=0, atol=1e-14)

    @pytest.mark.parametrize(('name', 'expected'), [('Lz', EZ), ('L+', EP)])
    def test_states_are_column_stacked_density_matrices(self, liouville_system, name, expected):
        assert np.allclose(dense(state(liouville_system, name, 'E')).reshape(-1), stretch(expected), rtol=0, atol=1e-14)

    def test_the_hand_derivative_is_antisymmetric_and_differentiates_a_sine(self):
        derivative = hand_derivative(5)
        phases = 2 * np.pi * np.arange(5) / 5
        assert np.allclose(derivative, -derivative.T, rtol=0, atol=1e-14)
        assert np.allclose(derivative @ np.sin(phases), np.cos(phases), rtol=0, atol=1e-13)

    def test_the_turning_term_changes_the_reference(self):
        """Otherwise a sequence that ignored the rotor part of the generator would pass."""
        parameters = liouville_parameters()
        turning = reference_liouville_echo(liouville_operands(), parameters, 4)
        still = reference_liouville_echo(liouville_operands(rate=0), parameters, 4)
        assert relative_gap(turning, still) > 1e-3


class TestTheLiouvilleBranch:
    """The Fokker-Planck sequence against the dense reference, piece by piece."""

    def test_matches_the_reference(self, liouville_system):
        parameters = liouville_parameters()
        generator, relaxation, kinetics = liouville_operands()
        got = echo_sweep(liouville_system, parameters, generator, relaxation, kinetics)
        expected = reference_liouville_echo([generator, relaxation, kinetics], parameters, 4)
        assert relative_gap(got, expected) < 1e-9

    def test_the_answer_is_a_complex_vector_of_npoints(self, liouville_system):
        got = echo_sweep(liouville_system, liouville_parameters(npoints=4), *liouville_operands())
        assert got.shape == (4,)
        assert got.dtype == np.complex128
        assert np.max(np.abs(got.imag)) > 0

    def test_relaxation_and_kinetics_are_read(self, liouville_system):
        """Both enter the Liouvillian with a factor of the imaginary unit."""
        parameters = liouville_parameters()
        generator, relaxation, _ = liouville_operands()
        exchange = sps.csc_matrix(np.kron(np.eye(LIOUV_SPC), -3e6 * np.diag(np.arange(LIOUV_SPN) % 3)).astype(complex))
        got = echo_sweep(liouville_system, parameters, generator, relaxation, exchange)
        expected = reference_liouville_echo([generator, relaxation, exchange], parameters, 4)
        without = reference_liouville_echo([generator, 0 * relaxation, 0 * exchange], parameters, 4)
        only_relaxation = reference_liouville_echo([generator, relaxation, 0 * exchange], parameters, 4)
        assert relative_gap(got, expected) < 1e-9
        assert relative_gap(expected, without) > 1e-3
        assert relative_gap(expected, only_relaxation) > 1e-3

    def test_both_selections_are_load_bearing(self, liouville_system):
        """An Lx coil reads both signs of coherence, so each selection changes the answer."""
        parameters = liouville_parameters(coil=np.kron(np.ones(LIOUV_SPC), stretch(EX)))
        operands = liouville_operands()
        got = echo_sweep(liouville_system, parameters, *operands)
        assert relative_gap(got, reference_liouville_echo(operands, parameters, 4)) < 1e-9
        for orders in (None, (+1, +1), (-1, -1), (+1, -1)):
            assert relative_gap(got, reference_liouville_echo(operands, parameters, 4, orders=orders)) > 1e-3

    def test_a_complex_coil_is_conjugated(self, liouville_system):
        """A coil of (1+2i) L+ reads the +1 coherence with the factor (1-2i)."""
        parameters = liouville_parameters(coil=np.kron(np.ones(LIOUV_SPC), stretch((1 + 2j) * EP)))
        operands = liouville_operands()
        got = echo_sweep(liouville_system, parameters, *operands)
        assert relative_gap(got, reference_liouville_echo(operands, parameters, 4)) < 1e-9

    @pytest.mark.parametrize(('window', 'samples'), [(2.3, 2), (2.5, 3), (2.7, 3), (3.5, 4)])
    def test_the_echo_window_is_rounded_to_the_nearest_sample_and_ties_away_from_zero(
        self, liouville_system, step_log, window, samples
    ):
        """2.5 time steps are three samples, where rounding to even would take two; 2.3 are two, not three."""
        parameters = liouville_parameters(echo_win=window * DT)
        operands = liouville_operands()
        got = echo_sweep(liouville_system, parameters, *operands)
        assert relative_gap(got, reference_liouville_echo(operands, parameters, samples)) < 1e-9
        assert sum(1 for _, time_step in step_log if time_step == DT) == 3 * samples

    def test_only_the_echo_window_is_stepped(self, liouville_system, step_log):
        """Each pulse and the delay are one step() call of their own length, whatever the time step."""
        parameters = liouville_parameters()
        echo_sweep(liouville_system, parameters, *liouville_operands())
        per_offset = [time_step for _, time_step in step_log[:7]]
        assert per_offset == [3.3 * DT, 2.2 * DT, 3.3 * DT, DT, DT, DT, DT]
        assert len(step_log) == 3 * 7

    def test_the_pulse_and_free_generators_are_the_ones_stepped(self, liouville_system, step_log):
        """The pulses run under the generator with the microwave term, the delay and the window without it."""
        parameters = liouville_parameters()
        generator, relaxation, kinetics = liouville_operands()
        echo_sweep(liouville_system, parameters, generator, relaxation, kinetics)
        liouvillian = dense(generator) + 1j * dense(relaxation)
        sx = np.kron(np.eye(LIOUV_SPC), superoperator(EX))
        sz = np.kron(np.eye(LIOUV_SPC), superoperator(EZ))
        offsets = hand_offsets(parameters['sweep'], parameters['npoints'])
        for k in range(3):
            free = liouvillian + 2 * np.pi * offsets[k] * sz
            pulse = free + 2 * np.pi * parameters['pulse_frq'] * sx
            stepped = [dense(entry[0]) for entry in step_log[7 * k : 7 * k + 7]]
            for position, expected in enumerate([pulse, free, pulse, free, free, free, free]):
                assert np.allclose(stepped[position], expected, rtol=1e-13, atol=1e-3)

    def test_a_zero_delay_takes_no_free_step(self, liouville_system, step_log):
        """tau=0 is legal and goes from the first selection straight into the second pulse."""
        parameters = liouville_parameters(tau=0)
        operands = liouville_operands()
        got = echo_sweep(liouville_system, parameters, *operands)
        assert relative_gap(got, reference_liouville_echo(operands, parameters, 4)) < 1e-9
        assert [time_step for _, time_step in step_log[:6]] == [3.3 * DT, 3.3 * DT, DT, DT, DT, DT]
        assert len(step_log) == 3 * 6

    def test_a_long_delay_is_cut_into_equal_parts(self, liouville_system, step_log, monkeypatch):
        """ceil(norm*tau/2e4) parts, each of tau over that count."""
        parameters = liouville_parameters()
        monkeypatch.setattr(module, 'cheap_norm', lambda generator: 2.5 * 2e4 / parameters['tau'])
        operands = liouville_operands()
        got = echo_sweep(liouville_system, parameters, *operands)
        per_offset = [time_step for _, time_step in step_log[:9]]
        assert per_offset == [3.3 * DT] + [2.2 * DT / 3] * 3 + [3.3 * DT] + [DT] * 4
        assert relative_gap(got, reference_liouville_echo(operands, parameters, 4)) < 1e-9

    def test_a_short_delay_is_one_part(self, liouville_system, step_log, monkeypatch):
        """A product below one still takes one step, and exactly one takes one."""
        for norm_times_tau in (0.0, 0.3 * 2e4, 1.0 * 2e4):
            step_log.clear()
            parameters = liouville_parameters()
            monkeypatch.setattr(module, 'cheap_norm', lambda generator, value=norm_times_tau: value / parameters['tau'])
            echo_sweep(liouville_system, parameters, *liouville_operands())
            assert [time_step for _, time_step in step_log[:3]] == [3.3 * DT, 2.2 * DT, 3.3 * DT]

    @pytest.mark.parametrize(
        ('enable', 'polyadic', 'expected'),
        [([], False, 'cheap'), ([], True, 'cheap'), (['gpu'], False, 'inf'), (['gpu'], True, 'cheap')],
    )
    def test_the_delay_norm_follows_the_device_option_and_the_generator(
        self, liouville_system, monkeypatch, enable, polyadic, expected
    ):
        """The infinity-norm only for a matrix under the GPU option; the cheapest norm otherwise."""
        used: list = []
        real_cheap, real_inf = module.cheap_norm, module._norm_inf
        monkeypatch.setattr(module, 'cheap_norm', tapped(used, lambda generator: 'cheap', real_cheap))
        monkeypatch.setattr(module, '_norm_inf', tapped(used, lambda generator: 'inf', real_inf))
        generator, relaxation, kinetics = liouville_operands()
        if polyadic:
            generator = polyadic_generator()
        echo_sweep(with_enable(liouville_system, enable), liouville_parameters(), generator, relaxation, kinetics)
        assert used == [expected] * 3

    @pytest.mark.parametrize('form', [np.asarray, sps.csc_matrix])
    def test_the_infinity_norm_is_the_largest_row_sum(self, form):
        matrix = form(np.array([[1.0, -2.0], [3.0j, 0.5]]))
        assert module._norm_inf(matrix) == 3.5

    def test_a_polyadic_generator_gives_the_explicit_answer(self, liouville_system):
        """An implicit FFT rotor derivative inside the generator, never opened."""
        parameters = liouville_parameters()
        generator, relaxation, kinetics = liouville_operands()
        explicit = echo_sweep(liouville_system, parameters, generator, relaxation, kinetics)
        implicit = echo_sweep(liouville_system, parameters, polyadic_generator(), relaxation, kinetics)
        reference = reference_liouville_echo([generator, relaxation, kinetics], parameters, 4)
        assert np.linalg.norm(implicit - explicit) < 1e-10 * np.linalg.norm(explicit)
        assert relative_gap(implicit, reference) < 1e-9

    def test_the_gpu_option_on_the_host_gives_the_same_answer(self, liouville_system):
        """With no device behind the option, the detection state and the accumulator stay where they are."""
        parameters = liouville_parameters()
        operands = liouville_operands()
        plain = echo_sweep(liouville_system, parameters, *operands)
        optioned = echo_sweep(with_enable(liouville_system, ['gpu']), parameters, *operands)
        assert isinstance(optioned, np.ndarray)
        assert relative_gap(optioned, plain) < 1e-12

    @pytest.mark.parametrize(
        ('enable', 'uploads'), [([], 0), (['polyadic'], 0), (['gpu'], 2), (['gpu', 'polyadic'], 2)]
    )
    def test_the_gpu_option_sends_the_detection_state_and_the_accumulator_to_the_device(
        self, liouville_system, monkeypatch, enable, uploads
    ):
        """Both go once, before the carrier loop, and only under the option."""
        sent: list = []
        monkeypatch.setattr(module, 'to_gpu', tapped(sent, lambda value: (value, value.copy()), lambda value: value))
        parameters = liouville_parameters()
        echo_sweep(with_enable(liouville_system, enable), parameters, *liouville_operands())
        assert len(sent) == uploads
        if uploads:
            assert sent[0][0] is parameters['coil']
            assert sent[1][1].shape == (3,) and sent[1][1].dtype == np.complex128 and not np.any(sent[1][1])

    def test_a_device_answer_is_gathered(self, liouville_system, monkeypatch):
        """An accumulator that lives on the device comes back to the host once, at the end, already scaled."""
        gathered: list = []
        monkeypatch.setattr(module, 'is_gpu', lambda value: isinstance(value, np.ndarray) and value.shape == (3,))
        monkeypatch.setattr(module, 'to_cpu', tapped(gathered, lambda value: value.copy(), lambda value: value))
        operands = liouville_operands()
        got = echo_sweep(liouville_system, liouville_parameters(), *operands)
        assert len(gathered) == 1
        assert np.array_equal(gathered[0], got)

    def test_operand_forms_agree(self, liouville_system):
        """Dense or sparse generators; flat, column or sparse column states."""
        parameters = liouville_parameters()
        expected = echo_sweep(liouville_system, parameters, *liouville_operands())
        dense_generators = echo_sweep(liouville_system, parameters, *liouville_operands(sparse=False))
        assert relative_gap(dense_generators, expected) < 1e-12
        for form in (lambda v: v.reshape(-1, 1), lambda v: sps.csc_matrix(v.reshape(-1, 1))):
            changed = liouville_parameters(rho0=form(parameters['rho0']), coil=form(parameters['coil']))
            assert relative_gap(echo_sweep(liouville_system, changed, *liouville_operands()), expected) < 1e-12

    def test_integer_valued_floats_are_accepted(self, liouville_system):
        operands = liouville_operands()
        as_ints = echo_sweep(liouville_system, liouville_parameters(), *operands)
        as_floats = echo_sweep(liouville_system, liouville_parameters(spc_dim=3.0, npoints=3.0), *operands)
        assert np.array_equal(as_ints, as_floats)

    def test_the_rate_and_the_phase_count_are_not_read(self, liouville_system):
        """The context has put the rotor into the generator; neither Hilbert-only field is looked at."""
        operands = liouville_operands()
        expected = echo_sweep(liouville_system, liouville_parameters(), *operands)
        got = echo_sweep(liouville_system, liouville_parameters(rate='fast', nphases=-7), *operands)
        assert np.array_equal(got, expected)

    def test_the_callers_operands_are_left_alone(self, liouville_system):
        parameters = liouville_parameters()
        generator, relaxation, kinetics = liouville_operands()
        frozen = (parameters['rho0'].copy(), parameters['coil'].copy(), generator.copy(), relaxation.copy())
        keys = set(parameters)
        echo_sweep(liouville_system, parameters, generator, relaxation, kinetics)
        assert set(parameters) == keys
        assert np.array_equal(parameters['rho0'], frozen[0])
        assert np.array_equal(parameters['coil'], frozen[1])
        assert (generator != frozen[2]).nnz == 0
        assert (relaxation != frozen[3]).nnz == 0


def _generator_kind(spin_system, parameters, H, R, K):
    """A stand-in sequence that reports what the context handed over: [is a polyadic, is a matrix]."""
    return np.array([float(isinstance(H, Polyadic)), float(sps.issparse(H) or isinstance(H, np.ndarray))])


def _p1_system(formalism):
    """The P1 centre of the example, in the formalism asked for."""
    sys, inter = diamond_p1({'orientation': '111', 'nitrogen': '14N'})
    sys['magnet'] = 6.9156
    sys['output'] = 'hush'
    return basis(create(sys, inter), {'formalism': formalism, 'approximation': 'none'})


def _p1_parameters(spin_system, **changes):
    """Whole-step timings, so that the Hilbert space branch runs the same sequence."""
    parameters = {
        'rate': 0,
        'axis': [1, 1, 1],
        'max_rank': 0,
        'grid': 'single_crystal',
        'spins': ['E'],
        'pulse_dur': 40e-9,
        'pulse_frq': 4e6,
        'tau': 30e-9,
        'echo_win': 40e-9,
        'timestep': 10e-9,
        'sweep': 2e6,
        'npoints': 5,
        'verbose': 0,
        'serial': True,
        'rho0': state(spin_system, 'Lz', 'E'),
        'coil': state(spin_system, 'L+', 'E'),
    }
    parameters.update(changes)
    return parameters


class TestTheLiouvilleHandOff:
    """singlerot's Liouville space branch hands over the Fokker-Planck generator, and the two branches agree."""

    @pytest.mark.parametrize('tau', [30e-9, 0])
    def test_static_hilbert_and_liouville_echoes_agree_on_the_p1_centre(self, tau):
        """At rank zero and rate zero the two formalisms describe one evolution."""
        hilbert_system = _p1_system('zeeman-hilb')
        liouville = _p1_system('zeeman-liouv')
        hilbert = singlerot(
            hilbert_system, module.echo_sweep, _p1_parameters(hilbert_system, tau=tau, nphases=1), 'esr'
        )
        fokker_planck = singlerot(liouville, module.echo_sweep, _p1_parameters(liouville, tau=tau), 'esr')
        assert fokker_planck.shape == (5,)
        assert np.linalg.norm(fokker_planck - hilbert) < 1e-9 * np.linalg.norm(hilbert)

    def test_the_spherical_tensor_basis_carries_the_same_echo(self):
        """Its states are the zeeman-liouv ones in a basis normalised to the Hilbert space dimension, six here."""
        zeeman = _p1_system('zeeman-liouv')
        sphten = _p1_system('sphten-liouv')
        zeeman_echo = singlerot(zeeman, module.echo_sweep, _p1_parameters(zeeman), 'esr')
        sphten_echo = singlerot(sphten, module.echo_sweep, _p1_parameters(sphten), 'esr')
        assert np.linalg.norm(6 * sphten_echo - zeeman_echo) < 1e-9 * np.linalg.norm(zeeman_echo)

    def test_spinning_changes_a_powder_echo_and_the_implicit_derivative_does_not(self):
        """A small powder with rotor evolution: finite, nonzero, rate dependent, and the same on both routes."""
        liouville = _p1_system('zeeman-liouv')
        changes = {'max_rank': 2, 'grid': 'leb_1ang_rank_3'}
        static = singlerot(liouville, module.echo_sweep, _p1_parameters(liouville, **changes), 'esr')
        spinning = singlerot(liouville, module.echo_sweep, _p1_parameters(liouville, rate=37e3, **changes), 'esr')
        implicit = singlerot(
            with_enable(liouville, ['polyadic']),
            module.echo_sweep,
            _p1_parameters(liouville, rate=37e3, **changes),
            'esr',
        )
        assert np.all(np.isfinite(static)) and np.all(np.isfinite(spinning))
        assert np.any(np.abs(static) > 0) and np.any(np.abs(spinning) > 0)
        assert np.linalg.norm(spinning - static) > 1e-6 * np.linalg.norm(static)
        assert np.linalg.norm(implicit - spinning) < 1e-10 * np.linalg.norm(spinning)

    def test_singlerot_hands_over_a_polyadic_when_the_option_is_on(self):
        """The implicit route really reaches the sequence as a polyadic, and the explicit one as a matrix."""
        liouville = _p1_system('zeeman-liouv')
        parameters = _p1_parameters(liouville, max_rank=1, rate=37e3)
        explicit = singlerot(liouville, _generator_kind, dict(parameters), 'esr')
        implicit = singlerot(with_enable(liouville, ['polyadic']), _generator_kind, dict(parameters), 'esr')
        assert np.array_equal(explicit, [0.0, 1.0])
        assert np.array_equal(implicit, [1.0, 0.0])


# What echo_sweep.m returned through singlerot.m, MATLAB R2025b, for _p1_system and _p1_parameters, by formalism and tau
# fmt: off
MATLAB_P1_ECHOES = {
    ('zeeman-hilb', 30e-9): np.array([
        -6.3235625238762894e-10 + 2.9319199000634553e-10j, -7.3116005557311294e-10 + 2.8448139831997313e-10j,
        -8.3677583868253419e-10 + 2.6606243812810177e-10j, -9.4825956036340639e-10 + 2.3659922750946441e-10j,
        -1.0644215045868683e-09 + 1.9483697981195037e-10j,
    ]),
    ('zeeman-liouv', 30e-9): np.array([
        -6.3235625238762801e-10 + 2.9319199000634579e-10j, -7.3116005557311211e-10 + 2.844813983199722e-10j,
        -8.3677583868253554e-10 + 2.6606243812810239e-10j, -9.4825956036340412e-10 + 2.3659922750946342e-10j,
        -1.0644215045868677e-09 + 1.9483697981195086e-10j,
    ]),
    ('sphten-liouv', 30e-9): np.array([
        -1.0539270873127154e-10 + 4.8865331667724173e-11j, -1.2186000926218532e-10 + 4.7413566386662208e-11j,
        -1.3946263978042253e-10 + 4.4343739688016876e-11j, -1.5804326006056753e-10 + 3.9433204584910767e-11j,
        -1.7740358409781122e-10 + 3.2472829968658421e-11j,
    ]),
    ('zeeman-hilb', 0): np.array([
        2.1107833978279145e-10 - 6.6737462338043068e-10j, 2.2794230341160803e-10 - 7.536624676697312e-10j,
        2.4443827186472921e-10 - 8.4614241828879768e-10j, 2.603421337795023e-10 - 9.4463787552768757e-10j,
        2.7542798583808101e-10 - 1.0488934221381688e-09j,
    ]),
    ('zeeman-liouv', 0): np.array([
        2.1107833978279093e-10 - 6.6737462338042882e-10j, 2.2794230341160831e-10 - 7.5366246766972975e-10j,
        2.4443827186472994e-10 - 8.4614241828879974e-10j, 2.6034213377950188e-10 - 9.4463787552768633e-10j,
        2.7542798583807992e-10 - 1.0488934221381701e-09j,
    ]),
    ('sphten-liouv', 0): np.array([
        3.5179723297131913e-11 - 1.1122910389673842e-10j, 3.7990383901934803e-11 - 1.2561041127828838e-10j,
        4.0739711977454929e-11 - 1.4102373638146611e-10j, 4.3390355629916948e-11 - 1.5743964592128119e-10j,
        4.5904664306347001e-11 - 1.7481557035636183e-10j,
    ]),
}
# fmt: on


class TestTheStaticEchoesAreMatlabs:
    """The P1 centre at rank zero and rate zero through singlerot(), in each formalism, with and without the delay.

    Against MATLAB R2025b the port's echoes differ by 1.1e-12 to 1.3e-12 of their largest element, so the tolerance is
    1e-11 of it.
    """

    @pytest.mark.parametrize('tau', [30e-9, 0])
    @pytest.mark.parametrize('formalism', ['zeeman-hilb', 'zeeman-liouv', 'sphten-liouv'])
    def test_the_echo_is_matlabs(self, formalism, tau):
        # The Hilbert space branch takes one rotor phase, as the probe that ran the .m gave it
        spin_system = _p1_system(formalism)
        changes = {'tau': tau, 'nphases': 1} if formalism == 'zeeman-hilb' else {'tau': tau}
        echo = singlerot(spin_system, module.echo_sweep, _p1_parameters(spin_system, **changes), 'esr')

        # The whole echo against MATLAB's, relative to its largest element
        expected = MATLAB_P1_ECHOES[(formalism, tau)]
        assert echo.shape == expected.shape
        assert np.max(np.abs(echo - expected)) < 1e-11 * np.max(np.abs(expected))


LIOUVILLE_REQUIRED = [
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

MATRICES_MESSAGE = 'H, R, and K must be finite, square, equal-sized matrices.'

LIOUVILLE_GRUMBLE_CASES = [
    *[
        ('spc_dim', value, 'parameters.spc_dim must be a positive real integer.')
        for value in (0, -3, 2.5, True, np.inf, np.nan, 3 + 0j, '3', np.array([3]), sps.csc_matrix([[3.0]]))
    ],
    *[
        ('spins', value, 'parameters.spins must contain one pulsed isotope.')
        for value in ('E', ('E',), ['E', '1H'], [], [5], [''])
    ],
    ('spc_dim', 5, 'Liouvillian dimension must be divisible by parameters.spc_dim.'),
    *[
        (name, value, f'parameters.{name} must be a finite rotor-augmented state.')
        for name in ('rho0', 'coil')
        for value in (
            'Lz',
            5.0,
            np.ones((1, LIOUV_SPC * LIOUV_SPN)),
            np.ones((LIOUV_SPC * LIOUV_SPN, 2)),
            np.ones(LIOUV_SPC * LIOUV_SPN - 1),
            np.ones((LIOUV_SPN, 1)),
            np.full(LIOUV_SPC * LIOUV_SPN, np.nan),
            sps.csc_matrix(np.full((LIOUV_SPC * LIOUV_SPN, 1), np.inf)),
            np.ones(LIOUV_SPC * LIOUV_SPN, dtype=bool),
        )
    ],
    *[
        (name, value, f'parameters.{name} must be a finite positive real scalar.')
        for name in ('pulse_dur', 'pulse_frq', 'echo_win', 'timestep', 'sweep')
        for value in (0.0, -1.0, np.inf, np.nan, 1e-8j, True, '1', np.array([1e-8]))
    ],
    *[
        ('tau', value, 'parameters.tau must be a finite non-negative real scalar.')
        for value in (-DT, np.inf, np.nan, 1j * DT, True, np.array([DT]))
    ],
    *[
        ('npoints', value, 'parameters.npoints must be a real integer greater than 2.')
        for value in (2, 1, 3.5, True, 3 + 0j, np.inf, '3', np.array([3]))
    ],
    ('echo_win', 0.4 * DT, 'parameters.echo_win must contain at least one time sample.'),
]


class TestTheLiouvilleGrumble:
    """The Liouville space checks of echo_sweep.m: which inputs are refused, with what, in what order."""

    @pytest.mark.parametrize(('key', 'value', 'message'), LIOUVILLE_GRUMBLE_CASES)
    def test_parameter_clauses(self, liouville_system, key, value, message):
        parameters = liouville_parameters()
        parameters[key] = value
        with pytest.raises(ValueError) as caught:
            echo_sweep(liouville_system, parameters, *liouville_operands())
        assert str(caught.value) == message

    @pytest.mark.parametrize('name', LIOUVILLE_REQUIRED)
    def test_every_required_field(self, liouville_system, name):
        parameters = liouville_parameters()
        del parameters[name]
        with pytest.raises(ValueError) as caught:
            echo_sweep(liouville_system, parameters, *liouville_operands())
        assert str(caught.value) == f'parameters.{name} is required for echo_sweep.'

    def test_the_first_missing_field_in_the_order_of_the_m_is_reported(self, liouville_system):
        parameters = liouville_parameters()
        for name in reversed(LIOUVILLE_REQUIRED):
            del parameters[name]
            with pytest.raises(ValueError) as caught:
                echo_sweep(liouville_system, parameters, *liouville_operands())
            assert str(caught.value) == f'parameters.{name} is required for echo_sweep.'

    @pytest.mark.parametrize('formalism', ['zeeman-liouv', 'sphten-liouv'])
    def test_both_liouville_formalisms_take_the_liouville_checks(self, liouville_system, formalism):
        """A rotor stack, which the Hilbert space checks would accept, is not a generator here."""
        system = {**liouville_system, 'bas': {**liouville_system['bas'], 'formalism': formalism}}
        with pytest.raises(ValueError) as caught:
            echo_sweep(system, base_parameters(), make_stack(), None, None)
        assert str(caught.value) == MATRICES_MESSAGE

    @pytest.mark.parametrize(
        'spoil',
        [
            lambda g, r, k: (g, None, k),
            lambda g, r, k: (g, r, None),
            lambda g, r, k: ([g], r, k),
            lambda g, r, k: (g, 'R', k),
            lambda g, r, k: (g.toarray().astype(bool), r, k),
            lambda g, r, k: (g, r.toarray().astype(bool), k),
            lambda g, r, k: (g, r, k.toarray().astype(bool)),
            lambda g, r, k: (g.toarray()[0], r, k),
            lambda g, r, k: (g[:, :-1], r[:, :-1], k[:, :-1]),
            lambda g, r, k: (g, r[:-1, :-1], k),
            lambda g, r, k: (g, r, k[:-1, :-1]),
            lambda g, r, k: (np.nan * g, r, k),
            lambda g, r, k: (g, r + np.inf * sps.eye(g.shape[0], format='csc'), k),
            lambda g, r, k: (g, r, np.full(k.shape, np.nan)),
            lambda g, r, k: (5.0, 5.0, 5.0),
        ],
    )
    def test_the_three_matrices(self, liouville_system, spoil):
        """Checked before any parameter is looked at."""
        with pytest.raises(ValueError) as caught:
            echo_sweep(liouville_system, {}, *spoil(*liouville_operands()))
        assert str(caught.value) == MATRICES_MESSAGE

    def test_a_polyadic_with_a_non_finite_core_is_refused(self, liouville_system):
        generator, relaxation, kinetics = liouville_operands()
        broken = Polyadic([[sps.csc_matrix(np.diag([1.0, np.nan, 1.0])), Opium(LIOUV_SPN, 1)]])
        with pytest.raises(ValueError) as caught:
            echo_sweep(liouville_system, liouville_parameters(), broken, relaxation, kinetics)
        assert str(caught.value) == MATRICES_MESSAGE

    def test_the_legal_edges(self, liouville_system):
        """tau zero, half a time step of window (one sample), three offsets, a one-point rotor grid."""
        operands = liouville_operands()
        assert echo_sweep(liouville_system, liouville_parameters(tau=0), *operands).shape == (3,)
        assert echo_sweep(liouville_system, liouville_parameters(echo_win=0.5 * DT), *operands).shape == (3,)
        one_point = [sps.csc_matrix(matrix[:LIOUV_SPN, :LIOUV_SPN]) for matrix in operands]
        parameters = liouville_parameters(spc_dim=1, rho0=stretch(EZ), coil=stretch(EP))
        assert echo_sweep(liouville_system, parameters, *one_point).shape == (3,)

    def test_every_clause_in_the_order_of_the_m(self, liouville_system):
        """Break every clause at once, then repair them one at a time in the .m's order."""
        generator, relaxation, kinetics = liouville_operands()
        good = liouville_parameters()
        state = {'H': generator[:, :-1], 'parameters': {}}

        def setp(**changes):
            return lambda st: st['parameters'].update(changes)

        stages = [(MATRICES_MESSAGE, lambda st: st.update(H=generator))]
        broken = {
            'spc_dim': 0,
            'spins': 'E',
            'rho0': np.ones(3),
            'coil': np.ones(3),
            'pulse_dur': 0.0,
            'pulse_frq': -1.0,
            'tau': -1.0,
            'echo_win': np.inf,
            'timestep': np.nan,
            'sweep': 0.0,
            'npoints': 2,
        }
        for name in LIOUVILLE_REQUIRED:
            stages.append((f'parameters.{name} is required for echo_sweep.', setp(**{name: broken[name]})))
        stages += [
            ('parameters.spc_dim must be a positive real integer.', setp(spc_dim=5)),
            ('parameters.spins must contain one pulsed isotope.', setp(spins=['E'])),
            ('Liouvillian dimension must be divisible by parameters.spc_dim.', setp(spc_dim=LIOUV_SPC)),
            ('parameters.rho0 must be a finite rotor-augmented state.', setp(rho0=good['rho0'])),
            ('parameters.coil must be a finite rotor-augmented state.', setp(coil=good['coil'])),
            ('parameters.pulse_dur must be a finite positive real scalar.', setp(pulse_dur=good['pulse_dur'])),
            ('parameters.pulse_frq must be a finite positive real scalar.', setp(pulse_frq=good['pulse_frq'])),
            ('parameters.echo_win must be a finite positive real scalar.', setp(echo_win=0.4 * DT)),
            ('parameters.timestep must be a finite positive real scalar.', setp(timestep=DT)),
            ('parameters.sweep must be a finite positive real scalar.', setp(sweep=good['sweep'])),
            ('parameters.tau must be a finite non-negative real scalar.', setp(tau=good['tau'])),
            ('parameters.npoints must be a real integer greater than 2.', setp(npoints=3)),
            ('parameters.echo_win must contain at least one time sample.', setp(echo_win=good['echo_win'])),
        ]
        assert len(stages) == 25
        for message, repair in stages:
            with pytest.raises(ValueError) as caught:
                echo_sweep(liouville_system, state['parameters'], state['H'], relaxation, kinetics)
            assert str(caught.value) == message
            repair(state)
        assert echo_sweep(liouville_system, state['parameters'], state['H'], relaxation, kinetics).shape == (3,)
