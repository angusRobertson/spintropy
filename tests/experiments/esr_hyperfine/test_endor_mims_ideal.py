"""Serial-vs-parallel equivalence for experiments/esr_hyperfine/endor_mims_ideal.py.

`endor_mims_ideal.m` runs a bare `parfor n=1:numel(parameters.n_frq)`, one item
per radiofrequency point of the ENDOR spectrum, and `_endor_mims_ideal_algorithm`
is the single body that `parfor()` runs on both the serial and the parallel path.
The requirement this file discharges is numeric parity between the two.

What is pinned here:

- **The two paths give identical numbers.** The same body object runs in this
  process (`serial=True`) and across a fork pool (`serial=False`); the results are
  compared exactly, element by element, not to a tolerance.
- **Item order is column order.** The call site does `rho[:, n] =
  blasted_columns[n]`, so the n-th result must be the n-th column of the state
  stack. A silent reordering would put every ENDOR intensity at the wrong
  radiofrequency without changing any magnitude, which is the one failure mode
  a spectrum-shaped output hides well.
- **The `.m`'s argument mapping.** The `.m`'s loop body calls
  `shaped_pulse_af` twice with the amplitude at 1 and then at 0, at
  `parameters.n_frq(n)`, for `parameters.n_dur`, at phase 0, at rank
  `parameters.n_rnk`, by `'expm'`. The stand-in records what it was handed.
- **Nothing writes through an operand.** `spin_system`, `parameters`, `L`,
  `Nx` and `Ny` ride the broadcast tuple, and each radiofrequency's column of
  `rho` and its frequency travel as its item. The parallel path hands the body
  a copy and the serial path hands it the live object, the column as a view of
  the stack, so a write through either would make `endor_mims_ideal()`
  path-dependent. Checked on both paths. It matters most at this site, where
  each answer goes into `rho[:, n]`: a body that wrote it there itself would
  write through its item into the caller's stack.
- **Each radiofrequency's slices are its item.** The `.m` indexes `rho(:,n)` by
  the loop variable alone, so a worker is sent its own column. The loop of
  `endor_mims_ideal()` is recorded: an item is one column and one frequency,
  the broadcast holds no state, and what every worker is sent grows only by the
  frequency list inside `parameters` when radiofrequencies are added.
- **The whole sequence, end to end.** One orientation of a two-spin ENDOR
  problem is run through the real `endor_mims_ideal()` twice, once with
  `SPINTROPY_SERIAL=1` and once without, with no monkeypatching at all. The
  two spectra are bit-identical.

There is **no reduction** at this site -- the `.m`'s loop body writes a sliced
output, `rho(:,n)=...` -- so no reduction or `initial` assertion applies here.

The expensive inner call is `shaped_pulse_af`, which builds a Fokker-Planck
propagator of dimension `(2*n_rnk+1)*dim` and exponentiates it twice per item.
Every test but the end-to-end one replaces it, on the module attribute the body
looks up, with a cheap deterministic stand-in; `fork` inherits the patch, so it
applies inside the workers too. The operands are sparse, which keeps every
multiplication in scipy's single-threaded kernels, so the comparison cannot be
perturbed by a BLAS thread count that differs between the client and a forked
worker.

Coverage: PARTIAL -- the parallelisation of `endor_mims_ideal()` and
the argument mapping of its loop, not the ENDOR physics. That is exercised by
the corpus example `esr_sol_pulsed/endor_mims_bdpa.py`.
"""

from __future__ import annotations


import copy
import pickle

import numpy as np
import pytest
from conftest import needs_a_pool as _needs_a_pool, worker_cannot_see_a_patch
import scipy.linalg as sla
import scipy.sparse as sps

from _device_standin import DeviceArray, install_cupy_backend, install_device_backend, to_host
from spintropy import parfor, poolsize
from spintropy.experiments.esr_hyperfine import endor_mims_ideal as endor_module
from spintropy.kernel.utilities import parallel

# The loop body under test, and the public function that calls it
_endor_mims_ideal_algorithm = endor_module._endor_mims_ideal_algorithm
endor_mims_ideal = endor_module.endor_mims_ideal

# The parallel path needs a real pool: under `taskset -c 0`, or with SPINTROPY_SERIAL
# exported, parfor() falls back to the serial path. conftest.py owns the one definition of
# whether parfor() can reach its parallel path here, so it is imported, not restated
needs_a_pool = _needs_a_pool

# Every (frq, amp, dur, phi, rank, method) the stand-in was handed, in call order
_CALLS: list = []


def _fake_shaped_pulse_af(
    spin_system, L0, Lx, Ly, rho, rf_frq_list, rf_amp_list, rf_dur_list, rf_phi, max_rank, method
):
    """Physics-light stand-in for shaped_pulse_af(), returning its (rho, traj, P) triple.

    Cheap, deterministic and sensitive to every argument the loop body varies:
    the amplitude enters through the generator, and the frequency through a
    term that the amplitude scales, so the background subtraction in the
    `.m`'s loop body cannot cancel it. If the body ever handed item n the
    wrong column or the wrong frequency, the answer would move.
    """

    # Record what the .m's argument list actually delivered
    _CALLS.append((float(rf_frq_list), float(rf_amp_list), float(rf_dur_list), float(rf_phi), max_rank, method))

    # A generator that only exists when the radiofrequency is on
    gen = L0 + rf_amp_list * (Lx + 1j * Ly)

    # One sparse matvec, plus an amplitude-scaled frequency term
    out = np.asarray(gen @ rho) + (rf_amp_list * rf_dur_list * rf_frq_list) * np.asarray(rho)

    return out, None, None


@pytest.fixture
def stand_in_pulse(monkeypatch):
    """Swap the Fokker-Planck shaped pulse for the stand-in, here and in every fork child."""
    _CALLS.clear()
    monkeypatch.setattr(endor_module, 'shaped_pulse_af', _fake_shaped_pulse_af)
    return _CALLS


def _operands(n_freqs: int = 5, dim: int = 6, distinct: bool = False):
    """Build the seven operands of the `.m`'s `parfor` loop at toy size.

    `rho` is the state stack that the `.m` krons up -- one identical column per
    radiofrequency -- `L` the Liouvillian `H+1i*R+1i*K`, `Nx`/`Ny` the
    gamma-weighted nuclear pulse operators, and `n_frq` the raveled
    `parameters.n_frq`. With `distinct`, column n of the stack is scaled by a
    factor of its own, so that an answer shows which column it was computed from.
    """
    rng = np.random.default_rng(20260728)

    # Liouvillian and nuclear pulse operators, scaled to keep the arithmetic O(1)
    L = sps.csc_matrix((rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))) / dim)
    Nx = sps.csc_matrix(rng.standard_normal((dim, dim)) / dim)
    Ny = sps.csc_matrix(rng.standard_normal((dim, dim)) / dim)

    # The radiofrequency array, over the proton ENDOR window at 3.35 Tesla
    n_frq = np.linspace(138e6, 148e6, n_freqs)

    # One state column, replicated across radiofrequencies as the .m's kron does
    column = rng.standard_normal((dim, 1)) + 1j * rng.standard_normal((dim, 1))
    rho = np.hstack([column] * n_freqs) if n_freqs > 0 else np.zeros((dim, 0), dtype=complex)
    if distinct:
        rho = rho * (np.arange(1, n_freqs + 1) + 0.5j)

    # Only n_dur and n_rnk are read inside the loop body
    spin_system = {'bas': {'formalism': 'sphten-liouv'}}
    parameters = {'n_dur': 50e-6, 'n_rnk': 2, 'n_frq': n_frq}

    return rho, spin_system, parameters, L, Nx, Ny, n_frq


def _loop_arguments(rho, spin_system, parameters, L, Nx, Ny, n_frq):
    """The items and the broadcast of the loop: one column of the stack and one frequency each, and the rest."""
    items = list(zip([rho[:, n] for n in range(len(n_frq))], n_frq, strict=True))
    return items, (spin_system, parameters, L, Nx, Ny)


def _reference_columns(rho, spin_system, parameters, L, Nx, Ny, n_frq):
    """Independent transliteration of the `.m`'s `parfor` loop, written without parfor.

    Deliberately not routed through `_endor_mims_ideal_algorithm`: this is the
    thing the body is being checked against.
    """
    columns = []
    for n in range(len(n_frq)):
        col = np.asarray(rho[:, n]).reshape(-1, 1)
        rho_on, _, _ = _fake_shaped_pulse_af(
            spin_system, L, Nx, Ny, col, n_frq[n], 1, parameters['n_dur'], 0, parameters['n_rnk'], 'expm'
        )
        rho_off, _, _ = _fake_shaped_pulse_af(
            spin_system, L, Nx, Ny, col, n_frq[n], 0, parameters['n_dur'], 0, parameters['n_rnk'], 'expm'
        )
        columns.append(np.asarray(rho_on - rho_off).ravel())
    return columns


def _snapshot(rho, spin_system, parameters, L, Nx, Ny, n_frq):
    """Copy every broadcast operand so it can be compared after the call."""
    return (
        rho.copy(),
        dict(spin_system),
        dict(parameters),
        L.toarray().copy(),
        Nx.toarray().copy(),
        Ny.toarray().copy(),
        n_frq.copy(),
    )


def _assert_unchanged(before, rho, spin_system, parameters, L, Nx, Ny, n_frq) -> None:
    """Assert that no broadcast operand was written through."""
    rho_b, ss_b, par_b, L_b, Nx_b, Ny_b, frq_b = before
    assert np.array_equal(rho_b, rho)
    assert spin_system == ss_b
    assert set(parameters) == set(par_b)
    assert parameters['n_dur'] == par_b['n_dur'] and parameters['n_rnk'] == par_b['n_rnk']
    assert np.array_equal(parameters['n_frq'], par_b['n_frq'])
    assert np.array_equal(L_b, L.toarray())
    assert np.array_equal(Nx_b, Nx.toarray())
    assert np.array_equal(Ny_b, Ny.toarray())
    assert np.array_equal(frq_b, n_frq)


class TestTheTwoPathsAgree:
    """The same body object, run either way, gives the same numbers."""

    def test_serial_path_matches_the_hand_rolled_loop(self, stand_in_pulse):
        operands = _operands()
        items, broadcast = _loop_arguments(*operands)
        results = parfor(_endor_mims_ideal_algorithm, items, broadcast, serial=True)
        expected = _reference_columns(*operands)
        assert len(results) == len(expected) == 5
        for n in range(5):
            assert np.array_equal(results[n], expected[n])

    @worker_cannot_see_a_patch
    @needs_a_pool
    def test_parallel_path_is_identical_to_the_serial_path(self, stand_in_pulse):
        operands = _operands()
        items, broadcast = _loop_arguments(*operands)

        # Assert the parallel branch is really taken, so this cannot pass serially
        assert min(poolsize(), len(operands[6])) > 1
        assert not parallel.is_serial()
        serial = parfor(_endor_mims_ideal_algorithm, items, broadcast, serial=True)
        concurrent = parfor(_endor_mims_ideal_algorithm, items, broadcast, serial=False)

        assert len(serial) == len(concurrent) == 5
        for n in range(5):
            assert np.array_equal(serial[n], concurrent[n])

    @worker_cannot_see_a_patch
    @needs_a_pool
    def test_item_order_is_the_column_order_of_the_state_stack(self, stand_in_pulse):
        """endor_mims_ideal.py assembles rho[:, n] = blasted_columns[n]; result n must be column n."""
        operands = _operands()
        rho = operands[0]
        items, broadcast = _loop_arguments(*operands)
        results = parfor(_endor_mims_ideal_algorithm, items, broadcast, serial=False)
        expected = _reference_columns(*operands)

        # Reproduce the collection step of the call site on a copy of the stack
        assembled = rho.copy()
        for n in range(len(operands[6])):
            assembled[:, n] = results[n]
        for n in range(len(operands[6])):
            assert np.array_equal(assembled[:, n], expected[n])

    def test_the_frequency_is_what_separates_the_columns(self, stand_in_pulse):
        """Every column of the kron-up is identical, so only n_frq(n) can distinguish the answers."""
        operands = _operands()
        items, broadcast = _loop_arguments(*operands)
        results = parfor(_endor_mims_ideal_algorithm, items, broadcast, serial=True)
        for n in range(1, 5):
            assert not np.array_equal(results[n], results[0])

    def test_each_answer_comes_from_the_column_its_item_carries(self, stand_in_pulse):
        """With a different column for every radiofrequency, answer n is the blast of column n at frequency n."""
        operands = _operands(distinct=True)
        items, broadcast = _loop_arguments(*operands)
        results = parfor(_endor_mims_ideal_algorithm, items, broadcast, serial=True)
        expected = _reference_columns(*operands)
        for n in range(5):
            assert np.array_equal(results[n], expected[n])

        # One item alone, with no loop around it, and against the column of another radiofrequency
        alone = _endor_mims_ideal_algorithm((operands[0][:, 3].copy(), operands[6][3]), *broadcast)
        assert np.array_equal(alone, expected[3])
        assert not np.array_equal(alone, expected[2])


class TestTheBodyLeavesItsOperandsAlone:
    """No write-through of a broadcast entry or its item."""

    def test_broadcast_operands_survive_the_serial_path(self, stand_in_pulse):
        operands = _operands()
        before = _snapshot(*operands)
        items, broadcast = _loop_arguments(*operands)
        parfor(_endor_mims_ideal_algorithm, items, broadcast, serial=True)
        _assert_unchanged(before, *operands)

    @worker_cannot_see_a_patch
    @needs_a_pool
    def test_broadcast_operands_survive_the_parallel_path(self, stand_in_pulse):
        operands = _operands()
        before = _snapshot(*operands)
        items, broadcast = _loop_arguments(*operands)
        parfor(_endor_mims_ideal_algorithm, items, broadcast, serial=False)
        _assert_unchanged(before, *operands)

    def test_the_state_stack_is_not_written_back_from_inside_the_body(self, stand_in_pulse):
        """The body returns its column and writes nothing into rho[:, n] itself, whose view its item is."""
        operands = _operands()
        rho = operands[0]
        start = rho.copy()
        items, broadcast = _loop_arguments(*operands)
        assert np.shares_memory(items[3][0], rho)
        answer = _endor_mims_ideal_algorithm(items[3], *broadcast)
        assert np.array_equal(rho, start)
        assert not np.array_equal(answer, start[:, 3])


class TestTheBodyOutput:
    """One item is one radiofrequency, and it returns that frequency's state column."""

    def test_one_item_returns_a_complex_vector_of_the_state_dimension(self, stand_in_pulse):
        operands = _operands(dim=6)
        items, broadcast = _loop_arguments(*operands)
        column = _endor_mims_ideal_algorithm(items[2], *broadcast)
        assert isinstance(column, np.ndarray)
        assert column.shape == (6,)
        assert column.dtype == np.dtype(complex)

    def test_the_two_inner_calls_carry_the_matlab_argument_list(self, stand_in_pulse):
        """The .m's two shaped_pulse_af calls: amplitude 1 then 0, at n_frq(n), n_dur, phase 0, n_rnk, 'expm'."""
        operands = _operands()
        parameters, n_frq = operands[2], operands[6]
        items, broadcast = _loop_arguments(*operands)
        _endor_mims_ideal_algorithm(items[1], *broadcast)

        assert len(stand_in_pulse) == 2
        on_call, off_call = stand_in_pulse
        assert on_call[1] == 1.0
        assert off_call[1] == 0.0
        for call in (on_call, off_call):
            assert call[0] == n_frq[1]
            assert call[2] == parameters['n_dur']
            assert call[3] == 0.0
            assert call[4] == parameters['n_rnk']
            assert call[5] == 'expm'

    def test_an_empty_radiofrequency_range_collects_nothing(self, stand_in_pulse):
        """There is no reduction here, so the empty range needs no `initial`: it returns [].

        `endor_mims_ideal()` itself never reaches this state -- the `.m`'s
        kron-up is `np.hstack([rho] * 0)` in Python, which raises before the
        loop -- so this pins the loop's own contract only.
        """
        operands = _operands(n_freqs=0)
        items, broadcast = _loop_arguments(*operands)
        assert items == []
        assert parfor(_endor_mims_ideal_algorithm, items, broadcast) == []


@pytest.fixture(scope='module')
def toy_endor_problem():
    """One orientation of a two-spin Mims ENDOR problem, small enough to run in a test.

    Sixteen states, one proton, and the electron-proton hyperfine tensor of the
    corpus example `esr_sol_pulsed/endor_mims_bdpa.py` verbatim, at that
    example's own `tau` of 200 ns. H is the isotropic Hamiltonian plus one
    orientation of the rotational decomposition, exactly as `powder()` builds it.

    R and K are zero here, which the corpus example's are **not**: it builds a
    `t1_t2` superoperator from non-zero rates, and its `equilibrium='zero'`
    selects no thermalisation in `relaxation()`, not a zero relaxation
    superoperator. Dropping relaxation and kinetics is a simplification of
    this fixture, not a property of the example.
    """
    from spintropy import assume, basis, create, hamiltonian, orientation

    # Two spins, an electron and a proton with an anisotropic hyperfine coupling
    sys_ = {'isotopes': ['E', '1H'], 'magnet': 3.35}
    inter = {'coupling': {'matrix': [[None, None], [None, None]]}}
    inter['coupling']['matrix'][0][1] = np.diag([7.70e6, 5.30e6, 2.00e6])
    spin_system = basis(create(sys_, inter), {'formalism': 'sphten-liouv', 'approximation': 'none'})
    spin_system['sys']['output'] = 'hush'

    # One orientation of the ESR Hamiltonian, and empty relaxation and kinetics
    isotropic, rotational = hamiltonian(assume(spin_system, 'esr'), compute_aniso=True)
    H = isotropic + orientation(rotational, [0.3, 0.7, 1.1])
    zero = sps.csc_matrix((H.shape[0], H.shape[0]), dtype=complex)

    # A proton pi pulse over the nuclear pulse duration, and five frequencies
    gammas = np.asarray(spin_system['inter']['gammas'])
    parameters = {
        'spins': ['E'],
        'electrons': 0,
        'nuclei': [1],
        'tau': 200e-9,
        'n_dur': 50e-6,
        'rf_b1_field': -np.pi / (50e-6 * gammas[1]),
        'n_frq': np.linspace(138e6, 148e6, 5),
        'n_rnk': 1,
    }
    return spin_system, parameters, H, zero, zero


class TestTheWholeSequence:
    """endor_mims_ideal() end to end, with nothing monkeypatched."""

    @needs_a_pool
    def test_the_spectrum_is_identical_on_both_paths(self, toy_endor_problem, monkeypatch):
        spin_system, parameters, H, R, K = toy_endor_problem

        # SPINTROPY_SERIAL is read by is_serial() on every parfor() call
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        assert parallel.is_serial()
        serial = endor_mims_ideal(spin_system, parameters, H, R, K)

        # Same call again, with the pool available
        monkeypatch.delenv('SPINTROPY_SERIAL', raising=False)
        assert not parallel.is_serial()
        concurrent = endor_mims_ideal(spin_system, parameters, H, R, K)

        assert serial.shape == concurrent.shape == (5,)
        assert np.array_equal(serial, concurrent)

    def test_the_spectrum_is_not_vacuously_zero(self, toy_endor_problem):
        """A Mims blind spot, or a nuclear pulse that does nothing, would give exact zeros."""
        spin_system, parameters, H, R, K = toy_endor_problem
        spectrum = np.abs(endor_mims_ideal(spin_system, parameters, H, R, K))
        assert np.all(spectrum > 0.0)
        assert spectrum.max() > 10 * spectrum.min()


def _parfor_recorder(monkeypatch):
    """Record every parfor() call endor_mims_ideal() makes, and run the real loop.

    The items are kept twice: as they were handed over, and as a deep copy taken at the call, because the call site
    writes each answer into the stack once the loop has returned.
    """
    real_parfor = endor_module.parfor
    calls = []

    def recorder(body, items, broadcast=(), **options):
        items = list(items)
        calls.append(
            {'body': body, 'items': copy.deepcopy(items), 'handed': items, 'broadcast': broadcast, 'options': options}
        )
        return real_parfor(body, items, broadcast, **options)

    monkeypatch.setattr(endor_module, 'parfor', recorder)
    return calls


class TestEachRadiofrequencyIsAnItem:
    """`rho(:,n)` is indexed by the loop variable alone in the `.m`, so a worker is sent its own column of the stack.

    The broadcast goes to every worker of the pool and an item to the one worker that runs it, so the stack must
    travel column by column in the items and not whole in the broadcast.
    """

    def test_an_item_is_one_column_and_one_frequency_and_the_broadcast_holds_no_state(
        self, toy_endor_problem, monkeypatch
    ):
        from spintropy import operator, state

        spin_system, parameters, H, R, K = toy_endor_problem
        calls = _parfor_recorder(monkeypatch)
        spectrum = endor_mims_ideal(spin_system, parameters, H, R, K)
        assert spectrum.shape == (5,)

        # One loop over the body, with no option
        assert len(calls) == 1
        call = calls[0]
        assert call['body'] is _endor_mims_ideal_algorithm
        assert call['options'] == {}

        # The broadcast: the spin system, the parameters, the Liouvillian and the two nuclear pulse operators
        broadcast = call['broadcast']
        assert len(broadcast) == 5
        assert broadcast[0]['bas']['formalism'] == 'sphten-liouv'
        assert broadcast[1]['n_dur'] == parameters['n_dur'] and broadcast[1]['n_rnk'] == parameters['n_rnk']
        assert [np.shape(element) for element in broadcast[2:]] == [(16, 16)] * 3
        assert all(sps.issparse(element) for element in broadcast[3:])
        assert all(np.size(value) <= 5 for value in broadcast[1].values())

        # The state before the loop, from scipy's expm: a pi/2 pulse, the delay and a second pi/2 pulse
        pulse = sla.expm(-1j * (np.pi / 2) * operator(spin_system, 'Lx', 0).toarray())
        delay = sla.expm(-1j * parameters['tau'] * np.asarray(H + 1j * R + 1j * K))
        prepared = pulse @ delay @ pulse @ np.asarray(state(spin_system, 'Lz', 0).todense()).ravel()
        assert np.abs(prepared).max() > 0.1

        # The items: one per radiofrequency, each that state as a column of sixteen numbers, and its frequency
        assert len(call['items']) == 5
        for n, (column, frequency) in enumerate(call['items']):
            assert type(column) is np.ndarray and column.shape == (16,)
            np.testing.assert_allclose(column, prepared, rtol=0, atol=1e-12)
            assert frequency == parameters['n_frq'][n]

        # Each column handed over is a view of the one stack, five columns wide: the client makes no second copy
        stack = call['handed'][0][0].base
        assert stack.shape == (16, 5)
        assert all(column.base is stack for column, _ in call['handed'])
        assert all(np.shares_memory(column, stack[:, n]) for n, (column, _) in enumerate(call['handed']))

    def test_what_every_worker_is_sent_grows_only_by_the_frequency_list(self, toy_endor_problem, monkeypatch):
        """Pickled apart from the spin system, the broadcast at twelve radiofrequencies is the broadcast at three
        plus nine frequencies of eight bytes in the parameters, where nine columns of the state are 2304 bytes."""
        spin_system, parameters, H, R, K = toy_endor_problem
        calls = _parfor_recorder(monkeypatch)
        for count in (3, 12):
            endor_mims_ideal(spin_system, dict(parameters, n_frq=np.linspace(138e6, 148e6, count)), H, R, K)
        assert [len(call['items']) for call in calls] == [3, 12]
        small, large = (call['broadcast'] for call in calls)
        assert len(small) == len(large) == 5

        # The whole of the growth is the frequency list that the parameters hold
        assert len(pickle.dumps(large[1:])) - len(pickle.dumps(small[1:])) == 8 * 9

        # Without that list the two broadcasts pickle to the same number of bytes
        def without_the_frequencies(broadcast):
            lighter = {key: value for key, value in broadcast[1].items() if key != 'n_frq'}
            return (lighter, *broadcast[2:])

        assert len(pickle.dumps(without_the_frequencies(large))) == len(pickle.dumps(without_the_frequencies(small)))

        # An item pickles to one column and one frequency, whatever the number of radiofrequencies
        weights = [{len(pickle.dumps(item)) for item in call['handed']} for call in calls]
        assert weights[0] == weights[1] and len(weights[0]) == 1
        assert 16 * 16 < min(weights[0]) < 2 * 16 * 16


class TestASingleNucleus:
    """`for n=parameters.nuclei` takes a scalar, as a 1x1 row, and so does endor_mims_ideal()."""

    @pytest.mark.parametrize(
        'nucleus', [1, np.int64(1), np.asarray(1), 1.0, np.array([1])], ids=['int', 'numpy', '0-d', 'float', 'array']
    )
    def test_a_scalar_equals_the_one_element_list_exactly(self, toy_endor_problem, nucleus):
        spin_system, parameters, H, R, K = toy_endor_problem
        by_scalar = endor_mims_ideal(spin_system, dict(parameters, nuclei=nucleus), H, R, K)
        assert np.array_equal(by_scalar, endor_mims_ideal(spin_system, parameters, H, R, K))

    def test_it_gives_what_the_m_gives(self, toy_endor_problem):
        """endor_mims_ideal.m with nuclei=2, electrons=1 on this problem, in R2025b.

        The port's bits move with the BLAS thread count. With one or two threads the two sides differ by 3.7e-9 and
        1.2e-9 of the signal at the two frequencies, and at 3, 4, 8 and 25 threads by 1.1e-9 and 6.0e-10;
        the list form was compared at one width only. Either way this bounds the agreement rather than claiming
        rounding."""
        spin_system, parameters, H, R, K = toy_endor_problem
        frequencies = np.array([138e6, 143e6])
        spectrum = endor_mims_ideal(spin_system, dict(parameters, nuclei=1, n_frq=frequencies), H, R, K)
        matlab = np.array([0.00011794517606163025j, -0.00071808729570598949j])
        assert spectrum.shape == (2,)
        np.testing.assert_allclose(spectrum, matlab, rtol=1e-8)

    def test_a_nucleus_outside_a_row_is_still_refused(self, toy_endor_problem):
        spin_system, parameters, H, R, K = toy_endor_problem
        with pytest.raises(ValueError, match='row vector of positive integers'):
            endor_mims_ideal(spin_system, dict(parameters, nuclei=np.array([[1], [1]])), H, R, K)

    def test_a_complex_zero_imaginary_part_is_refused(self, toy_endor_problem):
        spin_system, parameters, H, R, K = toy_endor_problem
        with pytest.raises(ValueError, match='real scalar'):
            endor_mims_ideal(spin_system, dict(parameters, rf_b1_field=complex(0.1, 0.0)), H, R, K)


def test_a_device_stack_hands_the_pulse_its_device_column(monkeypatch):
    """Under 'gpu' the stack reaching the loop is `step()`'s device array, and `endor_mims_ideal.m` hands each device
    column to `shaped_pulse_af` as it is. The body does the same, as a device column of the stack's height, and the
    columns it returns, which the pulse gathers as `shaped_pulse_af.m` gathers its answer, equal the host ones."""
    operands = _operands()
    install_device_backend(monkeypatch)
    handed = []

    def device_pulse(spin_system, L0, Lx, Ly, rho, *rest):
        """The stand-in pulse on the device: it records the state it was handed and gathers its answer."""
        handed.append(rho)
        return _fake_shaped_pulse_af(spin_system, L0, Lx, Ly, to_host(rho), *rest)

    monkeypatch.setattr(endor_module, 'shaped_pulse_af', device_pulse)
    rho, n_frq = operands[0], operands[6]
    items, broadcast = _loop_arguments(DeviceArray(rho.copy()), *operands[1:])
    assert all(isinstance(column, DeviceArray) and frequency == n_frq[n] for n, (column, frequency) in enumerate(items))
    columns = [_endor_mims_ideal_algorithm(item, *broadcast) for item in items]
    assert len(handed) == 2 * rho.shape[1]
    assert all(isinstance(state, DeviceArray) and state.shape == (rho.shape[0], 1) for state in handed)
    for column, reference in zip(columns, _reference_columns(*operands), strict=True):
        assert type(column) is np.ndarray
        np.testing.assert_array_equal(np.ravel(column), reference)


class TestOnCuPy:
    """The whole sequence on a GPU. Skipped where CuPy or a device is absent."""

    def test_the_device_spectrum_is_the_host_spectrum(self, toy_endor_problem, monkeypatch):
        """With 'gpu' enabled, step() puts the stack on the device, each column goes through shaped_pulse_af() there,
        and the detected spectrum equals the host one. The spectrum is the difference of two nearly equal propagations
        of a unit-scale state, so the device's rounding of those states, about 1e-12, is large beside its points of
        1e-4 to 1e-3: an A40 gave 1.3e-12, 8.6e-10 of the largest point. A wrong column or frequency moves points by
        about their own size."""
        spin_system, parameters, H, R, K = toy_endor_problem
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        host = endor_mims_ideal(spin_system, parameters, H, R, K)
        install_cupy_backend(monkeypatch)
        gpu_system = {**spin_system, 'sys': {**spin_system['sys'], 'enable': [*spin_system['sys']['enable'], 'gpu']}}
        device = endor_mims_ideal(gpu_system, parameters, H, R, K)
        assert type(device) is np.ndarray and device.shape == host.shape == (5,)
        np.testing.assert_allclose(device, host, rtol=0, atol=1e-10)
