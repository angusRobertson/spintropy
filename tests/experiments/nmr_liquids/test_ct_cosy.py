"""Serial-versus-parallel parity for the constant-time period of ct_cosy.

`ct_cosy.m` runs a bare `parfor` over the t1 points of the constant-time
period. ct_cosy.py runs that loop through the house `parfor()` motif, so one
module-level body -- `_ct_cosy_algorithm` -- is the only text there is, and
the same function object runs on the serial and on the parallel path.

What is pinned here:

- **The body is a faithful transliteration of the `.m`'s loop body**: delay,
  pi pulse, delay, with the two delay lengths taken from the t1 grid exactly
  as the `.m` indexes it. Checked against a hand-rolled expectation built
  from the same three operations, which also pins the *item order* -- a
  permuted result list would fail.
- **The two paths agree exactly.** Element by element and in item order,
  both with physics-light stand-ins for `evolution()` and `step()` and with
  the real ones on a real two-spin system.
- **Neither path writes through into the caller's broadcast operands.**
  The parallel path hands the body a fork-time copy and the serial path the
  live objects, so a body that wrote into `rho`, `L` or `Hx` would be
  path-dependent. That is the class of bug the motif exists to abolish.
- **The whole sequence agrees end to end**, serial against parallel, so
  nothing downstream of the loop depends on which path ran.

The stand-in tests use tiny numpy operands; the real-physics tests use the
smallest system that exercises the loop -- two coupled protons on a 6x6
grid, about a third of a second per call. Tests that need a genuine pool
skip rather than pass silently on a one-core machine: a green tick from a
serial fallback would be a lie about the thing under test.

**The t1 stack fill accepts a sparse column.** The `.m` fills the stack with
`rho_stack(:,n)=rho_current`, and MATLAB assigns a sparse column into a full
array without complaint. Here each column comes out of
`evolution(...,'final')`, which builds its answer as a scipy `csc_matrix` and
hands it to `clean_up`. `clean_up` makes a column dense only when it has
non-zeros and clean-up is enabled, so the column stays sparse in three cases,
and the fill must accept it in all three. The claims pinned here, against
answers that do not come from the code under test:

- **A start state with no +1 part after the pulse gives an FID that is
  exactly zero.** The unit state is the identity component alone: the pulse
  leaves it where it is and it has no +1 coherence, so `coherence()` returns
  zero before the t1 loop starts and every later step is linear. MATLAB's
  `fid` is then a zero array of shape `[npoints(2) npoints(1)]`. That is read
  from the MATLAB code, where `coherence.m`, `step.m` and `zte.m` each warn
  about a zero state and carry on, and not run, because a MATLAB probe of this
  sequence would call `create()`. Checked against
  the default start state on the same grid, whose FID is not zero, so the
  zero is a statement about the physics and not about a sequence that returns
  nothing.
- **Switching clean-up off, or paranoia on, does not change the answer.**
  Clean-up governs how small values are tidied and paranoia how tightly the
  propagation converges; neither changes the dynamics. On this system the FID
  of both differs from the default run by 4.7e-14 on a signal of 1.0, and
  the tolerance is 1e-10.

Unlike `ct_hsqc`, both options run end to end here. The detection call is
handed the dense stack that the final `step()` returns, so the separate
`.ravel()` site in `evolution()`'s `'observable'` body, which raises on a
sparse `coil'*rho` product and still stops `ct_hsqc` under these options, is
never reached from this sequence.

Coverage: PARTIAL -- the parallelised loop and its two `parfor()` contracts --
and the t1 stack fill. The rest of `ct_cosy()` is not covered here.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from conftest import needs_a_pool, worker_cannot_see_a_patch
from spintropy import basis, coherence, create, liquid, mlinspace, operator, parfor, state, step, unit_state
from spintropy.experiments.nmr_liquids import ct_cosy as ct_cosy_module
from spintropy.experiments.nmr_liquids.ct_cosy import _ct_cosy_algorithm, ct_cosy


def _stub_evolution(spin_system, L, coil, rho, timestep, nsteps, output):
    """Physics-light stand-in for evolution(): scales the state by the elapsed time."""
    return np.asarray(rho) * (1.0 + timestep)


def _stub_step(spin_system, L, rho, time_step):
    """Physics-light stand-in for step(): shifts the state by the flip angle."""
    return np.asarray(rho) + time_step


def _dense(column):
    """Return a dense 1D copy of a state vector that may have come back sparse."""
    if sps.issparse(column):
        column = column.toarray()
    return np.array(np.asarray(column).ravel())


@pytest.fixture
def stub_operands(monkeypatch):
    """Tiny operands for the loop body, with the two expensive calls stubbed out."""

    # Replace the physics the body calls; fork carries the patch into the workers
    monkeypatch.setattr(ct_cosy_module, 'evolution', _stub_evolution)
    monkeypatch.setattr(ct_cosy_module, 'step', _stub_step)

    # Build operands of the same shapes and in the same order the real sequence uses
    dim = 4
    npoints = 5
    CT = npoints / 2000.0
    spin_system = {'bas': {'formalism': 'sphten-liouv'}}
    L = np.arange(dim * dim, dtype=complex).reshape(dim, dim)
    rho = np.arange(1, dim + 1, dtype=complex).reshape(dim, 1)
    Hx = np.eye(dim, dtype=complex)
    t1_grid = mlinspace(0, CT, npoints)

    return npoints, (spin_system, L, rho, Hx, CT, t1_grid)


@pytest.fixture(scope='module')
def real_operands():
    """The body's operands for two coupled protons, taken from the liquid context."""

    # Two coupled protons, the smallest system that gives a COSY cross peak
    sys_data = {'isotopes': ['1H', '1H'], 'magnet': 5.9}
    inter = {'zeeman': {'scalar': [1.00, 3.00]}, 'coupling': {'scalar': [[None, 7.0], [None, 0]]}}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # A square grid, small enough to run in a fraction of a second
    parameters = {'offset': 500, 'sweep': [2000, 2000], 'npoints': [6, 6], 'spins': ['1H']}

    # Spinach housekeeping
    spin_system = create(sys_data, inter)
    spin_system = basis(spin_system, bas)

    # Let the context build H, R and K exactly as it would for ct_cosy
    context = liquid(spin_system, _capture_operands, parameters, 'nmr')
    return context


def _capture_operands(spin_system, parameters, H, R, K):
    """Pulse sequence stand-in: hands the context's own operands back to the test."""
    return {'spin_system': spin_system, 'parameters': parameters, 'H': H, 'R': R, 'K': K}


def _prologue(context):
    """Rebuild the loop's operands from the context, as the .m does before its t1 loop."""

    # Unpack the context
    spin_system = context['spin_system']
    parameters = context['parameters']

    # Compose Liouvillian
    L = context['H'] + 1j * context['R'] + 1j * context['K']

    # Get the time grid for the CT period
    CT = parameters['npoints'][0] / parameters['sweep'][0]
    t1_grid = mlinspace(0, CT, parameters['npoints'][0])

    # Get the pulse operator
    Hp = operator(spin_system, 'L+', parameters['spins'][0])
    Hx = (Hp + Hp.conj().T) / 2

    # Apply the first 90 degree pulse and select "+1" coherence
    rho = step(spin_system, Hx, state(spin_system, 'Lz', parameters['spins'][0], 'cheap'), np.pi / 2)
    rho = coherence(spin_system, rho, [[parameters['spins'][0], +1]])

    return parameters['npoints'][0], (spin_system, L, rho, Hx, CT, t1_grid)


def test_body_transliterates_the_matlab_loop(stub_operands):
    """The body is delay, pi pulse, delay, in item order, as in the .m's t1 loop."""

    # Run the loop on the serial path
    npoints, broadcast = stub_operands
    _, _, rho, _, CT, t1_grid = broadcast
    results = parfor(_ct_cosy_algorithm, range(npoints), broadcast, serial=True)

    # Hand-roll the same three operations, item by item, in the same groupings
    for n in range(npoints):
        expected = rho * (1.0 + (CT / 2 - t1_grid[n] / 2))
        expected = expected + np.pi
        expected = expected * (1.0 + (CT / 2 + t1_grid[n] / 2))
        assert np.array_equal(results[n], expected)

    # Every item must be distinguishable, or the order assertion above is empty
    assert len({complex(result[0, 0]) for result in results}) == npoints


@worker_cannot_see_a_patch
@needs_a_pool
def test_stubbed_serial_matches_parallel(stub_operands):
    """The same body on both paths returns identical results in item order."""

    # Run the loop both ways over the same items and the same broadcast tuple
    npoints, broadcast = stub_operands
    serial = parfor(_ct_cosy_algorithm, range(npoints), broadcast, serial=True)
    parallel_results = parfor(_ct_cosy_algorithm, range(npoints), broadcast, serial=False)

    # The two paths must agree element by element and in item order
    assert len(serial) == len(parallel_results) == npoints
    for n in range(npoints):
        assert np.array_equal(serial[n], parallel_results[n])


@worker_cannot_see_a_patch
@needs_a_pool
def test_stubbed_paths_do_not_write_through(stub_operands):
    """Neither path mutates the caller's broadcast operands or its items."""

    # Photograph the broadcast operands before the call
    npoints, broadcast = stub_operands
    spin_system, L, rho, Hx, CT, t1_grid = broadcast
    before = [np.array(L), np.array(rho), np.array(Hx), np.array(t1_grid)]
    items = list(range(npoints))

    # Run both paths over the same live objects
    parfor(_ct_cosy_algorithm, items, broadcast, serial=True)
    parfor(_ct_cosy_algorithm, items, broadcast, serial=False)

    # Nothing the caller owns may have moved
    after = [np.array(L), np.array(rho), np.array(Hx), np.array(t1_grid)]
    for snapshot, current in zip(before, after):
        assert np.array_equal(snapshot, current)
    assert spin_system == {'bas': {'formalism': 'sphten-liouv'}}
    assert items == list(range(npoints))


@needs_a_pool
def test_real_serial_matches_parallel(real_operands):
    """With the real evolution() and step(), the two paths agree exactly."""

    # Rebuild the operands the loop runs on
    npoints, broadcast = _prologue(real_operands)

    # Run the constant-time period both ways
    serial = parfor(_ct_cosy_algorithm, range(npoints), broadcast, serial=True)
    parallel_results = parfor(_ct_cosy_algorithm, range(npoints), broadcast, serial=False)

    # Every t1 column must match bit for bit, in item order
    assert len(serial) == len(parallel_results) == npoints
    for n in range(npoints):
        assert np.array_equal(_dense(serial[n]), _dense(parallel_results[n]))

    # The columns must actually differ, or the comparison above is vacuous
    assert any(not np.array_equal(_dense(serial[0]), _dense(column)) for column in serial[1:])


@needs_a_pool
def test_real_broadcast_operands_are_unchanged(real_operands):
    """The real evolution() and step() calls do not write into the broadcast tuple."""

    # Rebuild the operands and photograph the three the body reads
    npoints, broadcast = _prologue(real_operands)
    spin_system, L, rho, Hx, CT, t1_grid = broadcast
    before = [_dense(L), _dense(rho), _dense(Hx), np.array(t1_grid)]

    # Run both paths over the same live objects
    parfor(_ct_cosy_algorithm, range(npoints), broadcast, serial=True)
    parfor(_ct_cosy_algorithm, range(npoints), broadcast, serial=False)

    # Nothing the caller owns may have moved
    after = [_dense(L), _dense(rho), _dense(Hx), np.array(t1_grid)]
    for snapshot, current in zip(before, after):
        assert np.array_equal(snapshot, current)


@needs_a_pool
def test_whole_sequence_serial_matches_parallel(real_operands, monkeypatch):
    """Nothing downstream of the loop depends on which path ran."""

    # Unpack the context operands
    spin_system = real_operands['spin_system']
    parameters = real_operands['parameters']
    H, R, K = real_operands['H'], real_operands['R'], real_operands['K']

    # Run the whole sequence with parallelisation switched off
    monkeypatch.setenv('SPINTROPY_SERIAL', '1')
    fid_serial = ct_cosy(spin_system, parameters, H, R, K)

    # Run it again on the pool
    monkeypatch.delenv('SPINTROPY_SERIAL')
    fid_parallel = ct_cosy(spin_system, parameters, H, R, K)

    # The two-dimensional FIDs must be bit-identical
    assert fid_serial.shape == fid_parallel.shape
    assert np.array_equal(fid_serial, fid_parallel)


NPOINTS = [3, 5]


def _run(disable: tuple[str, ...] = (), enable: tuple[str, ...] = (), unit_start: bool = False) -> np.ndarray:
    """Run ct_cosy on two coupled protons through the liquid context, as ct_cosy_2spins does."""

    # Two coupled protons, with the options under test
    sys_data = {'isotopes': ['1H', '1H'], 'magnet': 5.9, 'output': 'hush'}
    sys_data['disable'] = list(disable)
    sys_data['enable'] = list(enable)
    inter = {'zeeman': {'scalar': [1.00, 3.00]}, 'coupling': {'scalar': [[None, 7.0], [None, 0]]}}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys_data, inter)
    spin_system = basis(spin_system, bas)

    # A deliberately non-square grid, so that the output orientation is pinned
    parameters = {'offset': 500, 'sweep': [2000, 1500], 'npoints': list(NPOINTS), 'spins': ['1H']}
    if unit_start:
        parameters['rho0'] = unit_state(spin_system)
    return liquid(spin_system, ct_cosy, parameters, 'nmr')


@pytest.fixture(scope='module')
def default_fid() -> np.ndarray:
    """The default run, the reference for the other options."""
    return _run()


def test_default_start_gives_a_nonzero_signal(default_fid):
    """The control: the default start state is observed, so the zero test below is not vacuous."""
    assert np.shape(default_fid) == (NPOINTS[1], NPOINTS[0])
    assert np.all(np.isfinite(default_fid))
    assert np.max(np.abs(default_fid)) > 0.1


def test_start_state_without_coherence_returns_a_zero_fid():
    """A start state that the +1 selection removes returns zeros, as MATLAB does, instead of raising."""
    fid = _run(unit_start=True)
    assert np.shape(fid) == (NPOINTS[1], NPOINTS[0])
    assert np.array_equal(np.asarray(fid), np.zeros((NPOINTS[1], NPOINTS[0])))


OPTIONS = [
    pytest.param({'disable': ('clean-up',)}, id='clean-up-disabled'),
    pytest.param({'enable': ('paranoia',)}, id='paranoia-enabled'),
]


@pytest.mark.parametrize('option', OPTIONS)
def test_sparse_preserving_options_match_the_default_run(default_fid, option):
    """With clean-up off or paranoia on, the stack fill takes the sparse columns and the FID is unchanged."""
    fid = _run(**option)
    assert np.shape(fid) == (NPOINTS[1], NPOINTS[0])
    np.testing.assert_allclose(fid, default_fid, rtol=0, atol=1e-10)


# What the .m returns through liquid() on the real_operands system in R2025b, by npoints
MATLAB_FID = {
    (1, 6): np.array(
        [
            [0 + 1.0000000000000013j],
            [-0.0053427685271922876 + 0.70441167337161725j],
            [0.00011269477059100419 - 0.0074286341201079582j],
            [0.016257414383198721 - 0.71437093347024549j],
            [0.030300986916823452 - 0.99846310992378662j],
            [0.026266720812841204 - 0.69230282544489563j],
        ]
    ),
    (1, 1): np.array([[0 + 1.0000000000000013j]]),
    (6, 1): np.array(
        [
            [
                -0.02626672081284287 - 0.69230282544489619j,
                -0.030299137112659587 - 0.99840215609332628j,
                -0.016261440092449397 - 0.71454782812315187j,
                -0.00012757589494694077 - 0.0084095707470274814j,
                0.0053279566182894977 + 0.70245881288683243j,
                2.4849913793367762e-16 + 0.99760927161926038j,
            ]
        ]
    ),
    (2, 3): np.array(
        [
            [0.0053427685271923986 + 0.70441167337161747j, 1.2502206301473473e-17 + 0.99999090824616954j],
            [5.1027975248030266e-16 + 0.99987819039437609j, -0.0053431894523001122 + 0.70446716979779689j],
            [-0.0053401657269018799 + 0.70406850991652481j, 0.00011087037312834669 - 0.0073083731606751277j],
        ]
    ),
}


def _fid_of(context, npoints):
    """Call ct_cosy itself, with the context's own operands, on this grid."""
    parameters = dict(context['parameters'], npoints=list(npoints))
    return ct_cosy(context['spin_system'], parameters, context['H'], context['R'], context['K'])


class TestASingleT1Point:
    """`evolution()` squeezes a one-column answer to one dimension, and `np.fliplr` refuses that."""

    @pytest.mark.parametrize('npoints', [(1, 6), (1, 1)])
    def test_it_is_one_column_of_what_the_m_gives(self, real_operands, npoints):
        fid = _fid_of(real_operands, npoints)
        assert fid.shape == (npoints[1], 1)
        np.testing.assert_allclose(fid, MATLAB_FID[npoints], rtol=0, atol=1e-13)

    def test_the_context_hands_back_its_usual_vector(self):
        """liquid() ravels any one-column answer, which is the context's own habit and not this sequence's."""
        sys_data = {'isotopes': ['1H', '1H'], 'magnet': 5.9, 'output': 'hush'}
        inter = {'zeeman': {'scalar': [1.00, 3.00]}, 'coupling': {'scalar': [[None, 7.0], [None, 0]]}}
        spin_system = basis(create(sys_data, inter), {'formalism': 'sphten-liouv', 'approximation': 'none'})
        parameters = {'offset': 500, 'sweep': [2000, 2000], 'npoints': [1, 6], 'spins': ['1H']}
        fid = liquid(spin_system, ct_cosy, parameters, 'nmr')
        assert fid.shape == (6,)
        np.testing.assert_allclose(fid, MATLAB_FID[(1, 6)].ravel(), rtol=0, atol=1e-13)


class TestWhatWorkedBefore:
    """The shapes and the flip of a grid with more than one t1 point do not move."""

    @pytest.mark.parametrize('npoints', [(6, 1), (2, 3)])
    def test_it_gives_what_the_m_gives(self, real_operands, npoints):
        fid = _fid_of(real_operands, npoints)
        assert fid.shape == (npoints[1], npoints[0])
        np.testing.assert_allclose(fid, MATLAB_FID[npoints], rtol=0, atol=1e-13)


class TestAnyFormOfTwoElements:
    """numel takes a row or a column of two elements and sweep(1) reads either by linear index: one answer for both.

    MATLAB R2025b printed the digits of MATLAB_FID[(2, 3)] for the row, for the column, and for [2+0i 3] with
    [2000+0i 2000], which it holds as real.
    """

    @pytest.mark.parametrize(
        ('sweep', 'npoints'),
        [
            pytest.param(np.array([[2000, 2000]]), [2, 3], id='sweep-row'),
            pytest.param(np.array([[2000], [2000]]), [2, 3], id='sweep-column'),
            pytest.param([2000, 2000], np.array([[2, 3]]), id='npoints-row'),
            pytest.param([2000, 2000], np.array([[2], [3]]), id='npoints-column'),
            pytest.param(np.array([[2000.0, 2000.0]]), np.array([[2.0, 3.0]]), id='both-float-rows'),
            pytest.param([2000 + 0j, 2000], [2 + 0j, 3], id='zero-imaginary-lists'),
            pytest.param(np.array([2000.0, 2000.0]), np.array([2.0, 3.0]), id='flat-float-arrays'),
        ],
    )
    def test_it_gives_what_the_m_gives(self, real_operands, sweep, npoints):
        parameters = dict(real_operands['parameters'], sweep=sweep, npoints=npoints)
        fid = ct_cosy(
            real_operands['spin_system'], parameters, real_operands['H'], real_operands['R'], real_operands['K']
        )
        assert fid.shape == (3, 2)
        np.testing.assert_allclose(fid, MATLAB_FID[(2, 3)], rtol=0, atol=1e-13)

    def test_the_flat_lists_give_the_same_bits_as_a_row(self, real_operands):
        """A list of integers, which worked before, and its row are one input."""
        flat = _fid_of(real_operands, (2, 3))
        row = _fid_of_form(real_operands, np.array([[2, 3]]))
        np.testing.assert_array_equal(flat, row)


class TestSweepsThatDiffer:
    """MATLAB R2025b through liquid(), row and column alike, with sweep [2000 3000] and npoints [2 3].

    The sweeps of the class above are equal, so that it would not see the two elements read the wrong way round.
    """

    wanted = np.array(
        [
            [
                0.0053427685271923986 + 0.70441167337161747j,
                1.2502206301473473e-17 + 0.99999090824616954j,
            ],
            [
                0.0024410703761860442 + 0.96553749377728015j,
                -0.0043726948041855063 + 0.86477920451263923j,
            ],
            [
                -0.002440713201559197 + 0.96539621743514248j,
                -0.0050131394223378312 + 0.49570666079724335j,
            ],
        ]
    )

    @pytest.mark.parametrize(
        ('sweep', 'npoints'),
        [
            pytest.param([2000, 3000], [2, 3], id='lists'),
            pytest.param(np.array([[2000, 3000]]), np.array([[2, 3]]), id='rows'),
            pytest.param(np.array([[2000], [3000]]), np.array([[2], [3]]), id='columns'),
        ],
    )
    def test_liquid_gives_what_the_reference_gives(self, sweep, npoints):
        spin_system = create(
            {'isotopes': ['1H', '1H'], 'magnet': 5.9, 'output': 'hush'},
            {'zeeman': {'scalar': [1.00, 3.00]}, 'coupling': {'scalar': [[None, 7.0], [None, 0]]}},
        )
        spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})
        parameters = {'offset': 500, 'sweep': sweep, 'npoints': npoints, 'spins': ['1H']}
        fid = liquid(spin_system, ct_cosy, parameters, 'nmr')
        np.testing.assert_allclose(fid, self.wanted, rtol=0, atol=1e-13)


def _fid_of_form(context, npoints):
    """Call ct_cosy itself, with the context's own operands, with npoints in the given form."""
    parameters = dict(context['parameters'], npoints=npoints)
    return ct_cosy(context['spin_system'], parameters, context['H'], context['R'], context['K'])


class TestTheValueClausesOfTheReference:
    """Sweep, spins and npoints are refused as the reference refuses them, before any spin system is used."""

    @staticmethod
    def _call(**changes):
        """Runs the sequence on a stand-in spin system with the parameters changed as given."""
        spin_system = {'bas': {'formalism': 'sphten-liouv'}, 'comp': {'isotopes': ['1H', '13C']}}
        parameters = {'sweep': [2000, 2000], 'npoints': [4, 4], 'spins': ['1H']}
        parameters.update(changes)
        matrix = np.eye(2)
        return ct_cosy(spin_system, parameters, matrix, matrix, matrix)

    @pytest.mark.parametrize(
        'sweep',
        [[-2000, 2000], [2000, -2000], [0, 2000], [np.inf, 2000], [np.nan, 2000], [2000 + 1j, 2000], ['a', 'b']],
    )
    def test_a_sweep_that_is_not_two_positive_real_numbers_is_refused(self, sweep):
        with pytest.raises(ValueError, match='must contain two positive real numbers'):
            self._call(sweep=sweep)

    def test_a_sweep_of_the_wrong_length_still_gets_its_own_message(self):
        with pytest.raises(ValueError, match='exactly two elements'):
            self._call(sweep=5)

    @pytest.mark.parametrize('spins', [[3], ('1H',), '1'])
    def test_spins_that_are_not_a_one_element_list_of_strings_are_refused(self, spins):
        with pytest.raises(ValueError, match='one-element cell array of character strings'):
            self._call(spins=spins)

    def test_an_isotope_that_is_not_in_the_system_is_refused(self):
        with pytest.raises(ValueError, match='not present in the system'):
            self._call(spins=['15N'])

    @pytest.mark.parametrize('npoints', [[0, 4], [4, 0], [2.5, 4], [4, 2.5], [4 + 1j, 4], [-3, 4], ['a', 'b']])
    def test_npoints_that_are_not_two_positive_integers_are_refused(self, npoints):
        with pytest.raises(ValueError, match='must contain two positive integers'):
            self._call(npoints=npoints)

    def test_the_accepted_forms_pass_the_clauses(self):
        """Arrays, floats that hold whole numbers and a zero imaginary part are not refused by these clauses."""
        spin_system = {'bas': {'formalism': 'sphten-liouv'}, 'comp': {'isotopes': ['1H']}}
        matrix = np.eye(2)
        for sweep, npoints in [
            ([2000, 2000], [4, 4]),
            (np.array([2000.0, 1000.0]), np.array([4.0, 8.0])),
            (np.array([2000 + 0j, 2000 + 0j]), np.array([4, 4])),
        ]:
            parameters = {'sweep': sweep, 'npoints': npoints, 'spins': ['1H'], 'angle': np.pi / 2}
            ct_cosy_module._grumble(spin_system, parameters, matrix, matrix, matrix)

    @pytest.mark.parametrize(
        ('changes', 'message'),
        [
            ({'sweep': 5}, 'parameters["sweep"] array should have exactly two elements.'),
            ({'sweep': [np.nan, 2000]}, 'parameters["sweep"] must contain two positive real numbers.'),
            ({'sweep': [True, True]}, 'parameters["sweep"] must contain two positive real numbers.'),
            ({'spins': 'H'}, 'parameters["spins"] must be a one-element cell array of character strings.'),
            ({'spins': ['15N']}, 'parameters["spins"] refers to an isotope that is not present in the system.'),
            ({'npoints': [np.inf, 4]}, 'parameters["npoints"] must contain two positive integers.'),
            ({'npoints': [np.nan, 4]}, 'parameters["npoints"] must contain two positive integers.'),
        ],
    )
    def test_the_refusals_measured_in_the_reference_read_as_it_reads(self, changes, message):
        """Each input and its message as MATLAB R2025b gives them, with the field spelled as ct_cosy.py spells it."""
        with pytest.raises(ValueError) as refusal:
            self._call(**changes)
        assert str(refusal.value) == message
