"""Contract tests for examples/optimal_control/pattern_pulse_pwr_replay.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and pickle
cannot find it. So the first property that matters is not what the body
computes -- `shaped_pulse_xy()` and `polar2cartesian()` are tested elsewhere --
but that the body and everything the call site broadcasts to it **survive the
transport parfor needs**.

The second property is the SUBSCRIPT, which keeps this body apart from
`pattern_pulse_offset_replay`. pattern_pulse_1.m computes
`amp_profile=control.pwr_levels(n)*control.amplitudes` -- the power varies per
item and the loop IS the sweep -- where pattern_pulse_2.m writes the same
line with no subscript over a scalar `control.pwr_levels`. And
pattern_pulse_1.m passes the bare `H` where pattern_pulse_2.m passes
`H+2*pi*toff_range(n)*control.off_ops{1}`. A body that lost the subscript
would flatten a 128-point power sweep to one value and still draw a plausible
curve, so both are asserted directly, with `polar2cartesian` and
`shaped_pulse_xy` replaced by stand-ins so that no simulation runs in those
tests. One test runs the real `polar2cartesian` and `shaped_pulse_xy` on the
example's own one-spin system, because the shape of the products the example
stores comes from that path and from no stand-in.

The projection fixtures are COMPLEX on purpose. pattern_pulse_1.m's parfor
body has `X(n)=real(Sx'*rho)`, and `'` is the CONJUGATE transpose; against a
real `rho`, dropping that conjugation changes no number, and neither does
taking `abs()` in place of `real()`.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast the example builds pickles too;
- the amplitude profile is built from `control['pwr_levels'][n]`, item by
  item, and every item gets a different one -- and the example's own power
  level is still the sweep that makes the subscript mean something;
- the drift handed to `shaped_pulse_xy` is the broadcast `H`, unperturbed --
  no offset term, which is the sibling body's business;
- `control['rho_init'][n]` is the item's starting state, asserted against a
  fixture holding a DISTINCT array per slot;
- the two projections come back in `Sx` then `Sz` order, take the CONJUGATE of
  the detection state, and are the real part rather than the modulus -- each
  against a complex `rho` and complex detection states, and each compared with
  a value worked out by hand rather than by restating the body's expression;
- the call site is an index-assign, so it passes neither `reduction=` nor
  `initial=`, and the example really does slice-assign into its preallocations,
  which rebind `X` and `Z` after the optimisation as the .m does, so that the
  capture records the replayed projections and not the target pattern;
- on the real path the detection states are sparse columns and the final state
  a dense one, so each product is a `(1, 1)` array, and the body reduces both
  to scalars that the example's slice stores accept; a product of more than one
  element is refused, as MATLAB refuses to assign one to `X(n)`, where `[0, 0]`
  would take its first element silently.

Coverage: the transport contract, the power subscript and the scalar
projections.
"""

from __future__ import annotations

import inspect
import pickle
import re
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sps
from scipy.sparse.linalg import norm as spnorm

from spintropy import assume, basis, create, hamiltonian, operator, parfor, state
from spintropy.examples.optimal_control import pattern_pulse_pwr_replay as module
from spintropy.examples.optimal_control.pattern_pulse_pwr_replay import pattern_pulse_pwr_replay
from spintropy.kernel.utilities import parallel

#: The example's own dimensions, as pattern_pulse_1.py sets them.
NSLICES = 250
NLEVELS = 128

#: The stand-in final state, COMPLEX because the production one is: `step()`
#: densifies to a complex column. A real `rho` hides both the conjugation in
#: `real(Sx'*rho)` and the difference between `real()` and `abs()`.
RHO = np.array([1.0 + 0.5j, 2.0 - 0.5j, 3.0 + 0.25j, 4.0 + 2.0j])

#: Detection states with a nonzero imaginary part, and the projections they give.
#: conj(1+2i)*(1+0.5i) = (1-2i)(1+0.5i) = 2 - 1.5i, so the real part is 2.0.
#: Drop the conjugation and (1+2i)(1+0.5i) = 2.5i gives 0.0; take the modulus
#: instead of the real part and |2 - 1.5i| gives 2.5.
SX_STATE = np.array([1.0 + 2.0j, 0.0, 0.0, 0.0])
SX_PROJECTION = 2.0

#: conj(3-1i)*(4+2i) = (3+1i)(4+2i) = 10 + 10i, so the real part is 10.0.
#: Unconjugated, (3-1i)(4+2i) = 14 + 2i gives 14.0.
SZ_STATE = np.array([0.0, 0.0, 0.0, 3.0 - 1.0j])
SZ_PROJECTION = 10.0


def _pair(n, blocks):
    """Stand-in body: returns the pair of this item's projections."""
    return blocks[n]


def _example_source(filename):
    """The text of an example beside the body, read without importing it.

    Importing `pattern_pulse_1` would pull in matplotlib and define nothing
    this file needs. The example is a sibling of the body module, so its path
    comes from `module.__file__`.
    """
    return Path(module.__file__).with_name(filename).read_text()


@pytest.fixture
def recorded(monkeypatch):
    """Run the body with `polar2cartesian` and `shaped_pulse_xy` replaced."""

    seen = {}
    rho = RHO

    def fake_polar2cartesian(r, p):
        seen['polar'] = (r, p)
        return np.asarray(r) * 2.0, np.asarray(r) * 3.0, None, None, None, None, None, None

    def fake_shaped_pulse_xy(spin_system, drift, controls, amplitudes, slice_durs, rho_in, method):
        seen['pulse'] = (spin_system, drift, controls, amplitudes, slice_durs, rho_in, method)
        return rho, None, None

    monkeypatch.setattr(module, 'polar2cartesian', fake_polar2cartesian)
    monkeypatch.setattr(module, 'shaped_pulse_xy', fake_shaped_pulse_xy)

    seen['rho'] = rho
    return seen


def _control(nlevels=4):
    """The parts of the example's control structure the body reads.

    `rho_init` holds a DISTINCT array in every slot, which the example itself
    does not: `pattern_pulse_1.py` writes `[Sz] * 128`, one shared object. With
    that shape `recorded['pulse'][5] is control['rho_init'][n]` would hold for
    every index the body could pick, which is exactly how the same assertion
    went vacuous in the sibling test file.
    """
    return {
        'pwr_levels': 2 * np.pi * np.linspace(6e3, 14e3, nlevels),
        'amplitudes': np.ones(NSLICES),
        'rho_init': [np.full(4, float(n)) for n in range(nlevels)],
        'pulse_dt': 2e-5 * np.ones(NSLICES),
    }


@pytest.fixture(scope='module')
def real_system():
    """The example's own system, states, operators and control fields.

    One 13C at 0 ppm in sphten-liouv, as pattern_pulse_1.py builds it:
    `Sx` and `Sz` from `state()` divided by their norms, `Lx` and `Ly` from
    `operator()`, and the drift from `hamiltonian()`. The control fields the
    body reads are the example's: the 128-level power sweep from 6 to 14 kHz,
    250 slices of 20 us and `[Sz] * 128` starting states. The phase waveform is
    the example's initial guess, pi/4 throughout.

    `SPINTROPY_SERIAL=1` is held for the whole module, so that no kernel call
    made here builds a session pool.
    """
    patcher = pytest.MonkeyPatch()
    try:
        patcher.setenv('SPINTROPY_SERIAL', '1')

        # The spin system
        spin_system = create({'magnet': 28.18, 'isotopes': ['13C'], 'output': 'hush'}, {'zeeman': {'scalar': [0]}})
        spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})

        # Detection states, control operators and the drift
        Sx = state(spin_system, 'Lx', '13C')
        Sx = Sx / spnorm(Sx)
        Sz = state(spin_system, 'Lz', '13C')
        Sz = Sz / spnorm(Sz)
        Lx = operator(spin_system, 'Lx', '13C')
        Ly = operator(spin_system, 'Ly', '13C')
        H, _ = hamiltonian(assume(spin_system, 'nmr'))

        # The control fields the body reads, as the example sets them
        control = {
            'pwr_levels': 2 * np.pi * np.linspace(6e3, 14e3, NLEVELS),
            'amplitudes': np.ones(NSLICES),
            'rho_init': [Sz] * NLEVELS,
            'pulse_dt': 2e-5 * np.ones(NSLICES),
        }
        phi_profile = (np.pi / 4) * np.ones(NSLICES)

        yield {
            'Sx': Sx,
            'Sz': Sz,
            'broadcast': (control, phi_profile, spin_system, H, Lx, Ly, Sx, Sz),
        }
    finally:
        patcher.undo()


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(pattern_pulse_pwr_replay)) is pattern_pulse_pwr_replay

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert pattern_pulse_pwr_replay.__qualname__ == 'pattern_pulse_pwr_replay'
        assert pattern_pulse_pwr_replay.__closure__ is None

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The exact tuple pattern_pulse_1.py hands parfor, minus the heavy parts."""
        broadcast = (
            _control(),
            np.full(NSLICES, np.pi / 4),
            {'bas': {'formalism': 'sphten-liouv'}},
            sps.eye(4),
            sps.eye(4),
            sps.eye(4),
            sps.csc_matrix((4, 1)),
            sps.csc_matrix((4, 1)),
        )
        assert parallel._refuse_unpicklable(pattern_pulse_pwr_replay, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast: tuple = (_control(), np.ones(NSLICES), {}, None, None, None, lambda spin_system: None, None)
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(pattern_pulse_pwr_replay, broadcast)
        assert 'functools.partial' in str(caught.value)


class TestThePowerLevelIsSubscripted:
    """The split from pattern_pulse_offset_replay lives here."""

    @pytest.mark.parametrize('n', [0, 1, 2, 3])
    def test_the_amplitude_profile_is_the_nth_level_times_the_amplitudes(self, recorded, n):
        """pattern_pulse_1.m builds `control.pwr_levels(n)*control.amplitudes`."""
        control = _control()
        pattern_pulse_pwr_replay(n, control, np.ones(NSLICES), {}, None, None, None, np.zeros(4), np.zeros(4))
        expected = control['pwr_levels'][n] * control['amplitudes']
        assert np.array_equal(recorded['polar'][0], expected)

    def test_two_items_get_different_amplitude_profiles(self, recorded):
        """The whole point of the loop. A body that dropped the subscript would
        hand every item the same profile and the swept curve would go flat."""
        control = _control()
        pattern_pulse_pwr_replay(0, control, np.ones(NSLICES), {}, None, None, None, np.zeros(4), np.zeros(4))
        first = recorded['polar'][0].copy()
        pattern_pulse_pwr_replay(3, control, np.ones(NSLICES), {}, None, None, None, np.zeros(4), np.zeros(4))
        assert not np.array_equal(first, recorded['polar'][0])

    def test_the_phase_waveform_is_the_broadcast_one_unchanged(self, recorded):
        """`phi_profile` is fmaxnewton's output and is loop-invariant in the .m too."""
        phi_profile = np.full(NSLICES, np.pi / 4)
        pattern_pulse_pwr_replay(0, _control(), phi_profile, {}, None, None, None, np.zeros(4), np.zeros(4))
        assert recorded['polar'][1] is phi_profile

    def test_the_cartesian_pair_reaches_shaped_pulse_xy_in_order(self, recorded):
        """`[CLx,CLy]=polar2cartesian(...)` then `{CLx,CLy}` -- swapping them
        would rotate the whole pulse by ninety degrees."""
        pattern_pulse_pwr_replay(1, _control(), np.ones(NSLICES), {}, None, None, None, np.zeros(4), np.zeros(4))
        amp_profile = recorded['polar'][0]
        amplitudes = recorded['pulse'][3]
        assert np.array_equal(amplitudes[0], amp_profile * 2.0)
        assert np.array_equal(amplitudes[1], amp_profile * 3.0)

    def test_the_examples_own_power_level_is_still_a_sweep(self):
        """The premise, asserted against the example and not against the fixture.

        pattern_pulse_1.m sets `control.pwr_levels=2*pi*nutf_range`, a
        128-element sweep, and that is the only thing that makes the amplitude
        profile's subscript mean anything. If the example is ever reduced to one
        power level -- as pattern_pulse_2.m's is -- the subscript becomes a
        `TypeError` and this body has to change with it.
        """
        source = _example_source('pattern_pulse_1.py')
        assert "control['pwr_levels'] = 2 * np.pi * nutf_range" in source


class TestTheDriftIsUnperturbed:
    """The second .m difference from the sibling body."""

    def test_the_broadcast_hamiltonian_arrives_untouched(self, recorded):
        """pattern_pulse_1.m passes the bare `H`. pattern_pulse_2.m adds an
        offset term; if that term ever appeared here it would be wrong."""
        H = sps.eye(4, format='csc')
        pattern_pulse_pwr_replay(0, _control(), np.ones(NSLICES), {}, H, None, None, np.zeros(4), np.zeros(4))
        assert recorded['pulse'][1] is H

    def test_the_control_operators_are_the_broadcast_pair(self, recorded):
        Lx, Ly = sps.eye(4, format='csc'), 2 * sps.eye(4, format='csc')
        pattern_pulse_pwr_replay(0, _control(), np.ones(NSLICES), {}, None, Lx, Ly, np.zeros(4), np.zeros(4))
        controls = recorded['pulse'][2]
        assert controls[0] is Lx
        assert controls[1] is Ly

    def test_the_slice_grid_and_method_are_the_m_source_ones(self, recorded):
        control = _control()
        pattern_pulse_pwr_replay(0, control, np.ones(NSLICES), {}, None, None, None, np.zeros(4), np.zeros(4))
        assert recorded['pulse'][4] is control['pulse_dt']
        assert recorded['pulse'][6] == 'expv-pwc'

    @pytest.mark.parametrize('n', [0, 2, 3])
    def test_the_nth_starting_state_is_used(self, recorded, n):
        """`rho_init=control.rho_init{n}`, as in pattern_pulse_1.m.

        The example fills all 128 slots with the same `Sz`, so the fixture
        deliberately does not: each slot holds a distinct array and identity
        then pins the index. A fixture that copied the example would hold for a
        body hardcoded to `[0]`.
        """
        control = _control()
        # Premise: one object per slot, or the identity below holds for any index.
        assert len({id(state) for state in control['rho_init']}) == len(control['rho_init'])
        pattern_pulse_pwr_replay(n, control, np.ones(NSLICES), {}, None, None, None, np.zeros(4), np.zeros(4))
        assert recorded['pulse'][5] is control['rho_init'][n]


class TestTheProjections:
    """`X(n)=real(Sx'*rho); Z(n)=real(Sz'*rho)` -- a pair, in that order.

    `'` is MATLAB's CONJUGATE transpose, so every assertion here runs against
    the complex `RHO` and the complex `SX_STATE` / `SZ_STATE`, and compares
    against a number worked out by hand where those constants are defined. An
    assertion that recomputed `np.real(Sx.conj().T @ rho)` would restate the
    body and pass whatever the body did.
    """

    def test_the_pair_is_sx_then_sz(self, recorded):
        out = pattern_pulse_pwr_replay(0, _control(), np.ones(NSLICES), {}, None, None, None, SX_STATE, SZ_STATE)
        assert np.isclose(out[0], SX_PROJECTION)
        assert np.isclose(out[1], SZ_PROJECTION)
        assert out[0] != out[1]

    def test_the_detection_states_are_conjugated(self, recorded):
        """`Sx'`, not `Sx.'`. `np.vdot` conjugates its first argument, so it is
        an independent statement of the same thing rather than a restatement of
        the body's expression -- and the last two lines are the guard on the
        fixture: if `RHO` or the states ever go real again, the conjugation
        stops being observable and this test says so."""
        out = pattern_pulse_pwr_replay(0, _control(), np.ones(NSLICES), {}, None, None, None, SX_STATE, SZ_STATE)
        assert np.isclose(out[0], np.real(np.vdot(SX_STATE, RHO)))
        assert np.isclose(out[1], np.real(np.vdot(SZ_STATE, RHO)))
        assert not np.isclose(np.real(SX_STATE @ RHO), SX_PROJECTION)
        assert not np.isclose(np.real(SZ_STATE @ RHO), SZ_PROJECTION)

    def test_the_real_part_is_taken_and_not_the_modulus(self, recorded):
        """`real(...)`, not `abs(...)` and not the complex product. The last two
        lines are again the guard on the fixture: both projections must have a
        real part that differs from their modulus, or `abs()` would pass."""
        out = pattern_pulse_pwr_replay(0, _control(), np.ones(NSLICES), {}, None, None, None, SX_STATE, SZ_STATE)
        assert not np.iscomplexobj(np.asarray(out[0]))
        assert not np.iscomplexobj(np.asarray(out[1]))
        assert np.isclose(out[0], SX_PROJECTION)
        assert np.isclose(out[1], SZ_PROJECTION)
        assert not np.isclose(np.abs(np.vdot(SX_STATE, RHO)), SX_PROJECTION)
        assert not np.isclose(np.abs(np.vdot(SZ_STATE, RHO)), SZ_PROJECTION)

    def test_the_return_is_a_two_element_tuple(self, recorded):
        out = pattern_pulse_pwr_replay(0, _control(), np.ones(NSLICES), {}, None, None, None, np.zeros(4), np.zeros(4))
        assert isinstance(out, tuple)
        assert len(out) == 2

    def test_the_real_path_projections_store_as_scalars(self, real_system, monkeypatch):
        """The products the example stores, on the real path, reduced to scalars.

        pattern_pulse_1.m's parfor body is `X(n)=real(Sx'*rho);
        Z(n)=real(Sz'*rho);`: MATLAB forms two 1x1 products there and stores
        each in one element. Here the detection states are sparse columns and
        `shaped_pulse_xy` returns a dense one, so each product is a `(1, 1)`
        array, and the example's slice stores into its float64 preallocations
        refuse an array of that shape on every numpy release measured, 1.24.4
        to 2.4.3. So the body must hand back scalars, and the stores below are
        the example's own.

        Each stored value is compared with `np.vdot`, which conjugates its
        first argument and flattens both on its own, so it is not the body's
        expression restated.
        """
        final_states = []
        real_shaped_pulse_xy = module.shaped_pulse_xy

        def recording_shaped_pulse_xy(*args):
            answer = real_shaped_pulse_xy(*args)
            final_states.append(answer[0])
            return answer

        monkeypatch.setattr(module, 'shaped_pulse_xy', recording_shaped_pulse_xy)
        Sx, Sz = real_system['Sx'], real_system['Sz']
        projections = parfor(pattern_pulse_pwr_replay, range(2), real_system['broadcast'], serial=True)

        # Premise: sparse detection states, a dense column per item, (1, 1) products
        assert sps.issparse(Sx)
        assert sps.issparse(Sz)
        assert len(final_states) == 2
        for rho in final_states:
            assert isinstance(rho, np.ndarray)
            assert rho.shape == (Sx.shape[0], 1)
            assert (Sx.conj().T @ rho).shape == (1, 1)
            assert (Sz.conj().T @ rho).shape == (1, 1)

        # The example's own stores
        X, Z = np.zeros(2), np.zeros(2)
        X[:] = [projection[0] for projection in projections]
        Z[:] = [projection[1] for projection in projections]

        # Premise: the two power levels end apart, so a swapped pair would show
        expected_x = [np.real(np.vdot(Sx.toarray().ravel(), rho.ravel())) for rho in final_states]
        expected_z = [np.real(np.vdot(Sz.toarray().ravel(), rho.ravel())) for rho in final_states]
        assert abs(expected_x[0] - expected_x[1]) > 1e-3

        assert [np.ndim(value) for projection in projections for value in projection] == [0, 0, 0, 0]
        for k in range(2):
            assert X[k] == pytest.approx(expected_x[k], rel=1e-12, abs=1e-14)
            assert Z[k] == pytest.approx(expected_z[k], rel=1e-12, abs=1e-14)

    @pytest.mark.parametrize('two_column', ['Sx', 'Sz'])
    def test_a_non_column_projection_is_refused(self, monkeypatch, two_column):
        """A product of more than one element is refused, as MATLAB refuses it.

        `X(n)=...` and `Z(n)=...` each assign one element, and MATLAB errors
        when the right-hand side has two. Each reduction must raise too:
        `[0, 0]` would hand back the first element and say nothing. The
        parametrisation is what pins each projection on its own, because the
        pair is evaluated `Sx` first, so a lenient `Sz` reduction would never be
        reached while `Sx` raised.
        """
        rho = np.ones((4, 1), dtype=complex)
        monkeypatch.setattr(module, 'polar2cartesian', lambda r, p: (r, r, None, None, None, None, None, None))
        monkeypatch.setattr(module, 'shaped_pulse_xy', lambda *args: (rho, None, None))
        states = {'Sx': sps.csc_matrix(np.ones((4, 1))), 'Sz': sps.csc_matrix(np.ones((4, 1)))}
        states[two_column] = sps.csc_matrix(np.ones((4, 2)))

        # Premise: only the named state's product has more than one element
        assert {name: (detection.conj().T @ rho).shape for name, detection in states.items()} == {
            name: (2, 1) if name == two_column else (1, 1) for name in states
        }

        with pytest.raises(ValueError, match='size 1'):
            pattern_pulse_pwr_replay(0, _control(), np.ones(NSLICES), {}, None, None, None, states['Sx'], states['Sz'])


class TestTheCallSiteIsAnIndexAssign:
    """No accumulator in pattern_pulse_1.m's parfor, so no reduction here."""

    def test_the_plain_list_of_pairs_comes_back_in_item_order(self):
        blocks = [(float(n), -float(n)) for n in range(NLEVELS)]
        collected = parfor(_pair, range(len(blocks)), (blocks,), serial=True)
        assert [pair[0] for pair in collected] == [float(n) for n in range(NLEVELS)]
        assert [pair[1] for pair in collected] == [-float(n) for n in range(NLEVELS)]

    def test_the_preallocations_keep_their_dtype(self):
        """`X = np.zeros(128)` is float64 and the slice-assign keeps it.
        `X = np.array(...)` would let the dtype follow the results.

        This is a fact about numpy; the test below is what ties it to the
        example."""
        blocks = [(np.float32(1.5), np.float32(2.5)), (np.float32(3.5), np.float32(4.5))]
        projections = parfor(_pair, range(len(blocks)), (blocks,), serial=True)
        X, Z = np.zeros(2), np.zeros(2)
        X[:] = [projection[0] for projection in projections]
        Z[:] = [projection[1] for projection in projections]
        assert X.dtype == np.float64
        assert Z.dtype == np.float64
        assert np.array_equal(Z, np.array([2.5, 4.5]))

    def test_the_example_really_preallocates_and_slice_assigns(self):
        """The call site itself, since the stand-in body above cannot reach it.

        pattern_pulse_1.m rebinds `X=zeros(1,128); Z=zeros(1,128);` after the
        optimisation and index-assigns into them inside the parfor, so the
        Python keeps `X = np.zeros(128)` and `Z = np.zeros(128)` after the
        `fmaxnewton(` call, plus `X[:] = ...` and `Z[:] = ...`. The search for
        the preallocations starts after that call, because the target `Z` is
        built earlier with the same text. Rewriting either store as `X =
        np.array(parfor(...))` would make the dtype follow the body's return
        type and silently drop the float64 guarantee.
        """
        source = _example_source('pattern_pulse_1.py')
        after_optimiser = source.index('fmaxnewton(')
        assert 'X = np.zeros(128)' in source[after_optimiser:]
        assert 'Z = np.zeros(128)' in source[after_optimiser:]
        assert 'X[:] = [projection[0] for projection in projections]' in source
        assert 'Z[:] = [projection[1] for projection in projections]' in source
        assert 'reduction=' not in source
        assert 'initial=' not in source

        # The results take the target's own names, as the .m rebinds them
        assert re.search(r'\b[XZ]_result\b', source) is None

    def test_the_capture_names_the_replayed_projections(self):
        """The captured `X` and `Z` are the replayed projections, not the target.

        At the end of the .m function `X` and `Z` hold the results, because
        pattern_pulse_1.m rebinds them before the parfor fills them, so a
        capture there records the projections. The Python capture names the
        same two variables, so it records the projections only if the rebind
        comes after the `fmaxnewton(` call and both stores come before the
        capture.
        """
        source = _example_source('pattern_pulse_1.py')
        after_optimiser = source.index('fmaxnewton(')
        x_preallocation = source.index('X = np.zeros(128)', after_optimiser)
        z_preallocation = source.index('Z = np.zeros(128)', after_optimiser)
        x_store = source.index('X[:] = [projection[0] for projection in projections]')
        z_store = source.index('Z[:] = [projection[1] for projection in projections]')
        capture = source.index('spinach_capture(')
        assert after_optimiser < x_preallocation < x_store < capture
        assert after_optimiser < z_preallocation < z_store < capture
        assert source[capture:].splitlines()[0].endswith('X=X, Z=Z)')

    def test_an_initial_without_a_reduction_is_refused(self):
        """_grumble's rule, restated at the site it applies to: an index-assign
        takes neither kwarg."""
        with pytest.raises(ValueError, match='initial argument is meaningless'):
            parfor(_pair, range(2), ([(1.0, 2.0), (3.0, 4.0)],), serial=True, initial=(0.0, 0.0))


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError minutes into a simulation."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        names = list(inspect.signature(pattern_pulse_pwr_replay).parameters)
        assert names == ['n', 'control', 'phi_profile', 'spin_system', 'H', 'Lx', 'Ly', 'Sx', 'Sz']

    def test_the_module_does_not_reach_for_the_siblings_names(self):
        """One function per distinct .m loop-body text. `toff_range` is the
        sibling body's parameter and `evolution` the drift bodies' callee.

        The first assertion is on what this module DEFINES, not on what its
        namespace merely contains -- membership of a name the test file has
        already imported cannot fail.
        """
        defined = sorted(
            name
            for name, value in vars(module).items()
            if callable(value) and getattr(value, '__module__', None) == module.__name__
        )
        assert defined == ['pattern_pulse_pwr_replay']
        assert 'evolution' not in vars(module)
        assert 'toff_range' not in inspect.signature(pattern_pulse_pwr_replay).parameters
