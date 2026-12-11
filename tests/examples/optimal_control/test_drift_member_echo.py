"""Contract tests for examples/optimal_control/drift_member_echo.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and pickle
cannot find it. So the first property that matters is not what the body
computes -- `shaped_pulse_xy()` and `evolution()` are tested elsewhere, and
running them on 100 drift generators would cost minutes per case -- but that
the body and everything the call site broadcasts to it **survive the transport
parfor needs**.

The second property is the pair. static_powder_control.m's two `evolution`
calls accumulate TWO 500-element trajectories that are never combined, so this
body returns a pair and the call site folds both halves. `operator.add` is the
trap: on two tuples it CONCATENATES, so a site that used it would end with a
202-element tuple instead of two vectors, silently. The pairwise fold is
asserted against the serial accumulation and `operator.add` is shown to be
wrong for it.

The third property is what separates this body from `drift_member_fidelity`:
static_powder_control.m names the literal `{Dx,Dy}` where mas_powder_control.m
passes `control.operators`, and this body runs `evolution` twice where that one
projects a single scalar.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast the example builds pickles too;
- the control operators arrive as the literal pair, not through `control`;
- the item is one member's entry of the drift ensemble, its first element
  reaches `shaped_pulse_xy`, BOTH `evolution` calls get that same drift, as in
  static_powder_control.m, and the body reads no drift from `control`;
- the first `evolution` propagates the pulsed state and the second the
  target itself, with `rho_targ` as the coil of both -- the asymmetry that
  makes one trajectory the echo and the other the ideal FID;
- the timestep, step count and output mode are the .m's;
- the pairwise fold reproduces the serial `+=` accumulation exactly, in item
  order, and keeps the complex preallocation;
- `operator.add` would concatenate instead, so it is not interchangeable;
- the example's own call site really does pass both `reduction=` and
  `initial=`, and really does add the halves elementwise -- `_pair_add` below
  is only a picklable stand-in for the lambda written at that site, so
  something has to pin the site itself;
- a lambda written in the body's place is still refused -- the guard on the
  premise.

This body has no projection, so it has no conjugate transpose to lose: the
`coil'*rho` of static_powder_control.m's accumulation happens inside
`evolution()`, which has its own tests. What is asserted here instead is that
the pulsed state reaches `evolution()` untransformed, and the stand-in `rho` is
complex so that a body which conjugated it in passing would be caught by value
as well as by identity.

Coverage: the transport contract, the two-output shape and the
pairwise reduction.
"""

from __future__ import annotations

import inspect
import operator
import pickle
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sps

from conftest import needs_a_pool
from spintropy import parfor
from spintropy.examples.optimal_control import drift_member_echo as module
from spintropy.examples.optimal_control.drift_member_echo import drift_member_echo
from spintropy.kernel.utilities import parallel

#: The .m's own numbers, from the two evolution calls of static_powder_control.m.
TIMESTEP = 0.5e-6
NSTEPS = 499

#: The stand-in pulsed state, COMPLEX because the production one is: `step()`
#: densifies to a complex column. This body must hand it to `evolution()`
#: exactly as it came, so a conjugation in passing shows up as a wrong value.
RHO = np.array([1.0 + 0.5j, 2.0 - 0.5j, 3.0 + 0.25j, 4.0 + 2.0j])


def _pair(n, blocks):
    """Stand-in body: returns the pair of this item's contributions."""
    return blocks[n]


def _pair_add(accumulator, item):
    """The call site's fold, as a picklable function so it can be reused here."""
    return (accumulator[0] + item[0], accumulator[1] + item[1])


def _example_source(filename):
    """The text of an example beside the body, read without importing it.

    Importing `static_powder_control` would pull in matplotlib and define
    nothing this file needs. The example is a sibling of the body module, so
    its path comes from `module.__file__`.
    """
    return Path(module.__file__).with_name(filename).read_text()


@pytest.fixture
def recorded(monkeypatch):
    """Run the body with `shaped_pulse_xy` and `evolution` replaced.

    Records every call, and hands back trajectories short enough to check
    by eye.
    """

    seen: dict = {'evolution': []}
    rho = RHO

    def fake_shaped_pulse_xy(spin_system, drift, controls, amplitudes, slice_durs, rho_in, method):
        seen['pulse'] = (spin_system, drift, controls, amplitudes, slice_durs, rho_in, method)
        return rho, None, None

    def fake_evolution(spin_system, L, coil, rho_in, timestep, nsteps, output):
        seen['evolution'].append((spin_system, L, coil, rho_in, timestep, nsteps, output))
        return np.full(4, float(len(seen['evolution'])), dtype=complex)

    monkeypatch.setattr(module, 'shaped_pulse_xy', fake_shaped_pulse_xy)
    monkeypatch.setattr(module, 'evolution', fake_evolution)

    seen['rho'] = rho
    return seen


def _control():
    """The field of the example's control structure that every member reads."""
    return {'pulse_dt': 2e-6 * np.ones(100)}


def _drifts(ndrifts=3):
    """A drift ensemble in the example's layout: one single-element list per member."""
    return [[np.full((2, 2), float(n))] for n in range(ndrifts)]


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(drift_member_echo)) is drift_member_echo

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert drift_member_echo.__qualname__ == 'drift_member_echo'
        assert drift_member_echo.__closure__ is None

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The exact tuple static_powder_control.py hands parfor, minus the heavy parts."""
        broadcast = (
            {'bas': {'formalism': 'sphten-liouv'}},
            _control(),
            np.eye(2),
            2 * np.eye(2),
            np.ones(100),
            np.zeros(100),
            sps.csc_matrix((4, 1)),
            sps.csc_matrix((4, 1)),
        )
        assert parallel._refuse_unpicklable(drift_member_echo, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast: tuple = (
            {},
            _control(),
            np.eye(2),
            2 * np.eye(2),
            np.ones(100),
            np.zeros(100),
            lambda spin_system: None,
            None,
        )
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(drift_member_echo, broadcast)
        assert 'functools.partial' in str(caught.value)


class TestTheControlOperatorsAreTheLiteralPair:
    """The split from drift_member_fidelity lives here."""

    def test_the_operators_are_the_broadcast_matrices_and_not_control(self, recorded):
        """static_powder_control.m spells `{Dx,Dy}`. The example ALSO holds
        control['operators'] = [Dx, Dy], so reaching them through `control`
        would compute the same numbers and would erase the textual difference
        that keeps this body separate from mas_powder_control's.
        """
        control = {**_control(), 'operators': [np.eye(2), 2 * np.eye(2)]}
        Dx, Dy = np.eye(2), 2 * np.eye(2)
        drift_member_echo(_drifts()[0], {}, control, Dx, Dy, np.ones(100), np.zeros(100), None, np.zeros(4))
        controls = recorded['pulse'][2]
        assert controls[0] is Dx
        assert controls[1] is Dy
        assert controls is not control['operators']

    def test_the_waveform_is_the_broadcast_pair(self, recorded):
        """static_powder_control.m builds CLx/CLy BEFORE the parfor, so
        both are loop-invariant and neither is rebuilt in the body."""
        CLx, CLy = np.ones(100), np.zeros(100)
        drift_member_echo(_drifts()[0], {}, _control(), np.eye(2), 2 * np.eye(2), CLx, CLy, None, np.zeros(4))
        amplitudes = recorded['pulse'][3]
        assert amplitudes[0] is CLx
        assert amplitudes[1] is CLy

    def test_the_slice_grid_and_method_are_the_m_source_ones(self, recorded):
        control = _control()
        drift_member_echo(
            _drifts()[0], {}, control, np.eye(2), 2 * np.eye(2), np.ones(100), np.zeros(100), None, np.zeros(4)
        )
        assert recorded['pulse'][4] is control['pulse_dt']
        assert recorded['pulse'][6] == 'expv-pwc'


class TestTheTwoEvolutionCalls:
    """The asymmetry of static_powder_control.m's two evolution calls is the physics."""

    def test_the_pulse_and_both_calls_receive_the_first_element_of_the_item(self, recorded):
        drifts = _drifts()
        drift_member_echo(
            drifts[2], {}, _control(), np.eye(2), 2 * np.eye(2), np.ones(100), np.zeros(100), None, np.zeros(4)
        )
        assert recorded['pulse'][1] is drifts[2][0]
        assert recorded['evolution'][0][1] is drifts[2][0]
        assert recorded['evolution'][1][1] is drifts[2][0]

    def test_the_body_reads_no_drift_from_control(self, recorded):
        """The drift comes from the item alone: a `control` that still carried an
        ensemble would not be read, so the loop has no reason to broadcast one."""
        drifts = _drifts()
        decoys = [[np.full((2, 2), -1.0)] for _ in drifts]
        control = {**_control(), 'drifts': decoys}
        drift_member_echo(drifts[1], {}, control, np.eye(2), 2 * np.eye(2), np.ones(100), np.zeros(100), None, None)
        assert recorded['pulse'][1] is drifts[1][0]
        assert [call[1] for call in recorded['evolution']] == [drifts[1][0]] * 2

    def test_the_first_call_propagates_the_pulsed_state(self, recorded):
        """Untransformed, and asserted by value as well as by identity: the
        conjugation of static_powder_control.m's `coil'*rho` lives inside `evolution()`,
        so a body that conjugated `rho` on the way in would be wrong twice."""
        rho_targ = np.zeros(4)
        drift_member_echo(
            _drifts()[0], {}, _control(), np.eye(2), 2 * np.eye(2), np.ones(100), np.zeros(100), None, rho_targ
        )
        assert recorded['evolution'][0][3] is recorded['rho']
        assert np.array_equal(recorded['evolution'][0][3], RHO)
        assert not np.array_equal(recorded['evolution'][0][3], RHO.conj())

    def test_the_second_call_propagates_the_target_itself(self, recorded):
        """`evolution(...,rho_targ,rho_targ,...)` -- the ideal FID. It reads like
        a copy-paste slip and it is the point of the example."""
        rho_targ = np.zeros(4)
        drift_member_echo(
            _drifts()[0], {}, _control(), np.eye(2), 2 * np.eye(2), np.ones(100), np.zeros(100), None, rho_targ
        )
        assert recorded['evolution'][1][3] is rho_targ
        assert recorded['evolution'][1][3] is not recorded['rho']

    def test_the_target_is_the_coil_of_both_calls(self, recorded):
        rho_targ = np.zeros(4)
        drift_member_echo(
            _drifts()[0], {}, _control(), np.eye(2), 2 * np.eye(2), np.ones(100), np.zeros(100), None, rho_targ
        )
        assert recorded['evolution'][0][2] is rho_targ
        assert recorded['evolution'][1][2] is rho_targ

    def test_the_timestep_step_count_and_mode_are_the_m_source_ones(self, recorded):
        drift_member_echo(
            _drifts()[0], {}, _control(), np.eye(2), 2 * np.eye(2), np.ones(100), np.zeros(100), None, np.zeros(4)
        )
        for call in recorded['evolution']:
            assert call[4] == TIMESTEP
            assert call[5] == NSTEPS
            assert call[6] == 'observable'

    def test_evolution_is_called_exactly_twice(self, recorded):
        drift_member_echo(
            _drifts()[0], {}, _control(), np.eye(2), 2 * np.eye(2), np.ones(100), np.zeros(100), None, np.zeros(4)
        )
        assert len(recorded['evolution']) == 2

    def test_the_return_is_the_pair_in_optim_then_ideal_order(self, recorded):
        """The call site unpacks `fid_optim, fid_ideal`; swapping them would put
        the echo where the ideal FID belongs and still plot."""
        out = drift_member_echo(
            _drifts()[0], {}, _control(), np.eye(2), 2 * np.eye(2), np.ones(100), np.zeros(100), None, np.zeros(4)
        )
        assert isinstance(out, tuple)
        assert len(out) == 2
        assert np.array_equal(out[0], np.full(4, 1.0, dtype=complex))
        assert np.array_equal(out[1], np.full(4, 2.0, dtype=complex))


class TestThePairwiseReduction:
    """`reduction=lambda a, b: (a[0]+b[0], a[1]+b[1])`, and why not operator.add."""

    def test_the_fold_reproduces_the_serial_accumulation(self):
        blocks = [(np.full(4, n + 1, dtype=complex), np.full(4, -(n + 1), dtype=complex)) for n in range(5)]
        fid_optim = np.zeros(4, dtype=complex)
        fid_ideal = np.zeros(4, dtype=complex)

        optim, ideal = fid_optim, fid_ideal
        for optim_n, ideal_n in blocks:
            optim = optim + optim_n
            ideal = ideal + ideal_n

        folded = parfor(
            _pair, range(len(blocks)), (blocks,), serial=True, reduction=_pair_add, initial=(fid_optim, fid_ideal)
        )
        assert np.array_equal(folded[0], optim)
        assert np.array_equal(folded[1], ideal)

    def test_operator_add_would_concatenate_instead(self):
        """The trap. On two tuples `operator.add` builds a longer tuple, so the
        accumulator would grow by two entries per item and the example would end
        with a 2 + 2N element tuple rather than two vectors."""
        blocks = [(np.ones(4, dtype=complex), np.ones(4, dtype=complex)) for _ in range(3)]
        wrong = parfor(
            _pair,
            range(len(blocks)),
            (blocks,),
            serial=True,
            reduction=operator.add,
            initial=(np.zeros(4, dtype=complex), np.zeros(4, dtype=complex)),
        )
        assert len(wrong) == 8

    def test_the_preallocations_are_not_mutated_by_the_fold(self):
        """`initial` holds the example's own two arrays; damaging them would
        silently double-count on a second call."""
        blocks = [(np.ones(4, dtype=complex), np.ones(4, dtype=complex)) for _ in range(4)]
        fid_optim = np.zeros(4, dtype=complex)
        fid_ideal = np.zeros(4, dtype=complex)
        parfor(_pair, range(len(blocks)), (blocks,), serial=True, reduction=_pair_add, initial=(fid_optim, fid_ideal))
        assert np.array_equal(fid_optim, np.zeros(4, dtype=complex))
        assert np.array_equal(fid_ideal, np.zeros(4, dtype=complex))

    def test_both_accumulators_stay_complex(self):
        """`zeros([500 1],'like',1i)` is complex, and the example takes
        real(fid_optim) and an fft of both. A real accumulator would throw the
        phase away."""
        blocks = [(np.full(4, 1j), np.full(4, -1j)) for _ in range(3)]
        folded = parfor(
            _pair,
            range(len(blocks)),
            (blocks,),
            serial=True,
            reduction=_pair_add,
            initial=(np.zeros(4, dtype=complex), np.zeros(4, dtype=complex)),
        )
        assert np.iscomplexobj(folded[0])
        assert np.iscomplexobj(folded[1])
        assert np.array_equal(np.imag(folded[0]), np.full(4, 3.0))

    def test_the_one_dimensional_seed_is_what_keeps_the_sum_one_dimensional(self):
        """The .m preallocates a `(500, 1)` column; today's Python is 1-D. Seeding
        from a column would broadcast every add to `(500, 500)`."""
        blocks = [(np.ones(4, dtype=complex), np.ones(4, dtype=complex)) for _ in range(2)]
        folded = parfor(
            _pair,
            range(len(blocks)),
            (blocks,),
            serial=True,
            reduction=_pair_add,
            initial=(np.zeros(4, dtype=complex), np.zeros(4, dtype=complex)),
        )
        assert folded[0].shape == (4,)
        column = parfor(
            _pair,
            range(len(blocks)),
            (blocks,),
            serial=True,
            reduction=_pair_add,
            initial=(np.zeros((4, 1), dtype=complex), np.zeros((4, 1), dtype=complex)),
        )
        assert column[0].shape == (4, 4)

    def test_the_example_really_folds_pairwise_with_a_seeded_reduction(self):
        """The call site itself, since `_pair_add` above is only a stand-in for
        the lambda written there.

        static_powder_control.m accumulates two 500-point vectors that are never
        combined, so the Python must pass BOTH `reduction=` and `initial=`, and
        the reduction must add the halves elementwise. Reaching for
        `operator.add` instead is the trap the test above measures, and this is
        what says the example did not fall into it.
        """
        source = _example_source('static_powder_control.py')
        assert 'fid_optim = np.zeros(500, dtype=complex)' in source
        assert 'fid_ideal = np.zeros(500, dtype=complex)' in source
        assert 'fid_optim, fid_ideal = parfor(' in source
        assert 'reduction=lambda accumulator, item: (accumulator[0] + item[0], accumulator[1] + item[1])' in source
        assert 'initial=(fid_optim, fid_ideal),' in source
        assert 'operator.add' not in source

    @needs_a_pool
    def test_both_paths_fold_to_the_same_pair(self):
        """Item-order folding, so the two paths agree exactly, not approximately."""
        blocks = [(np.full(4, 1 / (n + 3), dtype=complex), np.full(4, 1 / (n + 7), dtype=complex)) for n in range(6)]
        initial = (np.zeros(4, dtype=complex), np.zeros(4, dtype=complex))
        serial = parfor(_pair, range(len(blocks)), (blocks,), serial=True, reduction=_pair_add, initial=initial)
        concurrent = parfor(_pair, range(len(blocks)), (blocks,), serial=False, reduction=_pair_add, initial=initial)
        assert np.array_equal(serial[0], concurrent[0])
        assert np.array_equal(serial[1], concurrent[1])


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError minutes into a simulation."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        names = list(inspect.signature(drift_member_echo).parameters)
        assert names == ['member_drifts', 'spin_system', 'control', 'Dx', 'Dy', 'CLx', 'CLy', 'rho_init', 'rho_targ']

    def test_the_module_defines_exactly_one_function(self):
        """One function per distinct .m loop-body text, and no accidental import
        of polar2cartesian -- that is the pattern_pulse bodies' callee.

        The assertion is on what this module DEFINES, not on what its namespace
        merely contains: `evolution` and `shaped_pulse_xy` are public callables
        in here too, so membership of a name the test file has already imported
        cannot fail.
        """
        defined = sorted(
            name
            for name, value in vars(module).items()
            if callable(value) and getattr(value, '__module__', None) == module.__name__
        )
        assert defined == ['drift_member_echo']
        assert 'polar2cartesian' not in vars(module)
