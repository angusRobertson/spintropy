"""Contract tests for examples/optimal_control/drift_member_fidelity.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and pickle
cannot find it. So the first property that matters is not what the body
computes -- `shaped_pulse_xy()` is tested elsewhere, and running it on 100
Fokker-Planck drift generators would cost hours -- but that the body and
everything the call site broadcasts to it **survive the transport parfor
needs**.

The second property is what separates this body from `drift_member_echo`:
mas_powder_control.m passes `control.operators` to `shaped_pulse_xy` where
static_powder_control.m names the literal `{Dx,Dy}`, and mas_powder_control.m
projects ONE scalar where static_powder_control.m accumulates TWO 500-element
trajectories with `evolution`. A body that quietly acquired either of the other
file's habits would be wrong, so the operator argument and the single return
are asserted directly, with `shaped_pulse_xy` replaced by a stand-in. One test
runs the real `shaped_pulse_xy`, on a 12-dimensional state, because the shape
of the product the example stores comes from that path and from no stand-in.

The projection fixtures are COMPLEX on purpose. mas_powder_control.m's parfor
body is `fid(n)=real(rho_targ'*rho)`, and `'` is the CONJUGATE transpose;
against a real `rho`, dropping that conjugation changes no number, and neither
does taking `abs()` in place of `real()`.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast the example builds pickles too;
- `control['operators']` reaches `shaped_pulse_xy` as ONE argument, unpacked
  by nobody, as mas_powder_control.m passes it;
- the item is one member's entry of the drift ensemble, its first element is
  what reaches `shaped_pulse_xy`, and the body reads no drift from `control`;
- the waveform is the broadcast pair, identical at every item, because
  mas_powder_control.m builds it before the loop;
- the body returns exactly `real(rho_targ' * rho)` -- one value, no pair, with
  the target state CONJUGATED and the real part taken rather than the modulus,
  each against a complex `rho` and a complex target and each compared with a
  value worked out by hand rather than by restating the body's expression;
- the call site is an index-assign, so it passes neither `reduction=` nor
  `initial=`, and `initial=` alone is still refused -- and the example really
  does slice-assign into its preallocation;
- on the real path the target is a sparse column and the final state a dense
  one, so the product is a `(1, 1)` array, and the body reduces it to a scalar
  that the example's slice store accepts; a product of more than one element
  is refused, as MATLAB refuses to assign one to `fid(n)`, where `[0, 0]` would
  take its first element silently.

Coverage: the transport contract, the operator argument and the scalar
projection.
"""

from __future__ import annotations

import inspect
import pickle
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sps
from scipy.sparse.linalg import norm as spnorm

from spintropy import assume, basis, create, hamiltonian, operator, parfor, state
from spintropy.examples.optimal_control import drift_member_fidelity as module
from spintropy.examples.optimal_control.drift_member_fidelity import drift_member_fidelity
from spintropy.kernel.utilities import parallel

#: The stand-in final state, COMPLEX because the production one is: `step()`
#: densifies to a complex column. A real `rho` hides both the conjugation in
#: `real(rho_targ'*rho)` and the difference between `real()` and `abs()`.
RHO = np.array([1.0 + 0.5j, 2.0 - 0.5j, 3.0 + 0.25j, 4.0 + 2.0j])

#: A target state with a nonzero imaginary part, and the fidelity it gives:
#: conj(1+2i)*(1+0.5i) + conj(3-1i)*(4+2i) = (2 - 1.5i) + (10 + 10i) = 12 + 8.5i,
#: so the real part is 12.0. Drop the conjugation and
#: (1+2i)(1+0.5i) + (3-1i)(4+2i) = 14 + 4.5i gives 14.0; take the modulus
#: instead of the real part and |12 + 8.5i| gives 14.705...
RHO_TARG = np.array([1.0 + 2.0j, 0.0, 0.0, 3.0 - 1.0j])
FIDELITY = 12.0


def _pick(n, values):
    """Stand-in body: the same call shape, without a simulation."""
    return values[n]


def _example_source(filename):
    """The text of an example beside the body, read without importing it.

    Importing `mas_powder_control` would pull in matplotlib and define nothing
    this file needs. The example is a sibling of the body module, so its path
    comes from `module.__file__`.
    """
    return Path(module.__file__).with_name(filename).read_text()


@pytest.fixture
def recorded(monkeypatch):
    """Run the body with `shaped_pulse_xy` replaced.

    Records what the stand-in was handed and hands back a `rho` short
    enough that the projection is checkable by eye.
    """

    seen = {}
    rho = RHO

    def fake_shaped_pulse_xy(spin_system, drift, controls, amplitudes, slice_durs, rho_in, method):
        seen['pulse'] = (spin_system, drift, controls, amplitudes, slice_durs, rho_in, method)
        return rho, None, None

    monkeypatch.setattr(module, 'shaped_pulse_xy', fake_shaped_pulse_xy)

    seen['rho'] = rho
    return seen


def _control():
    """The fields of the example's control structure that every member reads."""
    return {
        'operators': [np.eye(2), 2 * np.eye(2)],
        'pulse_dt': 0.5e-6 * np.ones(100),
    }


def _drifts(ndrifts=3):
    """A drift ensemble in the example's layout: one single-element list per member."""
    return [[np.full((2, 2), float(n))] for n in range(ndrifts)]


@pytest.fixture(scope='module')
def real_system():
    """A small system whose states are built the way mas_powder_control builds them.

    One 13C at 0 ppm in sphten-liouv has four states. Each is tensored with a
    three-point classical space, as the example does with the dimension
    `drifts()` returns: the initial and target states are
    `sps.kron(np.ones((3, 1)), state(...))` normalised, a sparse column of
    twelve, and the drifts and the control operators are
    `sps.kron(sps.eye(3), ...)`. The waveform has the example's 100 slices of
    0.5 us. The second drift carries a resonance offset, so that the two items
    end in different states and the item-by-item comparison can tell them
    apart.

    `SPINTROPY_SERIAL=1` is held for the whole module, so that no kernel call
    made here builds a session pool.
    """
    patcher = pytest.MonkeyPatch()
    try:
        patcher.setenv('SPINTROPY_SERIAL', '1')

        # The spin system
        spin_system = create({'magnet': 28.18, 'isotopes': ['13C'], 'output': 'hush'}, {'zeeman': {'scalar': [0]}})
        spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})

        # Initial and target states, as the example forms them
        space_part = np.ones((3, 1))
        rho_init = sps.kron(space_part, state(spin_system, 'Lz', '13C'))
        rho_init = rho_init / spnorm(rho_init)
        rho_targ = sps.kron(space_part, state(spin_system, 'Ly', '13C'))
        rho_targ = rho_targ / spnorm(rho_targ)

        # Drifts and control operators on the same space
        H, _ = hamiltonian(assume(spin_system, 'nmr'))
        Lx = operator(spin_system, 'Lx', '13C')
        Ly = operator(spin_system, 'Ly', '13C')
        Lz = operator(spin_system, 'Lz', '13C')
        space_part_eye = sps.eye(3)
        drift_ensemble = [[sps.kron(space_part_eye, H)], [sps.kron(space_part_eye, H + 2 * np.pi * 2e4 * Lz)]]
        control = {
            'operators': [sps.kron(space_part_eye, Lx), sps.kron(space_part_eye, Ly)],
            'pulse_dt': 0.5e-6 * np.ones(100),
        }

        # A fixed Cartesian waveform
        pulse = (np.pi / 2) * np.ones(100) + np.linspace(0, 1, 100)
        pulse_x = 2 * np.pi * 1.2e5 * np.cos(pulse)
        pulse_y = 2 * np.pi * 1.2e5 * np.sin(pulse)

        yield {
            'rho_targ': rho_targ,
            'drifts': drift_ensemble,
            'broadcast': (spin_system, control, pulse_x, pulse_y, rho_init, rho_targ),
        }
    finally:
        patcher.undo()


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(drift_member_fidelity)) is drift_member_fidelity

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert drift_member_fidelity.__qualname__ == 'drift_member_fidelity'
        assert drift_member_fidelity.__closure__ is None

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The exact tuple mas_powder_control.py hands parfor, minus the heavy parts."""
        broadcast = (
            {'bas': {'formalism': 'sphten-liouv'}},
            _control(),
            np.ones(100),
            np.zeros(100),
            sps.csc_matrix((4, 1)),
            sps.csc_matrix((4, 1)),
        )
        assert parallel._refuse_unpicklable(drift_member_fidelity, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast: tuple = ({}, _control(), np.ones(100), np.zeros(100), lambda spin_system: None, None)
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(drift_member_fidelity, broadcast)
        assert 'functools.partial' in str(caught.value)


class TestTheControlOperatorsArePassedAsTheMWritesThem:
    """The split from drift_member_echo lives here."""

    def test_the_operators_arrive_as_one_argument(self, recorded):
        """mas_powder_control.m passes `control.operators`, not `{Lx,Ly}`.

        Its sibling static_powder_control.m spells the literal pair, and
        that textual difference is one of the two reasons the two bodies are
        separate files.
        """
        control = _control()
        drift_member_fidelity(_drifts()[0], {}, control, np.ones(100), np.zeros(100), None, np.zeros(4))
        assert recorded['pulse'][2] is control['operators']

    def test_the_waveform_arrives_as_the_broadcast_pair(self, recorded):
        """mas_powder_control.m builds pulse_x/pulse_y BEFORE the parfor,
        so both are loop-invariant and neither is rebuilt in the body."""
        pulse_x, pulse_y = np.ones(100), np.zeros(100)
        drift_member_fidelity(_drifts()[0], {}, _control(), pulse_x, pulse_y, None, np.zeros(4))
        amplitudes = recorded['pulse'][3]
        assert amplitudes[0] is pulse_x
        assert amplitudes[1] is pulse_y

    def test_the_slice_grid_and_method_are_the_m_source_ones(self, recorded):
        control = _control()
        drift_member_fidelity(_drifts()[0], {}, control, np.ones(100), np.zeros(100), None, np.zeros(4))
        assert recorded['pulse'][4] is control['pulse_dt']
        assert recorded['pulse'][6] == 'expv-pwc'

    def test_the_spin_system_and_initial_state_pass_straight_through(self, recorded):
        spin_system = {'bas': {'formalism': 'sphten-liouv'}}
        rho_init = np.array([1.0, 0.0, 0.0, 0.0])
        drift_member_fidelity(_drifts()[0], spin_system, _control(), np.ones(100), np.zeros(100), rho_init, np.zeros(4))
        assert recorded['pulse'][0] is spin_system
        assert recorded['pulse'][5] is rho_init


class TestTheItemIsTheMembersDrift:
    """`control.drifts{n}{1}` -- the item is member n's entry, and the body takes its first element."""

    @pytest.mark.parametrize('n', [0, 1, 2])
    def test_the_first_element_of_the_item_reaches_shaped_pulse_xy(self, recorded, n):
        drifts = _drifts()
        drift_member_fidelity(drifts[n], {}, _control(), np.ones(100), np.zeros(100), None, np.zeros(4))
        assert recorded['pulse'][1] is drifts[n][0]

    def test_the_inner_cell_is_indexed_not_passed_whole(self, recorded):
        """`{n}{1}` is two subscripts. Passing the member's entry whole would hand
        shaped_pulse_xy a list where it wants a matrix."""
        drift_member_fidelity(_drifts()[1], {}, _control(), np.ones(100), np.zeros(100), None, np.zeros(4))
        assert not isinstance(recorded['pulse'][1], list)

    def test_the_body_reads_no_drift_from_control(self, recorded):
        """The drift comes from the item alone: a `control` that still carried an
        ensemble would not be read, so the loop has no reason to broadcast one."""
        drifts = _drifts()
        decoys = [[np.full((2, 2), -1.0)] for _ in drifts]
        control = {**_control(), 'drifts': decoys}
        drift_member_fidelity(drifts[2], {}, control, np.ones(100), np.zeros(100), None, np.zeros(4))
        assert recorded['pulse'][1] is drifts[2][0]


class TestTheProjection:
    """`fid(n)=real(rho_targ'*rho)` -- one value per item, no pair.

    `'` is MATLAB's CONJUGATE transpose, so every assertion here runs against
    the complex `RHO` and the complex `RHO_TARG`, and compares against a number
    worked out by hand where those constants are defined. An assertion that
    recomputed `np.real(rho_targ.conj().T @ rho)` would restate the body and
    pass whatever the body did.
    """

    def test_the_return_is_the_real_projection(self, recorded):
        out = drift_member_fidelity(_drifts()[0], {}, _control(), np.ones(100), np.zeros(100), None, RHO_TARG)
        assert np.isclose(out, FIDELITY)

    def test_the_target_state_is_conjugated(self, recorded):
        """`rho_targ'`, not `rho_targ.'`. `np.vdot` conjugates its first
        argument, so it is an independent statement of the same thing rather
        than a restatement of the body's expression -- and the last line is the
        guard on the fixture: if `RHO` or `RHO_TARG` ever go real again, the
        conjugation stops being observable and this test says so."""
        out = drift_member_fidelity(_drifts()[0], {}, _control(), np.ones(100), np.zeros(100), None, RHO_TARG)
        assert np.isclose(out, np.real(np.vdot(RHO_TARG, RHO)))
        assert not np.isclose(np.real(RHO_TARG @ RHO), FIDELITY)

    def test_the_real_part_is_taken_and_not_the_modulus(self, recorded):
        """`real(...)`, not `abs(...)` and not the complex product. The last
        line is again the guard on the fixture: the fidelity's real part must
        differ from its modulus, or `abs()` would pass."""
        out = drift_member_fidelity(_drifts()[0], {}, _control(), np.ones(100), np.zeros(100), None, RHO_TARG)
        assert not np.iscomplexobj(np.asarray(out))
        assert np.isclose(out, FIDELITY)
        assert not np.isclose(np.abs(np.vdot(RHO_TARG, RHO)), FIDELITY)

    def test_the_body_returns_one_value_and_not_a_pair(self, recorded):
        """static_powder_control's body returns a pair; this one must not, or the
        call site's `fid[:] = parfor(...)` would receive a list of tuples."""
        out = drift_member_fidelity(_drifts()[0], {}, _control(), np.ones(100), np.zeros(100), None, np.zeros(4))
        assert not isinstance(out, tuple)

    def test_the_real_path_projection_stores_as_a_scalar(self, real_system, monkeypatch):
        """The product the example stores, on the real path, reduced to a scalar.

        mas_powder_control.m's parfor body is `fid(n)=real(rho_targ'*rho);`:
        MATLAB forms a 1x1 there and stores it in one element. Here the target
        is a sparse column and `shaped_pulse_xy` returns a dense one, so the
        product is a `(1, 1)` array, and the example's slice store into its
        float64 preallocation refuses an array of that shape on every numpy
        release measured, 1.24.4 to 2.4.3. So the body must hand back a scalar,
        and the store below is the example's own.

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
        rho_targ = real_system['rho_targ']
        returns = parfor(drift_member_fidelity, real_system['drifts'], real_system['broadcast'], serial=True)

        # Premise: a sparse target, a dense column per item, and a (1, 1) product
        assert sps.issparse(rho_targ)
        assert len(final_states) == 2
        for rho in final_states:
            assert isinstance(rho, np.ndarray)
            assert rho.shape == (rho_targ.shape[0], 1)
            assert (rho_targ.conj().T @ rho).shape == (1, 1)

        # The example's own store
        fid = np.zeros(2)
        fid[:] = returns

        # Premise: the two items end apart, so a swapped pair would show
        expected = [np.real(np.vdot(rho_targ.toarray().ravel(), rho.ravel())) for rho in final_states]
        assert abs(expected[0] - expected[1]) > 1e-3

        assert [np.ndim(value) for value in returns] == [0, 0]
        assert fid[0] == pytest.approx(expected[0], rel=1e-12, abs=1e-14)
        assert fid[1] == pytest.approx(expected[1], rel=1e-12, abs=1e-14)

    def test_a_stack_of_final_states_is_refused(self, monkeypatch):
        """A product of more than one element is refused, as MATLAB refuses it.

        `fid(n)=...` assigns one element, and MATLAB errors when the right-hand
        side has two. The body's reduction must raise too: `[0, 0]` would hand
        back the first element and say nothing.
        """
        stack = np.ones((4, 2), dtype=complex)
        monkeypatch.setattr(module, 'shaped_pulse_xy', lambda *args: (stack, None, None))
        rho_targ = sps.csc_matrix(np.ones((4, 1)))

        # Premise: the product has two elements
        assert (rho_targ.conj().T @ stack).shape == (1, 2)

        with pytest.raises(ValueError, match='size 1'):
            drift_member_fidelity(_drifts()[0], {}, _control(), np.ones(100), np.zeros(100), None, rho_targ)


class TestTheCallSiteIsAnIndexAssign:
    """No accumulator in mas_powder_control.m's parfor, so no reduction here."""

    def test_the_plain_list_comes_back_in_item_order(self):
        values = [3.0, 1.0, 2.0, 5.0]
        collected = parfor(_pick, range(len(values)), (values,), serial=True)
        assert collected == values

    def test_the_preallocation_keeps_its_dtype(self):
        """`fid = np.zeros(len(control['drifts']))` is float64 and
        `fid[:] = parfor(...)` keeps it. `np.array(parfor(...))` would let the
        dtype follow the results.

        This is a fact about numpy; the test below is what ties it to the
        example."""
        values = [np.float32(1.5), np.float32(2.5)]
        fid = np.zeros(2)
        fid[:] = parfor(_pick, range(len(values)), (values,), serial=True)
        assert fid.dtype == np.float64

    def test_the_example_really_preallocates_and_slice_assigns(self):
        """The call site itself, since the stand-in body above cannot reach it.

        mas_powder_control.m index-assigns inside the parfor,
        `fid(n)=real(rho_targ'*rho);`, and the .m never preallocates `fid`:
        MATLAB sizes a sliced parfor output itself. The preallocation is the
        Python example's own. It is kept so that the slice store
        `fid[:] = parfor(...)` refuses a result that is not a scalar, as
        `fid(n)=...` refuses one. Rewriting it as `fid = np.array(parfor(...))`
        would accept any shape, make the dtype follow the body's return type,
        and leave the report line's `np.mean(fid)` to average whatever came
        back.
        """
        source = _example_source('mas_powder_control.py')
        assert "fid = np.zeros(len(control['drifts']))" in source
        assert 'fid[:] = parfor(' in source
        assert 'reduction=' not in source
        assert 'initial=' not in source

    def test_an_initial_without_a_reduction_is_refused(self):
        """_grumble's rule, restated at the site it applies to: an index-assign
        takes neither kwarg."""
        with pytest.raises(ValueError, match='initial argument is meaningless'):
            parfor(_pick, range(2), ([1.0, 2.0],), serial=True, initial=0.0)


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError hours into a simulation."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        names = list(inspect.signature(drift_member_fidelity).parameters)
        assert names == ['member_drifts', 'spin_system', 'control', 'pulse_x', 'pulse_y', 'rho_init', 'rho_targ']

    def test_the_module_defines_exactly_one_function(self):
        """One function per distinct .m loop-body text, and no accidental
        import of evolution -- that is the sibling body's callee.

        The assertion is on what this module DEFINES, not on what its namespace
        merely contains: `shaped_pulse_xy` is a public callable in here too, so
        membership of a name the test file has already imported cannot fail.
        """
        defined = sorted(
            name
            for name, value in vars(module).items()
            if callable(value) and getattr(value, '__module__', None) == module.__name__
        )
        assert defined == ['drift_member_fidelity']
        assert 'evolution' not in vars(module)
        assert 'polar2cartesian' not in vars(module)
