"""Contract tests for examples/optimal_control/distortions/sat_scan_infidelity.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and pickle
cannot find it. So the first property that matters is not what the body
computes -- `shaped_pulse_xy()` and `amp_tanh()` are tested elsewhere, and
running them here would mean an LBFGS-GRAPE optimisation over 100 spins -- but
that the body and everything the call site broadcasts to it **survive the
transport parfor needs**. That includes the `functools.partial(amp_tanh,
sat_lvls=...)` objects in the broadcast: they are the reason it pickles at all,
and a revert to a lambda must fail on the client.

The second property is the pair of indices. distortions_figure_4_bot.m puts
the `parfor` on the INNER nutation-frequency loop, so the loop item is `k` and
the outer saturation-factor index `n` crosses as a broadcast argument. Both
arrays have 41 elements and the accumulator is square, so exchanging the two
would transpose the infidelity map and raise nothing whatsoever. Which index
reaches which array is therefore asserted directly, with `amp_tanh` and
`shaped_pulse_xy` replaced by stand-ins so that no simulation runs.

The third is the split from `rlc_scan_infidelity`: that body applies `spf`
twice against two RLC poles where this one applies `amp_tanh` once against a
saturation factor. A body that quietly acquired the sibling's distortion would
be wrong at this call site, so the distortion callee is asserted by name and by
call count.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast the example builds pickles too, distortion partials included;
- a lambda back in that slot is still refused -- the guard on the premise;
- `pwr_levels[k]` takes the ITEM and `sat_factor_bench[n]` the OUTER index;
- the channels are split as row 0 -> X, row 1 -> Y;
- `shaped_pulse_xy` receives the .m's argument order, and 'expv-pwc';
- the fidelity divisor is the .m's literal 3, not the target count;
- the target is CONJUGATE transposed, because the `'` of the .m's fidelity line
  is MATLAB's conjugate transpose and `control.rho_targ` genuinely holds a
  complex state: `{-Sz Sy Sx}` with `Sy=state(spin_system,'Ly','13C')`, and in
  `sphten-liouv` that state is pure imaginary (measured on a one-spin IK-2
  system: `Ly = [0, +0.354i, 0, +0.354i]`). A plain `.T` would negate the real
  part of that one term and turn a converged pulse's ~0 infidelity into 2/3;
- the real part is taken before the subtraction, so a complex overlap cannot
  leak into a real accumulator;
- the call site's `infidelity[n, :] = parfor(...)` keeps item order and the
  preallocation's dtype;
- and the REAL call site, read out of `distortions_figure_4_bot.py` by `ast`
  rather than replicated by hand: the broadcast tuple is in the body's
  parameter order, the write is along the row and not the column, and the
  accumulator's first axis is the outer sweep.

Coverage: the transport contract, the index pairing, the fidelity arithmetic
and the call-site write.
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import pathlib
import pickle
from functools import partial

import numpy as np
import pytest
import scipy.sparse as sps

from conftest import needs_a_pool
from spintropy import amp_tanh, DistortionOutputs, parfor
from spintropy.examples.optimal_control.distortions import sat_scan_infidelity as module
from spintropy.examples.optimal_control.distortions.sat_scan_infidelity import sat_scan_infidelity
from spintropy.kernel.utilities import parallel

# Two rows, four time slices: the .m waveform layout is X then Y, one slice
# per column.
XY_PROFILE = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])

# Deliberately different lengths and different values at any shared index, so
# that reading sat_factor_bench[k] or pwr_levels[n] cannot pass by accident.
PWR_LEVELS = np.array([2.0, 3.0, 5.0, 7.0])
SAT_FACTORS = np.array([11.0, 13.0, 17.0])
PULSE_DT = 1e-6 * np.ones(4)

# Three distinct operators, so that a transposed argument order is visible
H_DRIFT = sps.csr_matrix(np.eye(2))
LX_OP = sps.csr_matrix(2 * np.eye(2))
LY_OP = sps.csr_matrix(3 * np.eye(2))

# Rows scaled unequally, so that a swapped channel split is caught
DIST_GAIN = np.array([[10.0], [100.0]])

# TWO target columns, not three: the .m divides by a literal 3, so a body
# dividing by the column count would give -17.0 where this gives -11.0.
RHO_INIT_MULTI = sps.hstack([sps.csr_matrix(np.array([[2.0], [0.0]])), sps.csr_matrix(np.array([[0.0], [3.0]]))])

# COMPLEX and NOT symmetric, because the .m writes `cell2mat(control.rho_targ)'` and MATLAB's
# `'` is the CONJUGATE transpose. Off the diagonal and off the real axis, `.conj().T @ rho`,
# `.T @ rho`, `targ @ rho` and `targ.conj() @ rho` give -11.0, -3.667, -1.667 and -9.0.
RHO_TARG_MULTI = sps.hstack(
    [sps.csr_matrix(np.array([[1.0 + 2.0j], [0.0]])), sps.csr_matrix(np.array([[0.5], [3.0 - 1.0j]]))]
)

# Complex AND off-diagonal: the imaginary parts are what a dropped real()
# leaks, and the off-diagonal entries are what a missing transpose moves.
RHO_OUT = np.array([[3.0 + 5.0j, 8.0 - 2.0j], [-4.0 + 1.0j, 6.0 - 1.0j]])

# trace(rho_targ^H @ rho) = 36+1j, so 1 - real(36+1j)/3 = 1 - 12 = -11.0,
# exact in binary floating point.
EXPECTED_INFIDELITY = -11.0


def _row_algorithm(k, values):
    """Stand-in body for the call-site tests: the same shape, no simulation."""
    return values[k]


EXAMPLE = 'spintropy.examples.optimal_control.distortions.distortions_figure_4_bot'


def _example_tree():
    """The example's own syntax tree, without importing or running it.

    `find_spec` resolves the path and imports the parent packages only, so
    nothing in `distortions_figure_4_bot` executes. This is how the tests
    below reach the REAL call site; `_example_broadcast()` is a hand-written
    replica and cannot see a reordering of the real tuple.
    """
    origin = importlib.util.find_spec(EXAMPLE).origin
    return ast.parse(pathlib.Path(origin).read_text(encoding='utf-8'))


def _example_parfor_call():
    """The one `parfor(...)` node in the example."""
    calls = [
        node
        for node in ast.walk(_example_tree())
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'parfor'
    ]
    assert len(calls) == 1, f'expected exactly one parfor site in {EXAMPLE}, found {len(calls)}'
    return calls[0]


def _example_infidelity_writes():
    """Every `infidelity = ...` and `infidelity[...] = ...`, in source order.

    `ast.walk` is breadth-first, so the results are sorted by line number
    rather than trusted to come out in the order they are written.
    """
    writes = []
    for node in ast.walk(_example_tree()):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        root = target.value if isinstance(target, ast.Subscript) else target
        if isinstance(root, ast.Name) and root.id == 'infidelity':
            writes.append((node.lineno, ast.unparse(target), ast.unparse(node.value)))
    return [(target, value) for _, target, value in sorted(writes)]


def _example_control():
    """The `control` dict the example still holds at the parfor site.

    `optimcon()` deepcopies its argument, so the caller's `control` keeps both
    `pulse_dt` and the distortion partials after the housekeeping call --
    which is why both cross to the workers.
    """
    return {
        'pulse_dt': PULSE_DT,
        'rho_init': [RHO_INIT_MULTI],
        'rho_targ': [RHO_TARG_MULTI],
        'distortion': [partial(amp_tanh, sat_lvls=level) for level in SAT_FACTORS],
    }


def _example_broadcast(control=None):
    """The exact tuple distortions_figure_4_bot.py hands parfor, minus the bulk."""
    spin_system = {'control': {'distortion': [partial(amp_tanh, sat_lvls=level) for level in SAT_FACTORS]}}
    return (
        PWR_LEVELS,
        XY_PROFILE,
        SAT_FACTORS,
        0,
        spin_system,
        H_DRIFT,
        LX_OP,
        LY_OP,
        _example_control() if control is None else control,
        RHO_INIT_MULTI,
        RHO_TARG_MULTI,
    )


@pytest.fixture
def recorded(monkeypatch):
    """Run the body with `amp_tanh` and `shaped_pulse_xy` replaced.

    Records what each stand-in was handed, and hands back a waveform and a
    density matrix small enough that the fidelity is checkable by eye.
    """

    seen = {}

    def fake_amp_tanh(w, sat_lvls, n_outputs=1):
        seen['amp_tanh'] = (w, sat_lvls, n_outputs)
        distorted = w * DIST_GAIN
        seen['distorted'] = distorted
        return distorted, 'jacobian'

    def fake_shaped_pulse_xy(spin_system, drift, controls, amplitudes, slice_durs, rho, method):
        seen['shaped_pulse_xy'] = (spin_system, drift, controls, amplitudes, slice_durs, rho, method)
        return RHO_OUT, None, None

    monkeypatch.setattr(module, 'amp_tanh', fake_amp_tanh)
    monkeypatch.setattr(module, 'shaped_pulse_xy', fake_shaped_pulse_xy)
    return seen


def _call(k=1, n=2, control=None, spin_system=None):
    """One invocation of the body, with k and n deliberately unequal."""
    return sat_scan_infidelity(
        k,
        PWR_LEVELS,
        XY_PROFILE,
        SAT_FACTORS,
        n,
        {'tag': 'parent'} if spin_system is None else spin_system,
        H_DRIFT,
        LX_OP,
        LY_OP,
        _example_control() if control is None else control,
        RHO_INIT_MULTI,
        RHO_TARG_MULTI,
    )


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(sat_scan_infidelity)) is sat_scan_infidelity

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert sat_scan_infidelity.__qualname__ == 'sat_scan_infidelity'
        assert sat_scan_infidelity.__closure__ is None

    def test_the_distortion_partial_pickles_by_name(self):
        """The one broadcast element that looks like it should not.

        `partial(amp_tanh, sat_lvls=...)` pickles only because `amp_tanh` is a
        module-level function; a lambda in its place would not pickle.
        """
        distortion = partial(amp_tanh, sat_lvls=SAT_FACTORS[0])
        revived = pickle.loads(pickle.dumps(distortion))
        assert revived.func is amp_tanh
        assert revived.keywords == {'sat_lvls': SAT_FACTORS[0]}

    def test_the_example_broadcast_survives_the_refusal_check(self):
        assert parallel._refuse_unpicklable(sat_scan_infidelity, _example_broadcast())

    def test_a_lambda_back_in_the_distortion_slot_is_still_refused(self):
        """Guard on the premise: the ban this module depends on is live."""
        control = _example_control()
        control['distortion'] = [
            lambda w, n_outputs=DistortionOutputs.WAVEFORM: amp_tanh(w, sat_lvls=1.0, n_outputs=n_outputs)
        ]
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(sat_scan_infidelity, _example_broadcast(control))
        assert 'functools.partial' in str(caught.value)


class TestTheTwoIndicesAreNotInterchangeable:
    """The .m parallelises the INNER loop, so k is the item and n is broadcast."""

    def test_the_power_level_is_taken_at_the_item_index(self, recorded):
        _call(k=1, n=2)
        assert np.array_equal(recorded['amp_tanh'][0], PWR_LEVELS[1] * XY_PROFILE)

    def test_the_saturation_factor_is_taken_at_the_outer_index(self, recorded):
        """`amp_tanh(xy_profile_pwr,sat_factor(n))` in the .m: index n, not k."""
        _call(k=1, n=2)
        assert recorded['amp_tanh'][1] == SAT_FACTORS[2]

    def test_swapping_the_two_indices_would_change_the_answer(self, recorded):
        """The guard on the guard: the two orderings are distinguishable here."""
        _call(k=1, n=2)
        assert recorded['amp_tanh'][1] != PWR_LEVELS[1]
        assert not np.array_equal(recorded['amp_tanh'][0], SAT_FACTORS[1] * XY_PROFILE)

    @pytest.mark.parametrize('k', range(len(PWR_LEVELS)))
    def test_every_item_scales_by_its_own_power_level(self, recorded, k):
        _call(k=k, n=0)
        assert np.array_equal(recorded['amp_tanh'][0], PWR_LEVELS[k] * XY_PROFILE)


class TestTheDistortionIsTheSaturationModel:
    """The split from rlc_scan_infidelity lives here."""

    def test_the_distortion_is_applied_exactly_once(self, recorded, monkeypatch):
        """The .m makes one amp_tanh call; the sibling body applies spf twice."""
        calls = []

        def counting_amp_tanh(w, sat_lvls, n_outputs=1):
            calls.append(w)
            return w * DIST_GAIN, 'jacobian'

        monkeypatch.setattr(module, 'amp_tanh', counting_amp_tanh)
        _call()
        assert len(calls) == 1

    def test_the_jacobian_is_requested_and_discarded(self, recorded):
        """`n_outputs=2` is the Python's and is preserved unchanged; the .m
        calls amp_tanh with one output. DIV: 04de884a6ce0fc4fbc7339."""
        _call()
        assert recorded['amp_tanh'][2] == 2

    def test_the_sibling_bodys_distortion_is_not_reachable_from_here(self):
        """A merged body would have had to import spf as well."""
        assert 'spf' not in vars(module)


class TestTheWaveformReachesTheSimulation:
    """The .m's shaped_pulse_xy call, argument for argument."""

    def test_the_channels_are_split_row_zero_then_row_one(self, recorded):
        _call()
        amplitudes = recorded['shaped_pulse_xy'][3]
        assert np.array_equal(amplitudes[0], recorded['distorted'][0, :])
        assert np.array_equal(amplitudes[1], recorded['distorted'][1, :])

    def test_a_swapped_channel_split_would_be_visible(self, recorded):
        """DIST_GAIN scales the two rows unequally, so the rows differ."""
        _call()
        amplitudes = recorded['shaped_pulse_xy'][3]
        assert not np.array_equal(amplitudes[0], amplitudes[1])

    def test_the_argument_order_is_the_matlab_one(self, recorded):
        spin_system = {'tag': 'parent'}
        control = _example_control()
        _call(control=control, spin_system=spin_system)
        seen = recorded['shaped_pulse_xy']
        assert seen[0] is spin_system
        assert seen[1] is H_DRIFT
        assert len(seen[2]) == 2
        assert seen[2][0] is LX_OP
        assert seen[2][1] is LY_OP
        assert seen[4] is control['pulse_dt']
        assert seen[5] is RHO_INIT_MULTI
        assert seen[6] == 'expv-pwc'

    def test_the_initial_state_is_the_hoisted_multi_column_matrix(self, recorded):
        """`cell2mat(control.rho_init)` is hoisted to sps.hstack at the call
        site; the body must pass it through, not rebuild it."""
        _call()
        assert recorded['shaped_pulse_xy'][5] is RHO_INIT_MULTI


class TestTheFidelityArithmetic:
    """The .m's fidelity line, the one line whose value the example actually keeps."""

    def test_the_infidelity_is_the_matlab_expression(self, recorded):
        assert _call() == EXPECTED_INFIDELITY

    def test_the_result_is_real_and_not_complex(self, recorded):
        """`real()` is inside the .m expression; without it the row assignment
        into a float accumulator would raise."""
        assert not np.iscomplexobj(_call())

    def test_the_divisor_is_the_literal_three(self, recorded):
        """Two target columns here. Dividing by the column count would give
        1 - 36/2 = -17.0 instead of 1 - 36/3 = -11.0."""
        assert _call() == pytest.approx(-11.0)
        assert _call() != pytest.approx(-17.0)

    def test_the_target_is_conjugated_and_not_merely_transposed(self, recorded):
        """The `'` of the .m's fidelity line is MATLAB's CONJUGATE transpose, and
        the real target is complex: `control.rho_targ={-Sz Sy Sx}` with
        `Sy=state(spin_system,'Ly','13C')`, which is pure imaginary in
        `sphten-liouv`. Dropping the conjugate negates the real part of that
        one term, so a converged pulse would report 1 - 1/3 rather than ~0."""
        plain_transpose = 1 - np.real(np.sum((RHO_TARG_MULTI.T @ RHO_OUT).diagonal())) / 3
        assert plain_transpose != pytest.approx(EXPECTED_INFIDELITY)
        assert _call() == EXPECTED_INFIDELITY

    def test_the_target_is_transposed_at_all(self, recorded):
        """Neither `rho_targ*rho` nor `conj(rho_targ)*rho` is the .m's fidelity line."""
        no_transpose = 1 - np.real(np.sum((RHO_TARG_MULTI @ RHO_OUT).diagonal())) / 3
        conjugate_only = 1 - np.real(np.sum((RHO_TARG_MULTI.conj() @ RHO_OUT).diagonal())) / 3
        assert no_transpose != pytest.approx(EXPECTED_INFIDELITY)
        assert conjugate_only != pytest.approx(EXPECTED_INFIDELITY)
        assert _call() == EXPECTED_INFIDELITY

    def test_the_target_fixture_can_tell_those_apart(self):
        """Guard on the guard, and the reason the fixture is what it is.

        A 2x2 identity is symmetric AND real, so every form above would return
        the same number and the three assertions above would be vacuous.
        Operand order is NOT covered and cannot be: trace(A@B) == trace(B@A)
        for any A and B.
        """
        dense = RHO_TARG_MULTI.toarray()
        assert np.abs(dense.imag).max() > 0, 'a real target hides the conjugate'
        assert not np.array_equal(dense, dense.T), 'a symmetric target hides the transpose'
        assert np.abs(RHO_OUT - RHO_OUT.T).max() > 0, 'a symmetric rho hides it too'


class TestTheRealCallSite:
    """Read out of distortions_figure_4_bot.py itself, not from a replica.

    `_example_broadcast()` above is hand-written, so it cannot notice a
    reordering of the tuple the example really builds, and the accumulator in
    `TestTheCallSiteRowAssignment` is built locally, so it cannot notice the
    example writing down a column instead of along a row. Both are 41x41 in
    the .m, so both mistakes raise nothing whatsoever.
    """

    def test_the_broadcast_the_example_builds_is_in_the_bodys_parameter_order(self):
        """Every element of the real tuple is a bare name, and each name is
        the parameter it feeds. A reordering breaks this and nothing else."""
        tuple_arg = _example_parfor_call().args[2]
        assert isinstance(tuple_arg, ast.Tuple)
        names = [ast.unparse(element) for element in tuple_arg.elts]
        assert names == list(inspect.signature(sat_scan_infidelity).parameters)[1:]

    def test_the_example_hands_parfor_this_body_and_the_power_level_range(self):
        """The .m's `parfor k=1:numel(pwr_levels)` makes the items the power
        levels and not the saturation factors."""
        call = _example_parfor_call()
        assert ast.unparse(call.args[0]) == 'sat_scan_infidelity'
        assert ast.unparse(call.args[1]) == 'range(len(pwr_levels))'

    def test_the_real_site_passes_neither_reduction_nor_initial(self):
        """The claim `TestTheCallSiteRowAssignment` makes about the site, made
        about the site: an index-assign takes three positional arguments."""
        call = _example_parfor_call()
        assert call.keywords == []
        assert len(call.args) == 3

    def test_the_write_is_along_the_row_and_not_down_the_column(self):
        """The .m writes `infidelity(n,k)` -- the OUTER saturation-factor index
        first. `infidelity[:, n]` transposes the whole 41x41 map in silence."""
        assert [target for target, _ in _example_infidelity_writes()] == ['infidelity', 'infidelity[n, :]']

    def test_the_accumulator_axes_are_the_outer_sweep_then_the_power_level(self):
        """`infidelity=zeros(numel(sat_factor),numel(pwr_levels))`, as the .m allocates it."""
        allocation = dict(_example_infidelity_writes())['infidelity']
        assert allocation == 'np.zeros((len(sat_factor_bench), len(pwr_levels)))'

    def test_the_parfor_result_is_assigned_into_the_preallocation(self):
        """Never `infidelity = np.array(parfor(...))`: the row assign is what
        keeps the zeros() dtype that log10() reads downstream."""
        row_write = dict(_example_infidelity_writes())['infidelity[n, :]']
        assert row_write.startswith('parfor(')


class TestTheCallSiteRowAssignment:
    """`infidelity[n, :] = parfor(...)` -- no reduction, no initial."""

    def test_the_row_takes_the_results_in_item_order(self):
        values = [0.5, 0.25, 0.125, 0.0625]
        infidelity = np.zeros((3, len(values)))
        infidelity[1, :] = parfor(_row_algorithm, range(len(values)), (values,), serial=True)
        assert np.array_equal(infidelity[1, :], np.array(values))

    def test_the_other_rows_are_untouched(self):
        values = [1.0, 2.0, 3.0, 4.0]
        infidelity = np.zeros((3, len(values)))
        infidelity[1, :] = parfor(_row_algorithm, range(len(values)), (values,), serial=True)
        assert np.array_equal(infidelity[0, :], np.zeros(len(values)))
        assert np.array_equal(infidelity[2, :], np.zeros(len(values)))

    def test_the_preallocations_dtype_survives_the_assignment(self):
        """Slice-assign, never `infidelity = np.array(parfor(...))`: the .m
        preallocates with zeros(), and log10() downstream reads that dtype."""
        values = [1.0, 2.0, 3.0, 4.0]
        infidelity = np.zeros((3, len(values)))
        infidelity[1, :] = parfor(_row_algorithm, range(len(values)), (values,), serial=True)
        assert infidelity.dtype == np.float64

    def test_the_site_passes_neither_reduction_nor_initial(self):
        """An index-assign site takes neither; `initial=` alone is refused."""
        with pytest.raises(ValueError, match='initial argument is meaningless'):
            parfor(_row_algorithm, range(2), ([1.0, 2.0],), serial=True, initial=0.0)

    @needs_a_pool
    def test_both_paths_give_the_same_row(self):
        """Item-order collection, so the two paths agree exactly."""
        values = [1 / (n + 3) for n in range(6)]
        serial = parfor(_row_algorithm, range(len(values)), (values,), serial=True)
        concurrent = parfor(_row_algorithm, range(len(values)), (values,), serial=False)
        assert parallel._POOL is not None, 'the parallel path was not taken, so this claim is vacuous'
        assert np.array_equal(np.array(serial), np.array(concurrent))


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError hours into a simulation."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        names = list(inspect.signature(sat_scan_infidelity).parameters)
        assert names == [
            'k',
            'pwr_levels',
            'xy_profile',
            'sat_factor_bench',
            'n',
            'spin_system',
            'H',
            'Lx',
            'Ly',
            'control',
            'rho_init_multi',
            'rho_targ_multi',
        ]

    def test_the_broadcast_the_example_builds_has_the_matching_width(self):
        broadcast = _example_broadcast()
        assert len(inspect.signature(sat_scan_infidelity).parameters) == len(broadcast) + 1

    def test_the_module_defines_exactly_one_function(self):
        """One function per distinct .m loop-body text.

        Membership is not the test: `sat_scan_infidelity` is imported at the
        top of THIS file, and `amp_tanh` and `shaped_pulse_xy` are imported
        into the module under test, so a name being present proves nothing.
        What is DEFINED here is the invariant -- a module that had merged the
        sibling body would hold two.
        """
        defined = sorted(
            name
            for name, obj in vars(module).items()
            if callable(obj) and getattr(obj, '__module__', None) == module.__name__
        )
        assert defined == ['sat_scan_infidelity']
