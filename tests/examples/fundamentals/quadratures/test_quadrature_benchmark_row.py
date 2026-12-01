"""Contract tests for examples/fundamentals/quadratures/quadrature_benchmark_row.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and pickle
cannot find it. So the first property that matters is not what the body
computes -- `step()`, `state()` and `vg_pulse()` are tested elsewhere, and a
real case would propagate hundreds of steps through a 31-spin IK-2 basis -- but
that the body survives the transport `parfor` needs.

The second property is the ROW. product_quadratures_1.m assigns
`bench(k,:)=[a b c d]`, so the body returns four numbers whose ORDER is the
column order of the plot legend -- LP, MP, LG-2, LG-4 -- and the call site
slice-assigns them into a preallocated `(numel(npi), 4)` array. Two things can
go wrong silently: the four columns can be permuted, and the row can be assigned
down a column. The preallocation used here is deliberately NON-SQUARE, so a
transposed assignment is a ValueError rather than a plot with its axes swapped,
and the four columns are checked against an independent re-transliteration of
the .m's loop body rather than against the Python.

The third property is what actually separates the four integrators: the ARITY of
the generator handed to `step`. Left point and midpoint pass a single generator,
the two-point integrator passes a two-element list, the three-point integrator
passes a three-element list AND reads its own `2*np-1` point amplitude array. A
body that passed a bare generator where the .m passes a list, or folded
`amps_thr` into the hoisted `amps_k`, would still run and would return a
plausible number. Every `step` call is therefore recorded and its arity asserted.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast the example builds pickles too, and arrives WHOLE: the payload
  is unpickled and every element checked, because those bytes are what the
  workers receive;
- the item is `k` and the point count is read as `npi[k]`, as the .m's `np=npi(k)` has it;
- the four columns are left point, midpoint, two-point, three-point, in that
  order, and all four are different numbers;
- the generator arities are 1, 1, 2, 3;
- the three-point integrator reads its own `2*np-1` amplitude array while the
  other three share the hoisted `np`-point one;
- every integrator receives the same `dt = duration/(np-1)`;
- the row is a four-element array that slice-assigns into a non-square
  preallocation, and the call site refills that preallocation rather than
  rebinding it;
- the call site passes NO reduction and NO initial -- this is an index-assign
  site, and parfor's `_grumble` refuses `initial=` without `reduction=`;
- a lambda written in the body's place is still refused -- the guard on the
  premise.

No timing is taken here and no speed claim is made.

Coverage: the transport contract, the row orientation, the column order and
the generator arities.
"""

from __future__ import annotations

import ast
import importlib.util
import pickle
from pathlib import Path

import numpy as np
import pytest

from conftest import needs_a_pool
from spintropy import parfor
from spintropy.examples.fundamentals.quadratures import quadrature_benchmark_row as module
from spintropy.examples.fundamentals.quadratures.quadrature_benchmark_row import quadrature_benchmark_row
from spintropy.kernel.utilities import parallel
from _device_standin import DeviceArray, install_device_backend, to_host

# Three point counts, so the preallocation is (3, 4) -- NON-SQUARE, which is
# what makes a transposed row assignment an error rather than a silent swap.
NPI = np.array([5, 7, 9])
DURATION = 1e-2

# H and Lx are plain floats here, so `H + amps[n] * Lx` is the amplitude itself
# and every recorded generator is a readable number.
H = 0.0
LX = 1.0

# Nonzero, and not a multiple of the accumulated states, so no ratio degenerates
RHO_REF = np.array([1.0, 2.0, 4.0])

CALL_SITE = Path(importlib.util.find_spec('spintropy.examples.fundamentals.quadratures.product_quadratures_1').origin)


def _ramp(npoints):
    """Stand-in for vg_pulse: deterministic in the point count, and distinct
    for `np` and for `2*np-1` points."""
    return np.arange(1.0, npoints + 1.0)


def _advance(rho, ops, dt):
    """Stand-in for step: records the arity and the amplitudes in the state.

    Component 0 accumulates the generator arity, component 1 the amplitude
    sum, component 2 the time step -- so all four integrators end up at
    distinguishable states and a permuted column order cannot pass.
    """
    return rho + np.array([len(ops), sum(ops), dt])


def _expected_row(k, npi, duration, rho_ref):
    """The four deviations, re-derived from the body of product_quadratures_1.m's `parfor` loop.

    Written from the MATLAB text, not from the Python body, so that a wrong
    index range, a wrong amplitude array or a permuted column fails here.
    """
    npts = npi[k]
    dt = duration / (npts - 1)
    amps = _ramp(npts)

    # Left point integrator
    rho_left = np.zeros(3)
    for n in range(npts - 1):
        rho_left = _advance(rho_left, [amps[n]], dt)

    # Midpoint integrator
    rho_mid = np.zeros(3)
    for n in range(npts - 1):
        rho_mid = _advance(rho_mid, [0.5 * (amps[n] + amps[n + 1])], dt)

    # Two-point integrator
    rho_two = np.zeros(3)
    for n in range(npts - 1):
        rho_two = _advance(rho_two, [amps[n], amps[n + 1]], dt)

    # Three-point integrator, on its own 2*np-1 point grid
    amps_thr = _ramp(2 * npts - 1)
    rho_thr = np.zeros(3)
    for n in range(0, len(amps_thr) - 2, 2):
        rho_thr = _advance(rho_thr, [amps_thr[n], amps_thr[n + 1], amps_thr[n + 2]], dt)

    # Benchmarks
    return np.array(
        [
            np.linalg.norm(rho_ref - rho_left) / np.linalg.norm(rho_ref),
            np.linalg.norm(rho_ref - rho_mid) / np.linalg.norm(rho_ref),
            np.linalg.norm(rho_ref - rho_two) / np.linalg.norm(rho_ref),
            np.linalg.norm(rho_ref - rho_thr) / np.linalg.norm(rho_ref),
        ]
    )


def _row_algorithm(n, letters):
    """Stand-in for the real body: hands back one prepared item."""
    return letters[n]


def _one_parfor_call(path):
    """The single `parfor(...)` call in a source file."""
    tree = ast.parse(path.read_text(), str(path))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'parfor'
    ]
    assert len(calls) == 1
    return calls[0]


@pytest.fixture
def recorded(monkeypatch):
    """Run the body with `state`, `step` and `vg_pulse` replaced.

    Records every call, so the arity of each generator and the amplitude array
    each integrator reads are both observable.
    """

    seen: dict = {'state': [], 'step': [], 'vg_pulse': []}

    def fake_state(spin_system, operator_spec, isotope):
        seen['state'].append((spin_system, operator_spec, isotope))
        return np.zeros(3)

    def fake_vg_pulse(shape, npoints, duration):
        seen['vg_pulse'].append((shape, int(npoints), duration))
        return _ramp(npoints)

    def fake_step(spin_system, generator, rho, dt):
        ops = generator if isinstance(generator, list) else [generator]
        seen['step'].append((len(ops), tuple(float(op) for op in ops), float(dt)))
        return _advance(rho, ops, dt)

    monkeypatch.setattr(module, 'state', fake_state)
    monkeypatch.setattr(module, 'vg_pulse', fake_vg_pulse)
    monkeypatch.setattr(module, 'step', fake_step)
    return seen


def _run(k):
    """One item. The `recorded` fixture must already have installed the
    stand-ins, which is why every caller takes it."""
    return quadrature_benchmark_row(k, {'sys': {}}, NPI, DURATION, H, LX, RHO_REF)


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(quadrature_benchmark_row)) is quadrature_benchmark_row

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert quadrature_benchmark_row.__qualname__ == 'quadrature_benchmark_row'
        assert quadrature_benchmark_row.__closure__ is None

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The exact tuple product_quadratures_1.py hands parfor, minus the
        heavy parts.

        The bytes handed back ARE the transport payload -- parfor installs them
        into the workers verbatim -- so they are unpickled here and every
        element checked. Asserting only that the return value is truthy would
        prove nothing beyond `it did not raise`, and would still pass for a
        payload that had dropped the body or half the broadcast. `H` and `Lx`
        are deliberately DIFFERENT matrices here: two copies of `np.eye(3)`
        would hide a swap of the two.
        """
        spin_system: dict = {'sys': {}}
        H_full = np.diag([1.0, 2.0, 3.0])
        Lx_full = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        broadcast = (spin_system, NPI, DURATION, H_full, Lx_full, RHO_REF)
        body, delivered = pickle.loads(parallel._refuse_unpicklable(quadrature_benchmark_row, broadcast))
        assert body is quadrature_benchmark_row
        assert len(delivered) == len(broadcast)
        assert delivered[0] == spin_system
        assert np.array_equal(delivered[1], NPI)
        assert delivered[2] == DURATION
        assert np.array_equal(delivered[3], H_full)
        assert np.array_equal(delivered[4], Lx_full)
        assert np.array_equal(delivered[5], RHO_REF)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast = ({'sys': {'shape': lambda t: t}}, NPI, DURATION, np.eye(3), np.eye(3), RHO_REF)
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(quadrature_benchmark_row, broadcast)
        assert 'must be picklable' in str(caught.value)


class TestTheRowAndItsColumnOrder:
    """`bench(k,:)=[left mid two thr]` -- four numbers, in that order."""

    @pytest.mark.parametrize('k', [0, 1, 2])
    def test_the_row_matches_the_independent_transliteration(self, recorded, k):
        assert np.array_equal(_run(k), _expected_row(k, NPI, DURATION, RHO_REF))

    def test_the_row_is_four_numbers_and_nothing_else(self, recorded):
        row = _run(0)
        assert isinstance(row, np.ndarray)
        assert row.shape == (4,)

    def test_the_four_columns_are_all_different(self, recorded):
        """The premise for the order check: if two integrators agreed, a
        permutation of the columns could pass unnoticed."""
        row = _run(1)
        assert len(set(row.tolist())) == 4

    def test_a_permuted_row_would_not_match(self, recorded):
        """LP, MP, LG-2, LG-4 is the plot legend order, set by the .m's `klegend`."""
        row = _run(1)
        assert not np.array_equal(row, row[::-1])
        assert not np.array_equal(row, row[[1, 0, 2, 3]])

    def test_every_column_is_a_relative_deviation(self, recorded):
        """`norm(rho_ref-rho_x)/norm(rho_ref)` -- nonnegative and real."""
        row = _run(2)
        assert row.dtype == np.dtype(float)
        assert np.all(row >= 0.0)


class TestTheRowSliceAssignsIntoTheMPreallocation:
    """The transpose risk, asserted against a NON-SQUARE array."""

    def test_the_preallocation_is_not_square(self):
        """The premise: (3, 4) is not (4, 3), so an orientation slip raises."""
        assert len(NPI) != 4

    def test_a_transposed_assignment_is_an_error(self, recorded):
        """`bench[:, k] = row` cannot be a silent success at this shape."""
        bench = np.zeros((len(NPI), 4))
        row = _run(0)
        with pytest.raises(ValueError):
            bench[:, 0] = row

    def test_the_collected_rows_refill_the_preallocation(self, recorded):
        """The call site's loop, run here: parfor returns a plain list of rows
        and the preallocation is refilled, never rebound."""
        bench = np.zeros((len(NPI), 4))
        rows = [_run(k) for k in range(len(NPI))]
        for k, row in enumerate(rows):
            bench[k, :] = row
        for k in range(len(NPI)):
            assert np.array_equal(bench[k, :], _expected_row(k, NPI, DURATION, RHO_REF))

    def test_the_preallocation_keeps_its_own_dtype(self, recorded):
        """`np.array(rows)` would let the dtype follow the results; the refill
        keeps the float64 the .m's `zeros(numel(npi),4)` declares."""
        bench = np.zeros((len(NPI), 4))
        bench[0, :] = _run(0)
        assert bench.dtype == np.dtype(float)


class TestTheFourIntegratorsAreDistinguishedByArity:
    """The arity of the generator handed to `step` is the whole physics."""

    def test_the_arities_run_one_one_two_three(self, recorded):
        _run(0)
        steps = NPI[0] - 1
        arities = [call[0] for call in recorded['step']]
        assert arities == [1] * steps + [1] * steps + [2] * steps + [3] * steps

    def test_each_integrator_takes_np_minus_one_steps(self, recorded):
        """Three of the .m's loops are `for n=1:(np-1)`; the three-point one is
        `for n=1:2:(numel(amps)-2)` over 2*np-1 points, which is the same count."""
        _run(1)
        assert len(recorded['step']) == 4 * (NPI[1] - 1)

    def test_the_left_point_integrator_reads_the_bare_amplitude(self, recorded):
        """`H+amps(n)*Lx` -- one sample, not an average."""
        _run(0)
        steps = NPI[0] - 1
        amps = _ramp(NPI[0])
        assert [call[1] for call in recorded['step'][:steps]] == [(amps[n],) for n in range(steps)]

    def test_the_midpoint_integrator_averages_two_neighbours(self, recorded):
        """`H+0.5*(amps(n+0)+amps(n+1))*Lx`, as the .m's midpoint integrator has it."""
        _run(0)
        steps = NPI[0] - 1
        amps = _ramp(NPI[0])
        block = recorded['step'][steps : 2 * steps]
        assert [call[1] for call in block] == [(0.5 * (amps[n] + amps[n + 1]),) for n in range(steps)]

    def test_the_two_point_integrator_passes_both_ends(self, recorded):
        """`{H+amps(n+0)*Lx, H+amps(n+1)*Lx}` -- a two-element cell in the .m."""
        _run(0)
        steps = NPI[0] - 1
        amps = _ramp(NPI[0])
        block = recorded['step'][2 * steps : 3 * steps]
        assert [call[1] for call in block] == [(amps[n], amps[n + 1]) for n in range(steps)]

    def test_the_three_point_integrator_reads_its_own_finer_grid(self, recorded):
        """`amps=vg_pulse('E1000B',2*np-1,duration)` in the .m, stepping by two.
        Folding it into the hoisted np-point array would halve the sampling and
        move only the LG-4 curve."""
        _run(0)
        steps = NPI[0] - 1
        amps_thr = _ramp(2 * NPI[0] - 1)
        block = recorded['step'][3 * steps :]
        expected = [(amps_thr[n], amps_thr[n + 1], amps_thr[n + 2]) for n in range(0, len(amps_thr) - 2, 2)]
        assert [call[1] for call in block] == expected

    def test_every_integrator_receives_the_same_time_step(self, recorded):
        """The .m recomputes `dt=duration/(np-1)` four times, once per
        integrator, with identical arguments. The hoisted `dt_k` is that value."""
        _run(2)
        dt = DURATION / (NPI[2] - 1)
        assert {call[2] for call in recorded['step']} == {dt}


class TestTheCalleesReceiveTheMArguments:
    """What state() and vg_pulse() are handed."""

    def test_state_is_built_four_times_for_the_four_integrators(self, recorded):
        """The .m's four integrators each start from `state(spin_system,'Lz','1H')`."""
        _run(0)
        assert len(recorded['state']) == 4
        assert {(call[1], call[2]) for call in recorded['state']} == {('Lz', '1H')}

    def test_vg_pulse_is_called_twice_with_the_two_point_counts(self, recorded):
        """The hoist: the .m calls vg_pulse three times with `np` and once with
        `2*np-1`; the Python calls it once with each, which is the same values
        because vg_pulse is deterministic in its arguments."""
        _run(1)
        npts = int(NPI[1])
        assert [(call[0], call[1]) for call in recorded['vg_pulse']] == [
            ('E1000B', npts),
            ('E1000B', 2 * npts - 1),
        ]

    def test_the_point_count_is_read_from_the_broadcast_at_the_item(self, recorded):
        """`np=npi(k)` in the .m: the item is k, and npi is a broadcast variable.
        A body that took the point count directly would not be the .m's."""
        _run(2)
        assert recorded['vg_pulse'][0][1] == int(NPI[2])

    def test_the_spin_system_reaches_state_and_step_unchanged(self, recorded):
        spin_system: dict = {'sys': {}}
        quadrature_benchmark_row(0, spin_system, NPI, DURATION, H, LX, RHO_REF)
        assert recorded['state'][0][0] is spin_system


class TestTheCallSiteIsAnIndexAssignSite:
    """No reduction, no initial, and the preallocation is refilled."""

    def test_the_example_has_exactly_one_parfor_call_naming_this_body(self):
        assert _one_parfor_call(CALL_SITE).args[0].id == 'quadrature_benchmark_row'

    def test_the_items_are_the_m_index_range(self):
        """`parfor k=1:numel(npi)`, zero-based here."""
        assert ast.unparse(_one_parfor_call(CALL_SITE).args[1]) == 'range(len(npi))'

    def test_the_broadcast_is_in_signature_order_and_includes_npi(self):
        """`npi` is broadcast too: with the item as `k` it is required, and the
        .m reads it inside the body, as `np=npi(k)`."""
        call = _one_parfor_call(CALL_SITE)
        assert [ast.unparse(element) for element in call.args[2].elts] == [
            'spin_system',
            'npi',
            'duration',
            'H',
            'Lx',
            'rho_ref',
        ]

    def test_no_reduction_and_no_initial_are_passed(self):
        """`bench(k,:)=...` writes into a slice; it does not accumulate across
        iterations. parfor's `_grumble` refuses `initial=` without `reduction=`."""
        keywords = [word.arg for word in _one_parfor_call(CALL_SITE).keywords]
        assert 'reduction' not in keywords
        assert 'initial' not in keywords

    def test_no_serial_condition_and_the_default_chunksize(self):
        """The .m's loop is the plain `parfor k=1:N` form. chunksize stays at 1 because
        the items are strongly imbalanced in cost."""
        keywords = [word.arg for word in _one_parfor_call(CALL_SITE).keywords]
        assert keywords == []

    def test_the_preallocation_is_the_m_shape_and_is_refilled_not_rebound(self):
        """`bench=zeros(numel(npi),4)` in the .m. `bench = np.array(rows)` would
        let the dtype follow the results instead of the preallocation."""
        tree = ast.parse(CALL_SITE.read_text(), str(CALL_SITE))
        assignments = [
            (ast.unparse(target), ast.unparse(node.value))
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            for target in node.targets
            if 'bench' in ast.unparse(target)
        ]
        assert len(assignments) == 2
        assert ('bench', 'np.zeros((len(npi), 4))') in assignments
        assert ('bench[k, :]', 'row') in assignments


class TestTheCollectionIsAPlainOrderedList:
    """parfor without a reduction returns the results in item order."""

    def test_the_results_come_back_in_item_order(self):
        rows = parfor(_row_algorithm, range(4), (['a', 'b', 'c', 'd'],), serial=True)
        assert rows == ['a', 'b', 'c', 'd']

    @needs_a_pool
    def test_both_paths_return_the_same_order(self):
        """Item order on the parallel path too: parallel.py streams `imap`,
        never `imap_unordered`."""
        letters = ['a', 'b', 'c', 'd', 'e', 'f', 'g']
        serial = parfor(_row_algorithm, range(len(letters)), (letters,), serial=True)
        concurrent = parfor(_row_algorithm, range(len(letters)), (letters,), serial=False)
        assert serial == concurrent == letters


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError minutes into a simulation."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        import inspect

        names = list(inspect.signature(quadrature_benchmark_row).parameters)
        assert names == ['k', 'spin_system', 'npi', 'duration', 'H', 'Lx', 'rho_ref']

    def test_the_body_renames_the_m_point_count_away_from_the_numpy_alias(self, recorded):
        """The .m loop's local is called `np` (`np=npi(k)`, once per integrator), which
        is the numpy alias in every file in this repo. The rename is forced, and
        the reason is the row constructor at the end of the body: a literal
        `np = npi[k]` makes `np` a LOCAL, so `np.array([...])` looks the point
        count up for an `array` attribute and dies. Both halves are asserted --
        the local is absent, the global is still reached, and the body still
        returns a numpy array -- because the name check alone would pass for a
        body that had switched to a second, unshadowed numpy import.
        """
        code = quadrature_benchmark_row.__code__
        assert 'npts_k' in code.co_varnames
        assert 'np' not in code.co_varnames
        assert 'np' in code.co_names
        assert module.np is np
        assert isinstance(_run(0), np.ndarray)


class TestADeviceRow:
    """Under 'gpu', `step()` returns device states, as `step.m` returns gpuArrays, and the reference state is a
    device column of the reference trajectory. Measured in MATLAB R2025b, the norms are gpuArray scalars and the
    store into the host bench array gathers them; the body gathers each quotient, so the row it returns is a host
    array, equal to the row the .m defines: the stand-in computes in NumPy, so exactly."""

    @pytest.mark.parametrize('k', [0, 1, 2])
    def test_the_row_is_a_host_array_equal_to_the_m_row(self, recorded, monkeypatch, k):
        install_device_backend(monkeypatch)
        host_step = module.step
        monkeypatch.setattr(
            module,
            'step',
            lambda spin_system, generator, rho, dt: DeviceArray(host_step(spin_system, generator, to_host(rho), dt)),
        )
        row = quadrature_benchmark_row(k, {'sys': {}}, NPI, DURATION, H, LX, DeviceArray(RHO_REF))
        assert type(row) is np.ndarray and row.shape == (4,)
        assert all(type(value) is not DeviceArray for value in row.tolist())
        np.testing.assert_array_equal(row, _expected_row(k, NPI, DURATION, RHO_REF))
