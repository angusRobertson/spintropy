"""Contract tests for examples/nmr_overtone/overtone_cp_intensity.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and pickle
cannot find it. So the first property that matters is not what the body
computes -- `singlerot()` is tested elsewhere, and both examples are
hours-tier -- but that the body and everything the call sites broadcast to it
**survive the transport parfor needs**.

The second property is the pair of constants that tells the two call sites
apart. The two .m bodies differ in exactly two scalar literals -- the 14N
overtone carrier offset (8e3 glycine, 46.30e3 valine) and the sweep half-width
(4e3 glycine, 15e3 valine) -- and they land as ADJACENT floats in the
broadcast tuple. A call site that swapped them would put the sweep window in
the wrong place and return a near-empty spectrum with no error at all, so both
pairs are asserted in both slots at both sites, from the source text.

The third is the index map. cpmas_glycine_match_2.m writes
`intensities(nk)` with `[n,k]=ind2sub([R C],nk)`, and MATLAB linear indexing
is column-major, so n is the fast index. The Python body uses
np.unravel_index, which is C-order, so k is the fast index. Both are
bijections onto the same cells with the same value per cell, so only the visit
order differs -- but the call site's reshape must then be the C-order inverse.
At the real sites R == C == 50, and there a Fortran-order reshape returns the
transpose of the right matrix: same shape, plausible image, axes swapped.

The grid here is NON-SQUARE (4 x 3), which buys exactly two things: a
transposed result no longer fits the preallocation, so the slice assignment
raises rather than accepting it, and a Fortran-order reshape scrambles the
values instead of transposing them, which is what
test_a_fortran_reshape_of_the_same_results_is_wrong sees. It does not change
the shape -- `reshape((4, 3), order='F')` is still (4, 3).

What it does not buy is any defence of the body's own two indices.
`rf_powers[n]` and `spin_rates[k]` differ only at a cell where n != k, and
three of these twelve cells -- nk = 0, 4 and 8 -- sit on the diagonal where the
two coincide. Both per-cell assertions are therefore parametrised over ALL
twelve cells, with an explicit negative on the off-diagonal ones. One cell is
not enough: nk = 4 is (1, 1), and a body reading rf_powers[k] satisfies it.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast the examples build pickles too, including the pulse-sequence
  handle, which is the one element that looks like it should not;
- `np.array(results).reshape(shape)` is the exact inverse of the body's own
  `np.unravel_index`, and `order='F'` is not;
- `rf_powers` is read at n and `spin_rates` at k, at every cell of the grid
  rather than at one convenient one;
- the finished matrix equals one built from RF_POWERS and SPIN_RATES directly,
  and not only one built by calling the body a second time;
- each call site passes its own constant pair, in the .m's own order;
- neither constant is baked into the body, and 55e3 -- which both .m files
  agree on -- still is;
- a swap of the two constants changes what the body sets, so the pair really
  is not interchangeable;
- `sum(real(spectrum))`, in that order, and the 'qnmr' assumption string;
- a lambda written in the body's place is still refused -- the guard on the
  premise.

Coverage: the transport contract, the index map and the promoted constants.
"""

from __future__ import annotations

import ast
import inspect
import pathlib
import pickle

import numpy as np
import pytest

from conftest import needs_a_pool
from spintropy import overtone_cp, parfor
from spintropy.examples.nmr_overtone import overtone_cp_intensity as module
from spintropy.examples.nmr_overtone.overtone_cp_intensity import overtone_cp_intensity
from spintropy.kernel.utilities import parallel

EXAMPLES = pathlib.Path(module.__file__).parent

# The two .m files whose parfor bodies this one function serves, with the
# (rf_frq_offset, sweep_halfwidth) pair each of them promotes.
CALL_SITES = {
    'cpmas_glycine_match_2.py': (8e3, 4e3),
    'cpmas_valine_match_2.py': (46.30e3, 15e3),
}

# The magic angle both examples compute before the loop
THETA = np.arctan(np.sqrt(2))

# A deliberately non-square grid: at the real sites R == C == 50, which makes
# every transposed index map invisible.
RF_POWERS = np.array([10.0, 20.0, 30.0, 40.0])
SPIN_RATES = np.array([1.0, 2.0, 3.0])

# Every cell of that grid, as (nk, n, k). nk = 0, 4 and 8 land on the diagonal, where n == k and a
# body that read the wrong array would agree with the right one, so the per-cell assertions sweep all
# twelve rather than picking one
CELLS = [
    (nk, *map(int, np.unravel_index(nk, (len(RF_POWERS), len(SPIN_RATES)))))
    for nk in range(len(RF_POWERS) * len(SPIN_RATES))
]

# The nine cells where n != k, which is where a swapped index is visible at all.
OFF_DIAGONAL_CELLS = [(nk, n, k) for nk, n, k in CELLS if n != k]

# Of those, the six where `spin_rates[n]` is also a legal read. len(SPIN_RATES)
# is 3, so n == 3 is past the end and that swap raises instead of computing.
CELLS_WHERE_THE_RATE_SWAP_IS_IN_RANGE = [(nk, n, k) for nk, n, k in OFF_DIAGONAL_CELLS if n < len(SPIN_RATES)]

PARAMETERS = {'npoints': 256, 'zerofill': 256, 'spins': ['14N']}
SPIN_SYSTEM: dict = {'sys': {}}


def _index_algorithm(nk, rf_powers, spin_rates):
    """Stand-in for the real body: its C-order index map and nothing else.

    Returns a number that identifies the (n, k) cell uniquely, so a reshape
    in the wrong order is visible in every element.
    """
    n, k = np.unravel_index(nk, (len(rf_powers), len(spin_rates)))
    return 100.0 * (n + 1) + (k + 1)


@pytest.fixture
def recorded(monkeypatch):
    """Run the body with `singlerot` replaced by a recorder.

    The stub returns a complex two-point spectrum built from the two fields
    the loop item actually drives, so `sum(real(spectrum))` comes back as
    `rf_pwr[1] + rate` -- a value that identifies (n, k) -- while the
    imaginary part is a constant that a missing `real` would let through.
    """

    seen = []

    def fake_singlerot(spin_system, sequence, localpar, assumptions):
        seen.append((spin_system, sequence, dict(localpar), assumptions))
        return np.array([localpar['rf_pwr'][1], localpar['rate']]) + 1j * np.array([7.0, 11.0])

    monkeypatch.setattr(module, 'singlerot', fake_singlerot)
    return seen


def _run(nk, offset=8e3, halfwidth=4e3, parameters=None):
    """One call of the real body on the non-square test grid."""
    return overtone_cp_intensity(
        nk,
        RF_POWERS,
        SPIN_RATES,
        PARAMETERS if parameters is None else parameters,
        THETA,
        offset,
        halfwidth,
        SPIN_SYSTEM,
        overtone_cp,
    )


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(overtone_cp_intensity)) is overtone_cp_intensity

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert overtone_cp_intensity.__qualname__ == 'overtone_cp_intensity'
        assert overtone_cp_intensity.__closure__ is None

    def test_the_pulse_sequence_handle_pickles(self):
        """The one broadcast element that looks like it should not.

        The .m already passes @overtone_cp as an argument of singlerot, so
        lifting it into the broadcast is faithful -- but only because a
        spintropy function is importable and pickles by qualified name.
        """
        assert pickle.loads(pickle.dumps(overtone_cp)) is overtone_cp

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The exact tuple cpmas_glycine_match_2.py hands parfor."""
        broadcast = (RF_POWERS, SPIN_RATES, PARAMETERS, THETA, 8e3, 4e3, SPIN_SYSTEM, overtone_cp)
        assert parallel._refuse_unpicklable(overtone_cp_intensity, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast = (
            RF_POWERS,
            SPIN_RATES,
            PARAMETERS,
            THETA,
            8e3,
            4e3,
            SPIN_SYSTEM,
            lambda spin_system, parameters: None,
        )
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(overtone_cp_intensity, broadcast)
        assert 'functools.partial' in str(caught.value)


class TestTheIndexMapAndItsInverse:
    """C-order both ways, or the finished matrix is transposed."""

    @pytest.mark.parametrize('shape', [(4, 3), (3, 4), (1, 7), (7, 1), (50, 50)])
    def test_a_c_order_reshape_inverts_unravel_index(self, shape):
        """The arithmetic on its own, with no body and no simulation.

        `np.unravel_index(i*C + j, (R, C))` is `(i, j)`, and a C-order reshape
        puts `results[i*C + j]` at `[i, j]`. That is the whole claim the call
        sites rest on.
        """
        rows, cols = shape
        values = np.arange(rows * cols, dtype=float) * 1.5
        grid = np.zeros(shape)
        for nk in range(rows * cols):
            n, k = np.unravel_index(nk, shape)
            grid[n, k] = values[nk]
        assert np.array_equal(values.reshape(shape), grid)

    def test_a_fortran_order_reshape_does_not(self):
        """The failure this test class exists to make impossible."""
        shape = (4, 3)
        values = np.arange(12, dtype=float) * 1.5
        grid = np.zeros(shape)
        for nk in range(12):
            n, k = np.unravel_index(nk, shape)
            grid[n, k] = values[nk]
        assert not np.array_equal(values.reshape(shape, order='F'), grid)

    def test_a_square_grid_hides_the_order_in_the_shape_but_not_the_values(self):
        """Why every assertion here is non-square: at 50x50 both orders fit."""
        values = np.arange(2500, dtype=float)
        c_order = values.reshape((50, 50))
        f_order = values.reshape((50, 50), order='F')
        assert c_order.shape == f_order.shape
        assert np.array_equal(f_order, c_order.T)
        assert not np.array_equal(f_order, c_order)

    def test_a_transposed_result_no_longer_fits_this_preallocation(self):
        """The other thing the non-square grid buys, and the reason the call
        sites slice-assign instead of rebinding.

        At the real 50x50 sites a transposed matrix assigns without a word; on
        a 4x3 grid it cannot, so the preallocation is itself a check.
        """
        rows, cols = len(RF_POWERS), len(SPIN_RATES)
        assert rows != cols, 'the point of this test is that the grid is not square'

        right = np.arange(rows * cols, dtype=float).reshape((rows, cols))
        with pytest.raises(ValueError):
            np.zeros((rows, cols))[:] = right.T

        # The 50x50 case, which does not raise -- that is the whole hazard.
        np.zeros((50, 50))[:] = np.arange(2500, dtype=float).reshape((50, 50)).T

    def test_the_migrated_matrix_equals_the_serial_transliteration(self, recorded):
        """A serial loop over the cells, against parfor plus the reshape."""
        rows, cols = len(RF_POWERS), len(SPIN_RATES)

        serial = np.zeros((rows, cols))
        for nk in range(rows * cols):
            n, k = np.unravel_index(nk, (rows, cols))
            serial[n, k] = _run(nk)

        results = parfor(
            overtone_cp_intensity,
            range(rows * cols),
            (RF_POWERS, SPIN_RATES, PARAMETERS, THETA, 8e3, 4e3, SPIN_SYSTEM, overtone_cp),
            serial=True,
        )
        migrated = np.zeros((rows, cols))
        migrated[:] = np.array(results).reshape(migrated.shape)
        assert np.array_equal(migrated, serial)

    def test_the_migrated_matrix_is_the_one_the_two_arrays_imply(self, recorded):
        """The independent expectation the test above cannot be.

        `test_the_migrated_matrix_equals_the_serial_transliteration` builds
        both of its sides by calling the body, so an index bug inside the body
        cancels out and it sees nothing. This one is built from RF_POWERS and
        SPIN_RATES directly: the stub returns `[rf_pwr[1], rate]` plus a
        constant imaginary part, so cell (n, k) must come back as
        `2*pi*rf_powers[n]/sin(theta) - spin_rates[k]`.
        """
        rows, cols = len(RF_POWERS), len(SPIN_RATES)
        expected = np.array(
            [[2 * np.pi * RF_POWERS[n] / np.sin(THETA) - SPIN_RATES[k] for k in range(cols)] for n in range(rows)]
        )

        results = parfor(
            overtone_cp_intensity,
            range(rows * cols),
            (RF_POWERS, SPIN_RATES, PARAMETERS, THETA, 8e3, 4e3, SPIN_SYSTEM, overtone_cp),
            serial=True,
        )
        assert np.array_equal(np.array(results).reshape((rows, cols)), expected)

    def test_a_fortran_reshape_of_the_same_results_is_wrong(self, recorded):
        rows, cols = len(RF_POWERS), len(SPIN_RATES)
        serial = np.zeros((rows, cols))
        for nk in range(rows * cols):
            n, k = np.unravel_index(nk, (rows, cols))
            serial[n, k] = _run(nk)

        results = parfor(
            overtone_cp_intensity,
            range(rows * cols),
            (RF_POWERS, SPIN_RATES, PARAMETERS, THETA, 8e3, 4e3, SPIN_SYSTEM, overtone_cp),
            serial=True,
        )
        assert not np.array_equal(np.array(results).reshape((rows, cols), order='F'), serial)

    def test_the_slice_assignment_keeps_the_preallocated_dtype(self, recorded):
        """`intensities` is float64; the results must not be allowed to set it."""
        rows, cols = len(RF_POWERS), len(SPIN_RATES)
        intensities = np.zeros((rows, cols))
        results = parfor(
            overtone_cp_intensity,
            range(rows * cols),
            (RF_POWERS, SPIN_RATES, PARAMETERS, THETA, 8e3, 4e3, SPIN_SYSTEM, overtone_cp),
            serial=True,
        )
        intensities[:] = np.array(results).reshape(intensities.shape)
        assert intensities.dtype == np.float64
        assert intensities.shape == (rows, cols)

    @needs_a_pool
    def test_both_paths_return_the_same_list_in_item_order(self):
        """Item-order collection, so the reshape means the same thing on both."""
        serial = parfor(_index_algorithm, range(12), (RF_POWERS, SPIN_RATES), serial=True)
        concurrent = parfor(_index_algorithm, range(12), (RF_POWERS, SPIN_RATES), serial=False)
        assert serial == concurrent
        assert np.array_equal(
            np.array(concurrent).reshape((4, 3)),
            np.array([[101.0, 102.0, 103.0], [201.0, 202.0, 203.0], [301.0, 302.0, 303.0], [401.0, 402.0, 403.0]]),
        )


class TestTheTwoPromotedConstantsAreNotInterchangeable:
    """The merge's whole risk, exercised in the body rather than assumed away."""

    def test_the_offset_sets_rf_frq_and_the_halfwidth_sets_the_sweep(self, recorded):
        _run(0, offset=1000.0, halfwidth=7.0)
        localpar = recorded[0][2]
        assert localpar['rate'] == -SPIN_RATES[0]
        assert localpar['rf_frq'] == 1000.0 - 2 * localpar['rate']
        assert localpar['sweep'] == [localpar['rf_frq'] - 7.0, localpar['rf_frq'] + 7.0]

    def test_swapping_the_two_changes_what_the_body_sets(self, recorded):
        _run(0, offset=1000.0, halfwidth=7.0)
        _run(0, offset=7.0, halfwidth=1000.0)
        straight, swapped = recorded[0][2], recorded[1][2]
        assert straight['rf_frq'] != swapped['rf_frq']
        assert straight['sweep'] != swapped['sweep']

    @pytest.mark.parametrize('pair', sorted(CALL_SITES.values()))
    def test_the_sweep_window_is_centred_on_the_carrier(self, recorded, pair):
        """A swap at a real site would leave the window off the carrier."""
        offset, halfwidth = pair
        _run(5, offset=offset, halfwidth=halfwidth)
        localpar = recorded[0][2]
        lower, upper = localpar['sweep']
        assert (lower + upper) / 2 == localpar['rf_frq']
        assert upper - lower == 2 * halfwidth

    def test_neither_sites_constants_are_baked_into_the_body(self):
        """A literal left behind would make one call site's argument dead."""
        source = inspect.getsource(overtone_cp_intensity)
        for literal in ('8e3', '4e3', '46.30e3', '15e3'):
            assert literal not in source, f'{literal} must be a parameter, not body text'

    def test_the_constant_both_dot_m_files_agree_on_stays_a_literal(self):
        """55e3 is the fixed first element of rf_pwr in both .m files."""
        source = inspect.getsource(overtone_cp_intensity)
        assert '55e3' in source


class TestTheBodyRoutesTheStatementsAsTheDotMDoes:
    """The arithmetic, against a stub. Nothing physical runs."""

    @pytest.mark.parametrize('nk, n, k', CELLS)
    def test_the_power_setting_scales_by_two_pi_over_sin_theta(self, recorded, nk, n, k):
        """The .m's rf_pwr is 2*pi*[55e3 rf_powers(n)]/sin(theta) -- rf_powers, read at n.

        Every cell, because the three diagonal ones cannot tell n from k.
        """
        _run(nk)
        expected = 2 * np.pi * np.array([55e3, RF_POWERS[n]]) / np.sin(THETA)
        assert np.array_equal(recorded[0][2]['rf_pwr'], expected)

    @pytest.mark.parametrize('nk, n, k', OFF_DIAGONAL_CELLS)
    def test_the_power_is_read_at_n_and_never_at_k(self, recorded, nk, n, k):
        """The explicit negative. `rf_powers[k]` is in range at every cell of
        this grid, len(SPIN_RATES) being the smaller of the two, so a body that
        used it would run clean and only the value gives it away."""
        _run(nk)
        wrong = 2 * np.pi * np.array([55e3, RF_POWERS[k]]) / np.sin(THETA)
        assert not np.array_equal(recorded[0][2]['rf_pwr'], wrong)

    @pytest.mark.parametrize('nk, n, k', CELLS)
    def test_the_spinning_rate_is_negated(self, recorded, nk, n, k):
        """The .m's localpar.rate=-spin_rates(k). The sign feeds rf_frq too."""
        _run(nk)
        assert recorded[0][2]['rate'] == -SPIN_RATES[k]
        assert recorded[0][2]['rate'] < 0

    @pytest.mark.parametrize('nk, n, k', CELLS_WHERE_THE_RATE_SWAP_IS_IN_RANGE)
    def test_the_rate_is_read_at_k_and_never_at_n(self, recorded, nk, n, k):
        """The explicit negative, at the six cells where `spin_rates[n]` is a
        legal read. At the three off-diagonal cells with n == 3 that read is
        past the end of spin_rates, so the assertion above catches the swap
        with an IndexError raised inside the body instead."""
        _run(nk)
        assert recorded[0][2]['rate'] != -SPIN_RATES[n]

    def test_the_sequence_handle_and_the_qnmr_literal_reach_singlerot(self, recorded):
        """The .m's singlerot(spin_system,@overtone_cp,localpar,'qnmr')."""
        _run(0)
        spin_system, sequence, _, assumptions = recorded[0]
        assert spin_system is SPIN_SYSTEM
        assert sequence is overtone_cp
        assert assumptions == 'qnmr'

    def test_the_result_is_the_real_part_summed(self, recorded):
        """sum(real(spectrum)), not real(sum(...)) and not sum(spectrum)."""
        out = _run(0)
        localpar = recorded[0][2]
        assert out == localpar['rf_pwr'][1] + localpar['rate']
        assert not np.iscomplexobj(out)

    def test_the_copy_of_parameters_is_shallow_and_the_broadcast_is_untouched(self, recorded):
        """MATLAB's `localpar=parameters` is copy-on-write; the body rebinds
        four keys and must leave the caller's dict alone."""
        parameters = {'npoints': 256, 'spins': ['14N']}
        _run(0, parameters=parameters)
        assert parameters == {'npoints': 256, 'spins': ['14N']}
        localpar = recorded[0][2]
        assert set(localpar) - set(parameters) == {'rf_pwr', 'rate', 'rf_frq', 'sweep'}
        assert localpar['spins'] is parameters['spins']

    def test_every_cell_is_visited_exactly_once(self):
        """A bijection, which is what makes the visit order unobservable."""
        rows, cols = len(RF_POWERS), len(SPIN_RATES)
        visited = [tuple(int(i) for i in np.unravel_index(nk, (rows, cols))) for nk in range(rows * cols)]
        assert sorted(visited) == sorted((n, k) for n in range(rows) for k in range(cols))


class TestEveryCallSitePassesItsOwnPair:
    """The two examples whose .m parfor bodies this function replaces.

    A site that quietly reverted to an inline loop, or that swapped the two
    adjacent floats, would still produce a full matrix and would still pass
    its own smoke check.
    """

    @pytest.mark.parametrize('filename, pair', sorted(CALL_SITES.items()))
    def test_the_site_calls_parfor_with_this_body_and_its_own_constants(self, filename, pair):
        tree = ast.parse((EXAMPLES / filename).read_text())

        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'parfor'
        ]
        assert len(calls) == 1, f'{filename} should have exactly one parfor call'

        call = calls[0]
        assert isinstance(call.args[0], ast.Name) and call.args[0].id == 'overtone_cp_intensity'

        # The broadcast tuple, positionally: rf_powers, spin_rates, parameters,
        # theta, rf_frq_offset, sweep_halfwidth, spin_system, sequence.
        broadcast = call.args[2]
        assert isinstance(broadcast, ast.Tuple)
        assert len(broadcast.elts) == 8
        assert [element.id for element in broadcast.elts[:4]] == ['rf_powers', 'spin_rates', 'parameters', 'theta']
        assert ast.literal_eval(broadcast.elts[4]) == pair[0]
        assert ast.literal_eval(broadcast.elts[5]) == pair[1]
        assert [element.id for element in broadcast.elts[6:]] == ['spin_system', 'overtone_cp']

    @pytest.mark.parametrize('filename, pair', sorted(CALL_SITES.items()))
    def test_the_pair_is_in_the_dot_m_order_and_not_swapped(self, filename, pair):
        """`rf_frq` first, `sweep` second, as in the .m. The two differ at
        both sites, so a swap is detectable from the source alone."""
        tree = ast.parse((EXAMPLES / filename).read_text())
        broadcast = next(
            node.args[2]
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'parfor'
        )
        offset, halfwidth = ast.literal_eval(broadcast.elts[4]), ast.literal_eval(broadcast.elts[5])
        assert (offset, halfwidth) == pair
        assert offset != halfwidth
        assert (halfwidth, offset) != pair

    @pytest.mark.parametrize('filename', sorted(CALL_SITES))
    def test_the_site_takes_no_reduction_and_no_initial(self, filename):
        """A pure index-assign takes neither, and _grumble refuses `initial`
        without `reduction`."""
        tree = ast.parse((EXAMPLES / filename).read_text())
        call = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'parfor'
        )
        assert not call.keywords

    @pytest.mark.parametrize('filename', sorted(CALL_SITES))
    def test_the_site_reshapes_in_c_order_into_its_own_preallocation(self, filename):
        """The .m's preallocation of `intensities` must survive, and the
        reshape must be the body's index map read backwards."""
        source = (EXAMPLES / filename).read_text()
        assert 'intensities = np.zeros((len(rf_powers), len(spin_rates)))' in source
        assert 'intensities[:] = np.array(results).reshape(intensities.shape)' in source
        assert "order='F'" not in source
        assert 'intensities = np.array(' not in source

    @pytest.mark.parametrize('filename', sorted(CALL_SITES))
    def test_the_site_no_longer_calls_singlerot_itself(self, filename):
        """The body owns the simulation; a call here would mean a second loop
        at the call site."""
        source = (EXAMPLES / filename).read_text()
        assert 'singlerot' not in source
        assert 'for nk in range' not in source


class TestTheSignatureMatchesTheCallSites:
    """A drift here would be a TypeError hours into a simulation."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        names = list(inspect.signature(overtone_cp_intensity).parameters)
        assert names == [
            'nk',
            'rf_powers',
            'spin_rates',
            'parameters',
            'theta',
            'rf_frq_offset',
            'sweep_halfwidth',
            'spin_system',
            'sequence',
        ]

    def test_the_module_defines_exactly_one_function(self):
        """One function per distinct .m loop-body text: a second body that
        drifted in here would be invisible at the call sites."""
        defined = [
            name
            for name, obj in vars(module).items()
            if callable(obj) and getattr(obj, '__module__', None) == module.__name__
        ]
        assert defined == ['overtone_cp_intensity']
