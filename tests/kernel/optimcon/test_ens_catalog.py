"""`ens_catalog` against MATLAB R2025b, row for row.

Target: src/spintropy/kernel/optimcon/ens_catalog.py

Every expected value below comes from `kernel/optimcon/ens_catalog.m`
**executed** in MATLAB R2025b, transcribed into
`tests/reference_data/ens_catalog_reference.json`. Nothing here was written
from `ens_catalog`'s own output, which is the point: a wrong row order is
invisible to a test written the other way round, because both orders are
permutations of the same set and every fidelity still averages.

The headline is the `rho_ens` branch, whose de-duplication in `ens_catalog.m` is

```matlab
catalog=unique(catalog,'rows','stable');
```

-- FIRST-OCCURRENCE order, where `np.unique(catalog, axis=0)` SORTS. Stable
nests the drift index fastest, sorted nests it slowest, so the two disagree the
moment two non-state ensemble dimensions exceed one:
`TestTheSortedIdiomIsTheDefectItReplaces` pins MATLAB's own measurement of
that -- 10 of 12 rows wrong on golden case D1, 12 of 16 on D2.

Seven of the 33 golden cases exercise the ensemble budget, whose draw comes
from MATLAB's Mersenne Twister `randperm` and cannot be reproduced in numpy
(`DIV: 409bf241bbc9c545489be4`).
Those cases are still checked hard: MATLAB's drawn rows are shown to be
exactly `full_catalog[randperm - 1]`, which verifies `ens_catalog`'s UNDRAWN
catalog on the budget cases too, and `ens_catalog` is required to draw the right
number of distinct rows from that same catalog.
"""

from __future__ import annotations

import numpy as np
import pytest

from _reference import load_reference
from spintropy.kernel.optimcon.ens_catalog import _distortion_rows, ens_catalog


def _identity(waveform):
    """A stand-in distortion function; `ens_catalog` never calls one."""

    return waveform


def _ens_corrs(raw: str):
    """The oracle's printed form of `control.ens_corrs`, back into Python."""

    # A bare MATLAB char row is a bare Python string, not a list
    if raw.startswith('(char)'):
        return raw.split(' ', 1)[1].strip()

    # Everything else is a cell array, printed as {a,b,...}
    inner = raw.replace('(empty cell)', '').strip().strip('{}').strip()
    return [name for name in inner.split(',') if name]


def _control(inputs: dict) -> dict:
    """A `control` dict carrying the shapes the oracle case was built from."""

    # Distortion is a flat list for one chain and a list of lists for an ensemble
    n_dist = inputs['n_distortions']
    if n_dist == 0:
        distortion: list = []
    elif n_dist == 1:
        distortion = [_identity]
    else:
        distortion = [[_identity] for _ in range(n_dist)]

    # optimcon() stores zeros((1, 0)) when no phase cycle was supplied
    n_phase = inputs['n_phase_specs']
    phase_cycle = np.zeros((1, 0)) if n_phase == 1 else np.zeros((n_phase, 3))

    # Only the sizes of these are read, never their contents
    return {
        'rho_init': [None] * inputs['numel_rho_init'],
        'ndrifts': inputs['ndrifts'],
        'pwr_levels': np.zeros(inputs['numel_pwr_levels']),
        'offsets': [np.zeros(numel) for numel in inputs['offsets_cell_numels']],
        'phase_cycle': phase_cycle,
        'distortion': distortion,
        'ens_corrs': _ens_corrs(inputs['ens_corrs_raw']),
        'budget': float(inputs['budget']),
    }


def _matlab_catalog(case: dict) -> np.ndarray:
    """The oracle's catalog for one case, as an int64 array."""

    return np.array(case['catalog'], dtype=np.int64).reshape(case['catalog_shape'][0], case['catalog_shape'][1])


def _drew(case: dict) -> bool:
    """Whether MATLAB applied a budget draw, decided WITHOUT running `ens_catalog`.

    Every budgeted golden case has an empty `ens_corrs`, so the undrawn row
    count is the product of `ens_sizes`; a shorter MATLAB catalog than that
    means `randperm` ran.
    """

    # A correlation filter also shortens the catalog, so restrict the test
    if _ens_corrs(case['inputs']['ens_corrs_raw']):
        return False
    return case['catalog_shape'][0] < int(np.prod(case['ens_sizes']))


@pytest.fixture(scope='module')
def oracle() -> dict:
    """MATLAB R2025b's own answers, committed under tests/reference_data/."""

    return load_reference('ens_catalog_reference')


@pytest.fixture(scope='module')
def full_cases(oracle) -> list:
    """The golden cases MATLAB returned in full, with no budget draw."""

    return [case for case in oracle['cases'] if 'catalog' in case and not _drew(case)]


@pytest.fixture(scope='module')
def drawn_cases(oracle) -> list:
    """The golden cases where MATLAB's `randperm` selected a subset."""

    return [case for case in oracle['cases'] if 'catalog' in case and _drew(case)]


class TestTheOracleIsTheOneWeThinkItIs:
    """A guard on the fixture itself, so a truncated file cannot pass silently."""

    def test_it_carries_every_case_the_probe_emitted(self, oracle):
        """33 cases and 13 grumble probes, from ens_catalog.m at 03c62c4e."""

        assert oracle['source'] == 'Spinach-main-live/kernel/optimcon/ens_catalog.m at 03c62c4e'
        assert oracle['matlab_version'].startswith('25.2.0')
        assert len(oracle['cases']) == 33
        assert len(oracle['grumble']) == 13

    def test_the_partition_covers_every_case(self, oracle, full_cases, drawn_cases):
        """26 full catalogs and 7 budget draws, and nothing falls between them."""

        assert len(full_cases) == 26
        assert len(drawn_cases) == 7
        assert len(full_cases) + len(drawn_cases) == len(oracle['cases'])

    def test_the_column_order_is_the_one_the_port_documents(self, oracle):
        """`ens_sizes` is a join key, so its order is load-bearing."""

        assert oracle['column_order'] == ['state_pair', 'drift', 'power', 'offset', 'phase', 'distortion']


class TestTheCatalogMatchesMatlabRowForRow:
    """The 26 golden cases MATLAB returned without a budget draw."""

    def test_every_full_case_reproduces_exactly(self, full_cases):
        """Row for row, element for element, 1-based as MATLAB emitted it."""

        mismatched = []
        for case in full_cases:
            catalog, _ = ens_catalog(_control(case['inputs']))
            expected = _matlab_catalog(case)
            if catalog.shape != expected.shape or not np.array_equal(catalog, expected):
                mismatched.append(case['label'])
        assert mismatched == []

    def test_every_case_reproduces_ens_sizes(self, oracle):
        """The six-element grid, in the `.m`'s column order, on all 33 cases."""

        mismatched = []
        for case in oracle['cases']:
            if 'ens_sizes' not in case:
                continue
            _, ens_sizes = ens_catalog(_control(case['inputs']))
            if ens_sizes.tolist() != case['ens_sizes']:
                mismatched.append((case['label'], ens_sizes.tolist(), case['ens_sizes']))
        assert mismatched == []

    def test_the_catalog_is_integer_and_one_based(self, full_cases):
        """Consumers subtract one; a float catalog would index but not compare."""

        for case in full_cases:
            catalog, _ = ens_catalog(_control(case['inputs']))
            assert catalog.dtype.kind == 'i'
            assert catalog.shape[1] == 6
            if catalog.size:
                assert catalog.min() >= 1

    def test_ens_sizes_is_a_six_element_integer_vector(self, oracle):
        """`[1 x 6]` in the `.m`; a flat six here."""

        _, ens_sizes = ens_catalog(_control(oracle['cases'][0]['inputs']))
        assert ens_sizes.shape == (6,)
        assert ens_sizes.dtype.kind == 'i'


class TestTheSortedIdiomIsTheDefectItReplaces:
    """`np.unique(catalog, axis=0)` is not `unique(catalog,'rows','stable')`."""

    def test_matlab_says_stable_and_sorted_disagree(self, oracle):
        """MATLAB computed both and compared them itself: D1 and D2 both differ."""

        for tag in ('D1', 'D2'):
            block = oracle['rho_ens_stable_vs_sorted'][tag]
            assert block['stable_equals_sorted'] == '0'
            stable = np.array(block['final_STABLE']['rows'], dtype=np.int64)
            sorted_rows = np.array(block['final_SORTED']['rows'], dtype=np.int64)
            assert not np.array_equal(stable, sorted_rows)

    def test_the_sorted_variant_is_wrong_on_ten_of_twelve_and_twelve_of_sixteen(self, oracle):
        """The measured size of the defect, from MATLAB's own two catalogs."""

        wrong = {}
        for tag in ('D1', 'D2'):
            block = oracle['rho_ens_stable_vs_sorted'][tag]
            stable = np.array(block['final_STABLE']['rows'], dtype=np.int64)
            sorted_rows = np.array(block['final_SORTED']['rows'], dtype=np.int64)
            wrong[tag] = (int((stable != sorted_rows).any(axis=1).sum()), stable.shape[0])
        assert wrong == {'D1': (10, 12), 'D2': (12, 16)}

    def test_the_port_returns_matlabs_stable_catalog_not_its_sorted_one(self, oracle):
        """The whole point of `np.sort(return_index)`."""

        for tag in ('D1', 'D2'):
            block = oracle['rho_ens_stable_vs_sorted'][tag]
            case = next(c for c in oracle['cases'] if c['label'].startswith(tag + ' '))
            catalog, _ = ens_catalog(_control(case['inputs']))
            stable = np.array(block['final_STABLE']['rows'], dtype=np.int64)
            sorted_rows = np.array(block['final_SORTED']['rows'], dtype=np.int64)
            assert np.array_equal(catalog, stable)
            assert not np.array_equal(catalog, sorted_rows)

    def test_return_index_is_what_makes_the_indices_first_occurrences(self):
        """numpy's scalar path switches to mergesort only when `return_index=True`.

        Guards the one line a reader is most likely to "simplify"; a brute-force
        first-occurrence scan is the definition being asserted against.
        """

        rows = np.random.default_rng(20260902).integers(0, 4, size=(400, 3))
        _, first_seen = np.unique(rows, axis=0, return_index=True)
        by_idiom = rows[np.sort(first_seen)]

        seen: list = []
        by_definition = []
        for row in rows:
            key = tuple(int(value) for value in row)
            if key not in seen:
                seen.append(key)
                by_definition.append(row)
        assert np.array_equal(by_idiom, np.array(by_definition))

    def test_sorted_false_is_not_first_occurrence(self):
        """A trap the reconnaissance measured: `sorted=False` means unspecified."""

        rows = np.array([[3, 9], [1, 1], [2, 5], [1, 1]], dtype=np.int64)
        _, first_seen = np.unique(rows, axis=0, return_index=True)
        assert np.array_equal(rows[np.sort(first_seen)], np.array([[3, 9], [1, 1], [2, 5]]))
        assert not np.array_equal(np.unique(rows, axis=0), np.array([[3, 9], [1, 1], [2, 5]]))


class TestTheCorrelationFilters:
    """`rho_drift` and `power_drift`, and every combination the oracle covers."""

    def test_rho_drift_keeps_only_the_diagonal_of_columns_one_and_two(self, oracle):
        """`catalog(catalog(:,1)~=catalog(:,2),:)=[]`, on golden case E1."""

        case = next(c for c in oracle['cases'] if c['label'].startswith('E1 '))
        catalog, _ = ens_catalog(_control(case['inputs']))
        assert np.array_equal(catalog, _matlab_catalog(case))
        assert np.all(catalog[:, 0] == catalog[:, 1])

    def test_power_drift_keeps_only_the_diagonal_of_columns_three_and_two(self, oracle):
        """`catalog(catalog(:,3)~=catalog(:,2),:)=[]`, on golden case E2."""

        case = next(c for c in oracle['cases'] if c['label'].startswith('E2 '))
        catalog, _ = ens_catalog(_control(case['inputs']))
        assert np.array_equal(catalog, _matlab_catalog(case))
        assert np.all(catalog[:, 2] == catalog[:, 1])

    def test_the_filters_do_not_depend_on_the_order_they_are_listed_in(self, oracle):
        """E3 and E4 are the same two filters, listed both ways round."""

        e3 = next(c for c in oracle['cases'] if c['label'].startswith('E3 '))
        e4 = next(c for c in oracle['cases'] if c['label'].startswith('E4 '))
        assert np.array_equal(_matlab_catalog(e3), _matlab_catalog(e4))
        assert np.array_equal(ens_catalog(_control(e3['inputs']))[0], _matlab_catalog(e3))
        assert np.array_equal(ens_catalog(_control(e4['inputs']))[0], _matlab_catalog(e4))

    def test_a_bare_string_ens_corrs_still_triggers_the_branch(self, oracle):
        """Golden case E7: MATLAB's `ismember(char,char)` fires, and so does `in`."""

        case = next(c for c in oracle['cases'] if c['label'].startswith('E7 '))
        assert _ens_corrs(case['inputs']['ens_corrs_raw']) == 'rho_ens'
        assert np.array_equal(ens_catalog(_control(case['inputs']))[0], _matlab_catalog(case))


class TestTheEmptyAndDegenerateGrids:
    """A zero-row phase cycle or distortion empties the catalog; it is not a 1."""

    def test_a_zero_row_phase_cycle_gives_a_zero_row_catalog(self, oracle):
        """Golden case C1: `ens_sizes(5)` is 0 and the catalog is 0 x 6."""

        case = next(c for c in oracle['cases'] if c['label'].startswith('C1 '))
        catalog, ens_sizes = ens_catalog(_control(case['inputs']))
        assert ens_sizes.tolist() == [2, 3, 1, 1, 0, 1]
        assert catalog.shape == (0, 6)

    def test_a_zero_row_distortion_gives_a_zero_row_catalog(self, oracle):
        """Golden case C2: `ens_sizes(6)` is 0 and the catalog is 0 x 6."""

        case = next(c for c in oracle['cases'] if c['label'].startswith('C2 '))
        catalog, ens_sizes = ens_catalog(_control(case['inputs']))
        assert ens_sizes.tolist() == [2, 3, 1, 1, 1, 0]
        assert catalog.shape == (0, 6)

    def test_the_default_empty_phase_cycle_optimcon_stores_counts_as_one(self):
        """`size(zeros(1,0),1)` is 1, so `optimcon()`'s default must not be a 0."""

        control = _control(
            {
                'numel_rho_init': 2,
                'ndrifts': 1,
                'numel_pwr_levels': 1,
                'offsets_cell_numels': [],
                'n_phase_specs': 1,
                'n_distortions': 1,
                'ens_corrs_raw': '{} (empty cell)',
                'budget': 'Inf',
            }
        )
        assert control['phase_cycle'].shape == (1, 0)
        _, ens_sizes = ens_catalog(control)
        assert int(ens_sizes[4]) == 1

    def test_a_populated_one_row_phase_cycle_also_counts_as_one(self):
        """Only the row count is read; the column count must not matter."""

        control = _control(
            {
                'numel_rho_init': 2,
                'ndrifts': 1,
                'numel_pwr_levels': 1,
                'offsets_cell_numels': [],
                'n_phase_specs': 1,
                'n_distortions': 1,
                'ens_corrs_raw': '{} (empty cell)',
                'budget': 'Inf',
            }
        )
        control['phase_cycle'] = np.zeros((1, 4))
        _, ens_sizes = ens_catalog(control)
        assert int(ens_sizes[4]) == 1

    def test_the_offset_product_is_numel_not_length(self, oracle):
        """Golden case B4 is a cell holding a SCALAR: `numel` is 1, `len` raises."""

        case = next(c for c in oracle['cases'] if c['label'].startswith('B4 '))
        control = _control(case['inputs'])
        control['offsets'] = [0.0]
        catalog, ens_sizes = ens_catalog(control)
        assert int(ens_sizes[3]) == 1
        assert np.array_equal(catalog, _matlab_catalog(case))

    def test_an_empty_offsets_list_gives_one_offset_combination(self, oracle):
        """Golden case B1: `isempty(off_ens_sizes)` takes the `n_offset_vals=1` arm."""

        case = next(c for c in oracle['cases'] if c['label'].startswith('B1 '))
        control = _control(case['inputs'])
        assert control['offsets'] == []
        _, ens_sizes = ens_catalog(control)
        assert int(ens_sizes[3]) == 1

    def test_the_offset_product_multiplies_across_channels(self, oracle):
        """Golden cases B2 (2 x 3 = 6) and B3 (2 x 3 x 2 = 12)."""

        for label, expected in (('B2 ', 6), ('B3 ', 12)):
            case = next(c for c in oracle['cases'] if c['label'].startswith(label))
            _, ens_sizes = ens_catalog(_control(case['inputs']))
            assert int(ens_sizes[3]) == expected


class TestTheDistortionRowCount:
    """`size(control.distortion,1)` across the shapes `optimcon()` can store."""

    def test_a_flat_list_of_callables_is_one_chain(self):
        """`optimcon.py` stores `[no_dist]` by default -- MATLAB's 1 x nstages cell."""

        assert _distortion_rows([_identity, _identity, _identity]) == 1

    def test_a_list_of_lists_is_one_row_per_chain(self):
        """Golden case C5 is a 2 x 1 cell, so two rows."""

        assert _distortion_rows([[_identity], [_identity]]) == 2

    def test_an_empty_list_is_zero_rows(self):
        """`size([],1)` and `size({},1)` are both 0; golden case C2 depends on it."""

        assert _distortion_rows([]) == 0

    def test_an_array_is_read_through_its_first_dimension(self):
        """The defensive arm; `optimcon()` refuses a non-list before it is reached."""

        assert _distortion_rows(np.zeros((3, 5))) == 3


class TestTheEnsembleBudget:
    """The draw MATLAB's Mersenne Twister makes, and the part `ens_catalog` can keep."""

    def test_matlabs_drawn_rows_come_from_the_ports_own_full_catalog(self, oracle, drawn_cases):
        """Proves the UNDRAWN catalog is right on the budget cases too.

        `catalog(randperm(n_cases,ens_budget),:)` -- so indexing `ens_catalog`'s full
        catalog by MATLAB's recorded permutation must give MATLAB's output.
        """

        checked = 0
        for case in drawn_cases:
            control = _control(case['inputs'])
            control['budget'] = np.inf
            full, _ = ens_catalog(control)
            expected = _matlab_catalog(case)
            key = f'{full.shape[0]},{expected.shape[0]}'
            perm = oracle['randperm_after_rng_5318008_twister'][key]
            assert np.array_equal(full[np.array(perm, dtype=np.int64) - 1], expected), case['label']
            checked += 1
        assert checked == 7

    def test_the_port_draws_the_right_number_of_distinct_rows(self, drawn_cases):
        """The count and the membership are reproducible; the identities are not."""

        for case in drawn_cases:
            control = _control(case['inputs'])
            catalog, _ = ens_catalog(control)
            control['budget'] = np.inf
            full, _ = ens_catalog(control)
            assert catalog.shape == tuple(case['catalog_shape']), case['label']
            drawn = {tuple(int(v) for v in row) for row in catalog}
            assert len(drawn) == catalog.shape[0], case['label']
            assert drawn <= {tuple(int(v) for v in row) for row in full}, case['label']

    def test_the_fractional_budget_rounds_the_way_matlab_round_does(self, oracle):
        """MATLAB's own six budget rows, ties included: 0.375 -> 5 and 0.875 -> 11.

        Bare `np.round` gives 4 and 10 there, which is why `ens_catalog` corrects the
        tie -- see `DIV: 69167937b7a47595023177`.
        """

        n_cases = oracle['rounding']['n_cases']
        template = {
            'numel_rho_init': 2,
            'ndrifts': 3,
            'numel_pwr_levels': 2,
            'offsets_cell_numels': [],
            'n_phase_specs': 1,
            'n_distortions': 1,
            'ens_corrs_raw': '{} (empty cell)',
            'budget': 'Inf',
        }
        control = _control(template)
        assert ens_catalog(control)[0].shape[0] == n_cases

        for budget, expected_rows in oracle['rounding']['budget_to_rows']:
            control = _control(template)
            control['budget'] = budget
            assert ens_catalog(control)[0].shape[0] == expected_rows, budget

    def test_bare_numpy_round_would_have_been_wrong(self, oracle):
        """The measurement behind the divergence, not an assertion about it."""

        disagreements = [
            (value, matlab)
            for value, matlab in oracle['rounding']['bare_round_on_halves']
            if int(np.round(value)) != matlab
        ]
        assert len(disagreements) == 7

    def test_an_infinite_budget_never_draws(self, oracle):
        """Golden case F5, the shape every unbudgeted optimisation takes."""

        case = next(c for c in oracle['cases'] if c['label'].startswith('F5 '))
        assert np.array_equal(ens_catalog(_control(case['inputs']))[0], _matlab_catalog(case))

    def test_a_budget_at_or_above_the_case_count_never_draws(self, oracle):
        """Golden cases F3 (1.0), F6 (12), F9 (13) and F10 (0.99 -> 12)."""

        for label in ('F3 ', 'F6 ', 'F9 ', 'F10 '):
            case = next(c for c in oracle['cases'] if c['label'].startswith(label))
            catalog, _ = ens_catalog(_control(case['inputs']))
            assert np.array_equal(catalog, _matlab_catalog(case)), label

    def test_a_budget_below_one_member_is_floored_at_one(self, oracle):
        """`max(1,ens_budget)`: golden cases F4 (0.01), F7 (0) and F8 (-1)."""

        for label in ('F4 ', 'F7 ', 'F8 '):
            case = next(c for c in oracle['cases'] if c['label'].startswith(label))
            catalog, _ = ens_catalog(_control(case['inputs']))
            assert catalog.shape == (1, 6), label


class TestThePortIsPureAndReproducible:
    """`ensemble.m`'s grumble recomputes the catalog and refuses to run if it differs."""

    def test_two_calls_on_the_same_control_agree_exactly(self, oracle):
        """Every case, including the budgeted ones, which is where it could fail."""

        for case in oracle['cases']:
            control = _control(case['inputs'])
            first, first_sizes = ens_catalog(control)
            second, second_sizes = ens_catalog(control)
            assert np.array_equal(first, second), case['label']
            assert np.array_equal(first_sizes, second_sizes), case['label']

    def test_the_call_does_not_mutate_the_control_structure(self, oracle):
        """A recompute reads the same fields the build did."""

        case = next(c for c in oracle['cases'] if c['label'].startswith('F11 '))
        control = _control(case['inputs'])
        before = set(control)
        ens_catalog(control)
        assert set(control) == before
        assert control['budget'] == 0.5

    def test_the_draw_does_not_disturb_the_global_numpy_stream(self, oracle):
        """MATLAB saves and restores `rng`; a local `default_rng` needs no such thing."""

        case = next(c for c in oracle['cases'] if c['label'].startswith('F11 '))
        np.random.seed(12345)
        expected = np.random.rand(3).tolist()
        np.random.seed(12345)
        ens_catalog(_control(case['inputs']))
        assert np.random.rand(3).tolist() == expected


class TestGrumble:
    """The 13 probes MATLAB ran, and the byte-identical message all 13 raise."""

    MESSAGE = 'control must be a data structure produced by optimcon.m'

    def test_the_oracle_message_is_the_one_the_port_uses(self, oracle):
        """One message covers both arms of `ens_catalog.m`'s grumble."""

        assert {entry['message'] for entry in oracle['grumble']} == {self.MESSAGE}

    @pytest.mark.parametrize(
        'argument',
        [7.0, ['rho_init'], 'a char row', np.array([]), None, ('rho_init',)],
        ids=['numeric', 'list', 'string', 'empty_array', 'none', 'tuple'],
    )
    def test_a_non_structure_is_refused(self, argument):
        """Oracle probes H1 to H4: `~isstruct(control)`."""

        with pytest.raises(ValueError, match='^control must be a data structure produced by optimcon.m$'):
            ens_catalog(argument)

    @pytest.mark.parametrize(
        'missing',
        ['rho_init', 'ndrifts', 'pwr_levels', 'offsets', 'phase_cycle', 'distortion', 'ens_corrs', 'budget'],
    )
    def test_every_missing_field_is_refused(self, oracle, missing):
        """Oracle probes H5 to H12, one per field, `budget` included."""

        case = oracle['cases'][0]
        control = _control(case['inputs'])
        del control[missing]
        with pytest.raises(ValueError, match='^control must be a data structure produced by optimcon.m$'):
            ens_catalog(control)

    def test_an_empty_structure_is_refused(self):
        """Oracle probe H13."""

        with pytest.raises(ValueError, match='^control must be a data structure produced by optimcon.m$'):
            ens_catalog({})

    def test_the_message_carries_no_trailing_period(self):
        """Both of `ens_catalog.m`'s grumble messages end at `optimcon.m`."""

        with pytest.raises(ValueError) as excinfo:
            ens_catalog({})
        assert str(excinfo.value) == self.MESSAGE
        assert not str(excinfo.value).endswith('.m.')

    def test_a_complete_structure_is_accepted(self, oracle):
        """The negative tests above must not be passing for the wrong reason."""

        catalog, ens_sizes = ens_catalog(_control(oracle['cases'][0]['inputs']))
        assert catalog.shape[1] == 6
        assert ens_sizes.shape == (6,)


class TestTheFlatNamespace:
    """Every public function is reachable from the top-level package."""

    def test_ens_catalog_is_exported(self):
        """`from spintropy import ens_catalog` must resolve to this function."""

        import spintropy

        assert spintropy.ens_catalog is ens_catalog
