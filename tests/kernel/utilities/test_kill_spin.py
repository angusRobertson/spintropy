"""Tests for kernel/utilities/kill_spin.py.

Target: src/spintropy/kernel/utilities/kill_spin.py

`kill_spin` removes the killed particles from `inter['modes']` as well. If the
five per-particle mode vectors and the six particle-pair channels kept their
pre-kill length, every consumer that indexes them with a post-kill particle
number would read another particle's data, and the mode container would
survive even when no bosonic particle was left. These tests cover that block
and its report line, and nothing else: the rest of `kill_spin` is covered by
the `test_dynamic_spin_edit_suite` oracle, and the upstream oracle for the mode
block is `src/spintropy/tests/kernel/test_mode_removal.py`.

Every expected value below is written out from the fixture by hand, not taken
from a run of `kill_spin()`: a mode quantity is `2*pi` times the value the
fixture declares, at the position the surviving particle occupies after the kill.

`test_killing_an_assumed_copy_leaves_the_source_mode_containers_intact` would
pass on a `kill_spin()` that never touches the mode subtree, and has to. It
guards the mode block against writing into a list it read, which neither the
oracle nor the other tests can see, because `assume()` shares those lists with
the system it was called on.
"""

from __future__ import annotations

import copy
import io

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, basis, create, kill_spin

TWO_PI = 2 * np.pi


def _grid(size: int) -> list:
    """An empty MATLAB cell(size): a size x size list of None."""

    return [[None] * size for _ in range(size)]


def _mixed_system() -> dict:
    """C3, 2H, 1H, V3: two modes around two spins, every channel populated.

    The spin-indexed leaves sit on the two spins, so killing 2H (index 1)
    removes a row and a column from every coupling order and an element from
    every field order, and killing either mode leaves the other one behind.
    """

    sys = {'isotopes': ['C3', '2H', '1H', 'V3'], 'magnet': 1, 'output': 'hush', 'disable': ['hygiene']}

    # Spin-indexed leaves of the modulation orders
    tensors = _grid(4)
    tensors[1][1] = np.diag([1.0, 2.0, -3.0])
    tensors[2][2] = np.eye(3)
    tensors[1][2] = np.full((3, 3), 5.0)
    vectors = [None, np.array([[1.0, 2.0, 3.0]]), np.array([[4.0, 5.0, 6.0]]), None]

    # Pair channels on three pairs of particles, exchange and kerr both on the two modes
    exchange = _grid(4)
    exchange[0][3] = 17.0
    kerr = _grid(4)
    kerr[0][3] = 19.0
    longitudinal = _grid(4)
    longitudinal[3][1] = 23.0
    dispersive = _grid(4)
    dispersive[0][2] = 29.0

    # First and second derivative orders, one with a skipped first order
    coupling_mod = _grid(4)
    coupling_mod[0][0] = [tensors, tensors]
    coupling_mod[0][3] = [None, tensors]
    zeeman_mod = _grid(4)
    zeeman_mod[3][3] = [vectors]

    inter = {
        'modes': {
            'frqs': [800.0, None, None, 1300.0],
            'carriers': [10000.0, None, None, 17000.0],
            'anharms': [13.0, None, None, 29.0],
            'exchange': exchange,
            'kerr': kerr,
            'longitudinal': longitudinal,
            'dispersive': dispersive,
            'coupling_mod': coupling_mod,
            'zeeman_mod': zeeman_mod,
        }
    }
    return create(sys, inter)


def _pair_system(isotopes: list[str], frqs: list) -> dict:
    """A system of spins and modes with mode frequencies and nothing else."""

    sys = {'isotopes': isotopes, 'magnet': 1, 'output': 'hush', 'disable': ['hygiene']}
    return create(sys, {'modes': {'frqs': frqs}})


def _isequal(first: object, second: object) -> bool:
    """MATLAB isequal over dict, list, None and array leaves."""

    if isinstance(first, dict) or isinstance(second, dict):
        if not (isinstance(first, dict) and isinstance(second, dict)) or first.keys() != second.keys():
            return False
        return all(_isequal(first[key], second[key]) for key in first)
    if isinstance(first, list) or isinstance(second, list):
        if not (isinstance(first, list) and isinstance(second, list)) or len(first) != len(second):
            return False
        return all(_isequal(a, b) for a, b in zip(first, second))
    if first is None or second is None:
        return first is None and second is None
    return bool(np.array_equal(np.asarray(first), np.asarray(second)))


def _one_leaf_order(size: int, position: int, leaf: np.ndarray) -> list:
    """A size x size coupling order holding one tensor on the diagonal."""

    order = _grid(size)
    order[position][position] = leaf
    return order


def test_mode_vectors_and_pair_channels_follow_the_particle_numbering():
    """Killing a spin shortens every mode vector and removes its row and column from every channel."""

    trimmed = kill_spin(_mixed_system(), [1])
    modes = trimmed['inter']['modes']

    # The five per-particle vectors lose the element of the killed spin
    np.testing.assert_array_equal(modes['frqs'], TWO_PI * np.array([800.0, 0.0, 1300.0]))
    np.testing.assert_array_equal(modes['carriers'], TWO_PI * np.array([10000.0, 0.0, 17000.0]))
    np.testing.assert_array_equal(modes['anharms'], TWO_PI * np.array([13.0, 0.0, 29.0]))
    np.testing.assert_array_equal(modes['damp'], np.zeros(3))
    np.testing.assert_array_equal(modes['dephase'], np.zeros(3))

    # They stay numeric arrays, as zeros(1,nspins) stays numeric in create.m
    for name in ('frqs', 'carriers', 'anharms', 'damp', 'dephase'):
        assert isinstance(modes[name], np.ndarray), name

    # All six channels are 3 x 3 afterwards
    for name in ('exchange', 'kerr', 'longitudinal', 'dispersive', 'coupling_mod', 'zeeman_mod'):
        assert len(modes[name]) == 3, name
        assert all(len(row) == 3 for row in modes[name]), name

    # The mode-mode pairs move to the new V3 column; the 1H partner moves to column 1
    expected_exchange = _grid(3)
    expected_exchange[0][2] = TWO_PI * 17.0
    expected_kerr = _grid(3)
    expected_kerr[0][2] = TWO_PI * 19.0
    expected_dispersive = _grid(3)
    expected_dispersive[0][1] = TWO_PI * 29.0
    assert _isequal(modes['exchange'], expected_exchange)
    assert _isequal(modes['kerr'], expected_kerr)
    assert _isequal(modes['dispersive'], expected_dispersive)

    # The longitudinal partner was the killed spin, so the channel is empty
    assert _isequal(modes['longitudinal'], _grid(3))

    # Killing the cavity instead leaves the phonon as the first mode vector entry after two spins
    trimmed = kill_spin(_mixed_system(), [0])
    np.testing.assert_array_equal(trimmed['inter']['modes']['frqs'], TWO_PI * np.array([0.0, 0.0, 1300.0]))
    assert trimmed['inter']['modes']['exchange'] == _grid(3)


def test_modulation_orders_lose_rows_and_columns_and_field_orders_lose_elements():
    """Coupling orders are particle x particle; field orders are one row of particles."""

    modes = kill_spin(_mixed_system(), [1])['inter']['modes']

    # Each coupling order keeps only the 1H self tensor, now at [1][1]
    order = _one_leaf_order(3, 1, TWO_PI * np.eye(3))
    assert _isequal(modes['coupling_mod'][0][0], [order, order])

    # The skipped first order of the mixed Raman term stays None, not []
    mixed = modes['coupling_mod'][0][2]
    assert mixed[0] is None
    assert _isequal(mixed, [None, order])

    # The field order loses the 2H element and nothing else
    assert _isequal(modes['zeeman_mod'][2][2], [[None, TWO_PI * np.array([[4.0, 5.0, 6.0]]), None]])

    # Every other pair entry is empty
    for name in ('coupling_mod', 'zeeman_mod'):
        filled = {(r, c) for r in range(3) for c in range(3) if modes[name][r][c] is not None}
        assert filled == ({(0, 0), (0, 2)} if name == 'coupling_mod' else {(2, 2)}), name


def test_mode_strength_is_cleared_while_modes_remain():
    """A kill that leaves a bosonic particle removes modes['strength'] and keeps the container."""

    # A spin kill on the mixed system, assumed under a set that writes the strength table
    assumed = assume(_mixed_system(), 'labframe')
    assert 'strength' in assumed['inter']['modes']
    trimmed = kill_spin(copy.deepcopy(assumed), [1])
    assert 'modes' in trimmed['inter']
    assert 'strength' not in trimmed['inter']['modes']

    # A mode kill on a system with no modulation entries at all
    assumed = assume(_pair_system(['C3', '1H', 'V3'], [1000.0, None, 1300.0]), 'cavity')
    assert 'strength' in assumed['inter']['modes']
    trimmed = kill_spin(copy.deepcopy(assumed), [0])
    assert trimmed['comp']['types'] == ['S', 'V']
    assert 'strength' not in trimmed['inter']['modes']


@pytest.mark.parametrize('mode', ['C3', 'V3', 'T3'])
def test_mode_container_goes_with_the_last_mode_and_only_then(mode):
    """The container is removed when no C, V or T particle remains, read from the post-kill types."""

    # Killing the spin leaves the mode, and the container with it
    trimmed = kill_spin(_pair_system(['1H', mode], [None, 1000.0]), [0])
    assert 'modes' in trimmed['inter']
    np.testing.assert_array_equal(trimmed['inter']['modes']['frqs'], np.array([TWO_PI * 1000.0]))

    # Killing the mode leaves a spin-only system
    trimmed = kill_spin(_pair_system(['1H', mode], [None, 1000.0]), [1])
    assert 'modes' not in trimmed['inter']

    # A spin-only system accepts the retention options that a spin-boson one refuses
    rebuilt = assume(basis(trimmed, {'formalism': 'zeeman-hilb', 'approximation': 'none'}), 'nmr', 'zeeman')
    assert rebuilt['inter']['assumptions'] == 'nmr'

    # Killing one of two modes keeps the container
    trimmed = kill_spin(_mixed_system(), [0])
    assert trimmed['comp']['types'] == ['S', 'S', 'V']
    assert 'modes' in trimmed['inter']


def test_killing_an_assumed_copy_leaves_the_source_mode_containers_intact():
    """assume() shares the channel lists with its source, so the block must rebuild, never write into them."""

    original = _mixed_system()
    assumed = assume(original, 'labframe')

    # The aliasing the block has to respect
    assert assumed['inter']['modes']['coupling_mod'] is original['inter']['modes']['coupling_mod']
    assert assumed['inter']['modes']['zeeman_mod'] is original['inter']['modes']['zeeman_mod']

    # The mode subtree of the system assume() shares it with
    snapshot = copy.deepcopy(original['inter']['modes'])
    kill_spin(assumed, [1])
    assert _isequal(original['inter']['modes'], snapshot)


@pytest.mark.parametrize('hit_list', [[1], [False, True, False, False]])
def test_report_counts_particles(hit_list):
    """The report names particles, and counts them after a logical mask is converted."""

    spin_system = _mixed_system()
    sink = io.StringIO()
    spin_system['sys']['output'] = sink

    kill_spin(spin_system, hit_list)

    assert 'removing 1 particles from the system...' in sink.getvalue()


@pytest.mark.parametrize('sparse_form', [sps.csr_matrix, sps.csc_matrix, sps.coo_matrix], ids=['csr', 'csc', 'coo'])
@pytest.mark.parametrize(('hit', 'wanted'), [(2, [[1.0, 2.0], [4.0, 5.0]]), (0, [[5.0, 6.0], [8.0, 9.0]])])
def test_sparse_pruned_fields_lose_the_row_and_column_and_stay_sparse(hit, wanted, sparse_form):
    """MATLAB R2025b, sparse([1 2 3;4 5 6;7 8 9]) in each field: killing spin 3 leaves [1 2;4 5], spin 1 [5 6;8 9]."""
    sys_data = {'isotopes': ['1H', '1H', '1H'], 'magnet': 1, 'output': 'hush'}
    inter = {'zeeman': {'scalar': [1.0, 2.0, 3.0]}}
    spin_system = create(sys_data, inter)
    field = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    for name in ('srfk_mdepth', 'weiz_r1d', 'weiz_r2d'):
        spin_system['rlx'][name] = sparse_form(field)
    spin_system['chem']['flux_rate'] = sparse_form(field)

    trimmed = kill_spin(spin_system, [hit])

    for answer in (
        trimmed['rlx']['srfk_mdepth'],
        trimmed['rlx']['weiz_r1d'],
        trimmed['rlx']['weiz_r2d'],
        trimmed['chem']['flux_rate'],
    ):
        assert sps.issparse(answer)
        assert answer.toarray().tolist() == wanted


def test_a_sparse_field_with_no_stored_element_is_still_pruned():
    """The .m's ~isempty reads the size, so a 3x3 sparse matrix of zeros loses its row and column."""
    spin_system = create(
        {'isotopes': ['1H', '1H', '1H'], 'magnet': 1, 'output': 'hush'}, {'zeeman': {'scalar': [1.0, 2.0, 3.0]}}
    )
    spin_system['rlx']['weiz_r1d'] = sps.csr_matrix((3, 3))
    assert kill_spin(spin_system, [0])['rlx']['weiz_r1d'].shape == (2, 2)


def test_each_sparse_field_keeps_its_own_block_when_two_spins_go():
    """A(hit,:)=[] then A(:,hit)=[] on 10*r+c leaves the crossings of the surviving rows and columns, field by field."""
    spin_system = create(
        {'isotopes': ['1H', '1H', '1H', '1H'], 'magnet': 1, 'output': 'hush'},
        {'zeeman': {'scalar': [1.0, 2.0, 3.0, 4.0]}},
    )
    rows, columns = np.indices((4, 4))
    field = 10.0 * rows + columns
    spin_system['rlx']['srfk_mdepth'] = sps.csr_matrix(100 + field)
    spin_system['rlx']['weiz_r1d'] = sps.csc_matrix(200 + field)
    spin_system['rlx']['weiz_r2d'] = sps.coo_matrix(300 + field)
    spin_system['chem']['flux_rate'] = sps.csr_matrix(400 + field)

    trimmed = kill_spin(spin_system, [0, 2])

    wanted = np.array([[11.0, 13.0], [31.0, 33.0]])
    for offset, answer in (
        (100, trimmed['rlx']['srfk_mdepth']),
        (200, trimmed['rlx']['weiz_r1d']),
        (300, trimmed['rlx']['weiz_r2d']),
        (400, trimmed['chem']['flux_rate']),
    ):
        assert sps.issparse(answer)
        np.testing.assert_array_equal(answer.toarray(), offset + wanted)


def test_a_dense_or_list_field_is_pruned_as_it_was():
    """The working forms keep their answer and their type: a list comes back as an array, as np.asarray made it."""
    field = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
    spin_system = create(
        {'isotopes': ['1H', '1H', '1H'], 'magnet': 1, 'output': 'hush'}, {'zeeman': {'scalar': [1.0, 2.0, 3.0]}}
    )
    spin_system['rlx']['weiz_r1d'] = np.array(field)
    spin_system['rlx']['weiz_r2d'] = field
    trimmed = kill_spin(spin_system, [2])
    for answer in (trimmed['rlx']['weiz_r1d'], trimmed['rlx']['weiz_r2d']):
        assert type(answer) is np.ndarray
        assert answer.tolist() == [[1.0, 2.0], [4.0, 5.0]]


@pytest.mark.parametrize('hit_list', [[1], [False, True, False, False]])
def test_the_caller_keeps_its_system(hit_list):
    """kill_spin.m returns a modified copy, and every level of the caller's struct stays as it was."""

    spin_system = _mixed_system()
    spin_system['bas'] = {'formalism': 'sphten-liouv'}
    snapshot = copy.deepcopy(spin_system)
    trimmed = kill_spin(spin_system, hit_list)
    assert trimmed is not spin_system
    assert trimmed['comp']['nspins'] == snapshot['comp']['nspins'] - 1
    assert 'bas' not in trimmed
    assert 'bas' in spin_system
    assert spin_system['comp']['isotopes'] == snapshot['comp']['isotopes']
    assert spin_system['comp']['nspins'] == snapshot['comp']['nspins']
    assert spin_system['chem']['parts'] == snapshot['chem']['parts']
    assert spin_system['rlx'].keys() == snapshot['rlx'].keys()
    assert _isequal(spin_system['rlx']['r1_rates'], snapshot['rlx']['r1_rates'])
    assert _isequal(spin_system['inter']['gammas'], snapshot['inter']['gammas'])
    assert _isequal(spin_system['inter']['modes'], snapshot['inter']['modes'])
    assert np.array_equal(spin_system['inter']['proxmatrix'].toarray(), snapshot['inter']['proxmatrix'].toarray())


def test_a_second_kill_on_the_original_starts_from_the_original():
    """The sequence of upstream's test_dynamic_spin_edit_suite.m: the same system is trimmed twice."""

    spin_system = _mixed_system()
    numeric = kill_spin(spin_system, [1])
    logical = kill_spin(spin_system, [False, True, False, False])
    assert numeric['comp']['isotopes'] == logical['comp']['isotopes']
    assert _isequal(numeric['inter']['modes'], logical['inter']['modes'])


def _without_proxmatrix(spin_system: dict) -> dict:
    """The system with its one sparse leaf, which _isequal does not read, taken out."""

    inter = {key: value for key, value in spin_system['inter'].items() if key != 'proxmatrix'}
    return {**spin_system, 'inter': inter}


def test_every_destroying_branch_stays_in_the_copy():
    """The whole tree of the caller's struct compares isequal, with each field kill_spin.m destroys present."""

    spin_system = _mixed_system()
    spin_system['bas'] = {'formalism': 'sphten-liouv'}
    spin_system['inter']['conmatrix'] = np.ones((4, 4), dtype=bool)
    spin_system['inter']['assumptions'] = 'nmr'
    for interaction in ('zeeman', 'giant', 'coupling'):
        spin_system['inter'][interaction]['strength'] = ['full'] * 4
    spin_system['comp'].update(sym_group=['S2'], sym_spins=[[0, 2]], sym_a1g_only=True)
    snapshot = copy.deepcopy(spin_system)

    trimmed = kill_spin(spin_system, [1])

    # The caller's tree is untouched, and the copy has lost what the .m destroys
    assert _isequal(_without_proxmatrix(spin_system), _without_proxmatrix(snapshot))
    assert np.array_equal(spin_system['inter']['proxmatrix'].toarray(), snapshot['inter']['proxmatrix'].toarray())
    assert 'conmatrix' not in trimmed['inter'] and 'assumptions' not in trimmed['inter']
    assert 'sym_group' not in trimmed['comp']
    assert all('strength' not in trimmed['inter'][name] for name in ('zeeman', 'giant', 'coupling'))

    # The answer is the one a private deep copy of the same system gives
    assert _isequal(_without_proxmatrix(trimmed), _without_proxmatrix(kill_spin(snapshot, [1])))
