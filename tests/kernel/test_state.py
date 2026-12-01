"""Projection-ladder guard parity test for kernel/state.py.

The fourth numeric-states check of `state.m`'s `grumble` rejects a projection
quantum number that is not a level of its own spin::

    spin_qn=(spin_system.comp.mults(:).'-1)/2;
    if any(abs(states(:).')>spin_qn)||any(mod(states(:).'+spin_qn,1)~=0)
        error('each projection quantum number must be an allowed level of its spin.');
    end

MATLAB's ``A(:)`` is **column-major**; ``np.ndarray.ravel()`` defaults to C
order. A bare ``.ravel()`` would pair a genuinely 2-D ``states`` with the
spins differently from the ``.m`` — accepting inputs MATLAB rejects and
rejecting inputs MATLAB accepts. These tests pin ``order='F'`` from both sides.

`_grumble` is called directly: the guard runs before `spin_system` is
dereferenced for anything but `bas.formalism`, `comp.nspins` and `comp.mults`,
so a hand-built dict is enough and no basis has to be constructed.

The second half of the module pins MATLAB's linear indexing in the body:
`states(n)` in the wavefunction branch and `concs(species)` in the chemical one
read a scalar, a row, a column and a matrix alike. The reference values come
from a run of `state.m` on the same inputs.

Coverage: SCOPE31-PARTIAL — this pins the ravel-order behaviour described above
and the two linear indexing sites. It is not full coverage of
src/spintropy/kernel/state.py.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create, state
from spintropy.kernel.state import _grumble

# Three spin-1/2 then three spin-1, so spin_qn is [0.5, 0.5, 0.5, 1, 1, 1] and
# the two orders of a 2x3 `states` genuinely disagree.
LADDER_SYSTEM = {
    'bas': {'formalism': 'zeeman-wavef'},
    'comp': {'nspins': 6, 'mults': [2, 2, 2, 3, 3, 3]},
}

LADDER_MESSAGE = 'each projection quantum number must be an allowed level of its spin.'


def test_column_major_valid_input_is_accepted():
    """Valid read down the columns, invalid read across the rows: MATLAB accepts."""
    states = np.array([[0.5, 0.5, 0.0], [-0.5, 1.0, -1.0]])
    assert list(states.ravel(order='F')) == [0.5, -0.5, 0.5, 1.0, 0.0, -1.0]
    assert list(states.ravel()) == [0.5, 0.5, 0.0, -0.5, 1.0, -1.0]
    _grumble(LADDER_SYSTEM, states, None, 'exact')


def test_column_major_invalid_input_is_rejected():
    """Invalid read down the columns, valid read across the rows: MATLAB errors.

    This is the silent half of a C-order read: 1.0 lands on a spin-1/2 under
    the column-major read, and the C-order read never puts it there.
    """
    states = np.array([[0.5, -0.5, 0.5], [1.0, 0.0, -1.0]])
    assert list(states.ravel(order='F')) == [0.5, 1.0, -0.5, 0.0, 0.5, -1.0]
    with pytest.raises(ValueError, match=LADDER_MESSAGE):
        _grumble(LADDER_SYSTEM, states, None, 'exact')


@pytest.mark.parametrize(
    'states',
    [
        np.array([0.5, 1.0]),
        np.array([[0.5], [1.0]]),
        np.array([[0.5, 1.0]]),
    ],
    ids=['flat', 'column', 'row'],
)
def test_single_extent_shapes_are_order_independent(states):
    """A vector has one flattening, so the shapes the tree actually uses are safe."""
    spin_system = {'bas': {'formalism': 'zeeman-wavef'}, 'comp': {'nspins': 2, 'mults': [2, 3]}}
    _grumble(spin_system, states, None, 'exact')


@pytest.mark.parametrize(
    'states',
    [
        np.array([1.5, 0.0]),
        np.array([0.5, 0.5]),
        np.array([1.0, 0.0]),
        np.array([0.5, 2.0]),
    ],
    ids=['off-ladder-1H', 'wrong-parity-14N', 'wrong-parity-1H', 'too-big-14N'],
)
def test_off_ladder_projections_are_rejected(states):
    """The ladder guard, on a 1H/14N pair (mults [2, 3])."""
    spin_system = {'bas': {'formalism': 'zeeman-wavef'}, 'comp': {'nspins': 2, 'mults': [2, 3]}}
    with pytest.raises(ValueError, match=LADDER_MESSAGE):
        _grumble(spin_system, states, None, 'exact')


def test_the_earlier_half_integer_check_still_fires_first():
    """`mod(states, 0.5)` precedes the ladder guard in state.m's grumble."""
    spin_system = {'bas': {'formalism': 'zeeman-wavef'}, 'comp': {'nspins': 2, 'mults': [2, 3]}}
    with pytest.raises(ValueError, match='spin projection numbers must be integer or half-integer.'):
        _grumble(spin_system, np.array([0.3, 0.0]), None, 'exact')


# --------------------------------------------------------------------------
# states(n) in the wavefunction branch is a linear, column-major index
# --------------------------------------------------------------------------


def _wavefunction_system(mults):
    """All the wavefunction branch reads of a spin system, for these multiplicities."""
    return {'bas': {'formalism': 'zeeman-wavef'}, 'comp': {'nspins': len(mults), 'mults': mults}}


@pytest.mark.parametrize(
    'states',
    [
        np.array([[0.5, 1.0]]),
        np.array([0.5, 1.0]),
        np.array([[0.5], [1.0]]),
        [0.5, 1.0],
        [[0.5, 1.0]],
    ],
    ids=['row', 'flat', 'column', 'list', 'nested-list'],
)
def test_every_vector_shape_gives_the_column_state_m_returns(states):
    """`state.m` on `[0.5 1.0]` and on `[0.5; 1.0]`: a 6x1 column with a 1 in its first row."""
    rho = state(_wavefunction_system([2, 3]), states)
    assert rho.shape == (6, 1)
    assert np.array_equal(rho, np.array([[1.0], [0.0], [0.0], [0.0], [0.0], [0.0]]))


def test_a_matrix_of_states_is_read_down_its_columns():
    """`state.m` on `[0.5 0.5 0; -0.5 1 -1]`: a 216x1 column whose one 1 is in row 60, 1-based."""
    states = np.array([[0.5, 0.5, 0.0], [-0.5, 1.0, -1.0]])
    rho = state(_wavefunction_system([2, 2, 2, 3, 3, 3]), states)
    assert rho.shape == (216, 1)
    assert np.array_equal(np.nonzero(rho)[0], np.array([59]))
    assert rho[59, 0] == 1.0


@pytest.mark.parametrize(
    'states',
    [0.5, np.float64(0.5), np.float32(0.5), np.array(0.5), np.array([0.5]), np.array([[0.5]])],
    ids=['float', 'float64', 'float32', '0-d', 'size-1', '1x1'],
)
def test_one_spin_takes_its_projection_in_any_scalar_shape(states):
    """`state.m` on `0.5` for one proton: `[1; 0]`."""
    rho = state(_wavefunction_system([2]), states)
    assert rho.shape == (2, 1)
    assert np.array_equal(rho, np.array([[1.0], [0.0]]))


def test_a_python_integer_projection_is_numeric():
    """`isnumeric(0)` is true, so one spin-1 at its middle level is a legal call."""
    rho = state(_wavefunction_system([3]), 0)
    assert np.array_equal(rho, np.array([[0.0], [1.0], [0.0]]))


@pytest.mark.parametrize('states', [True, np.True_], ids=['bool', 'numpy-bool'])
def test_a_logical_is_not_a_numeric_state(states):
    """`isnumeric(true)` is false, so `state.m`'s grumble refuses a logical."""
    with pytest.raises(ValueError, match='invalid state specification.'):
        state(_wavefunction_system([3]), states)


def test_a_scalar_off_the_ladder_is_still_refused():
    """A scalar goes through the same projection guard as an array."""
    with pytest.raises(ValueError, match=LADDER_MESSAGE):
        state(_wavefunction_system([2]), 1.0)


# --------------------------------------------------------------------------
# concs(species) in the chemical branch is a linear index
# --------------------------------------------------------------------------


def _chemical_system(concs):
    """Two protons, one in each of two chemical species."""
    sys_spec = {'magnet': 14.1, 'isotopes': ['1H', '1H'], 'output': 'hush'}
    inter = {'zeeman': {'scalar': [0.0, 0.0]}, 'chem': {'parts': [[0], [1]], 'rates': np.zeros((2, 2)), 'concs': concs}}
    return basis(create(sys_spec, inter), {'formalism': 'sphten-liouv', 'approximation': 'none'})


def test_the_default_unit_concentration_of_one_species_is_usable():
    """`create` stores a scalar 1 when no concentrations are given; `state.m` reads it as `concs(true)`."""
    sys_spec = {'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}
    spin_system = basis(
        create(sys_spec, {'zeeman': {'scalar': [0.0]}}), {'formalism': 'sphten-liouv', 'approximation': 'none'}
    )
    assert np.ndim(spin_system['chem']['concs']) == 0
    rho = state(spin_system, 'Lz', '1H', 'chem')
    assert sps.issparse(rho)
    assert np.array_equal(rho.toarray().ravel(), np.array([0.0, 0.0, 0.5, 0.0]))
    assert np.array_equal(rho.toarray(), state(spin_system, 'Lz', '1H', 'exact').toarray())


@pytest.mark.parametrize(
    'concs',
    [np.array([[1.0, 2.0]]), np.array([[1.0], [2.0]]), np.array([1.0, 2.0]), [1.0, 2.0]],
    ids=['row', 'column', 'flat', 'list'],
)
def test_each_species_reads_its_own_concentration_in_any_vector_shape(concs):
    """`state.m` with `concs=[1 2]`, and with `[1;2]`: spin 1 reads 1 and spin 2 reads 2."""
    spin_system = _chemical_system(concs)
    first = state(spin_system, 'Lz', [0], 'chem').toarray().ravel()
    second = state(spin_system, 'Lz', [1], 'chem').toarray().ravel()
    assert np.array_equal(first, np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0]))
    assert np.array_equal(second, np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]))


# --------------------------------------------------------------------------
# a numeric array of spin indices is the list of them
# --------------------------------------------------------------------------


def _three_proton_system(formalism):
    """Three uncoupled protons in the requested formalism, to read whole state vectors from."""
    sys_spec = {'magnet': 14.1, 'isotopes': ['1H', '1H', '1H'], 'output': 'hush'}
    inter = {'zeeman': {'scalar': [0.0, 0.0, 0.0]}}
    return basis(create(sys_spec, inter), {'formalism': formalism, 'approximation': 'none'})


def _dense(rho):
    """The state as a dense array, whatever the formalism made it."""
    return rho.toarray() if sps.issparse(rho) else np.asarray(rho)


@pytest.mark.parametrize('formalism', ['sphten-liouv', 'zeeman-liouv', 'zeeman-hilb'])
@pytest.mark.parametrize(
    'spins',
    [
        np.array([0, 1]),
        np.array([0, 1], dtype=np.int32),
        np.array([[0, 1]]),
        np.arange(2),
        np.nonzero(np.array([1, 1, 0]))[0],
    ],
    ids=['int64', 'int32', 'row matrix', 'arange', 'nonzero'],
)
def test_a_numpy_array_of_spin_indices_gives_the_lists_state(formalism, spins):
    """`operator(spin_system, 'Lz', np.array([0, 1]))` works, and `state` with the same argument was refused."""
    spin_system = _three_proton_system(formalism)
    reference = state(spin_system, 'Lz', [0, 1])
    rho = state(spin_system, 'Lz', spins)
    assert _dense(rho).tobytes() == _dense(reference).tobytes()
    assert np.count_nonzero(_dense(rho)) > 0


@pytest.mark.parametrize(
    'spins', [np.array(1), np.array([1]), np.array([[1]]), np.int64(1)], ids=['0-d', '(1,)', '(1, 1)', 'scalar']
)
def test_a_size_one_array_of_a_spin_index_is_the_one_spin(spins):
    """A scalar and a one-element array are the same MATLAB value."""
    spin_system = _three_proton_system('sphten-liouv')
    assert _dense(state(spin_system, 'Lz', spins)).tobytes() == _dense(state(spin_system, 'Lz', [1])).tobytes()


@pytest.mark.parametrize(
    'spins',
    [
        np.array([[0], [1]]),
        np.array([True, False]),
        np.array([0, 0]),
        np.array([-1, 0]),
        np.array([0.5, 1.5]),
        np.array(['a', 'b']),
        np.zeros((2, 2), dtype=int),
    ],
    ids=['column', 'bool', 'repeated', 'negative', 'fractions', 'strings', 'matrix'],
)
def test_an_array_of_spins_the_m_refuses_is_still_refused(spins):
    """The `.m` wants a numeric row of distinct positive integers, so a column, a logical and a repetition fail."""
    spin_system = _three_proton_system('sphten-liouv')
    with pytest.raises(ValueError):
        state(spin_system, 'Lz', spins)


def test_an_array_of_spins_is_not_modified():
    """The caller's array is read, never written."""
    spin_system = _three_proton_system('sphten-liouv')
    spins = np.array([0, 1])
    state(spin_system, 'Lz', spins)
    assert spins.tolist() == [0, 1]
    assert spins.dtype == np.int64


@pytest.mark.parametrize('formalism', ['sphten-liouv', 'zeeman-liouv', 'zeeman-hilb'])
def test_lz_on_an_array_of_two_spins_is_the_sum_of_lz_on_each(formalism):
    """The state is linear in its operator, so this holds without reading how the list form is built."""
    spin_system = _three_proton_system(formalism)
    summed = _dense(state(spin_system, 'Lz', [0])) + _dense(state(spin_system, 'Lz', [2]))
    rho = _dense(state(spin_system, 'Lz', np.array([0, 2])))
    assert np.count_nonzero(rho) > 0
    np.testing.assert_allclose(rho, summed, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize(
    ('states', 'spins'),
    [(['Lz', 'Lz'], np.array([0, 1])), (['Lz'], np.array([0])), (['Lz'], np.array(0))],
    ids=['two', 'one', '0-d'],
)
def test_a_list_of_states_with_a_numeric_array_of_spins_is_refused(states, spins):
    """The .m's pairs are char-char, cell-cell, char-numeric and numeric-empty: a cell with a numeric row is none."""
    with pytest.raises(ValueError, match='^invalid state specification[.]$'):
        state(_three_proton_system('sphten-liouv'), states, spins)
