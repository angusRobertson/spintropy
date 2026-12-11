"""Examples whose source still carries a form that MATLAB's example no longer has.

Each of the examples below was ported from an earlier revision of its MATLAB
example, and the MATLAB example has since changed in one of four ways, none of
which moves a number:

  1. a hand-built pulse or microwave operator, `(L+ + L-)/2` or `(L+ - L-)/2i`,
     became one `operator(spin_system, 'Lx' | 'Ly', <spins>)` call;
  2. a detection state named by spin index, `state(spin_system, 'Lz', 1)`, became
     one named by species, `state(spin_system, 'Lz', '1H')`;
  3. parameters nothing reads (`decouple_f1`, `decouple_f2`, `beta`) were deleted;
  4. a GPU switch was commented out, so the example runs on the CPU as MATLAB's does.
     Since MATLAB made zero-track elimination opt-in, that example enables `'zte'`
     alone, and the line that would add `'gpu'` to it stays commented out.

The tests read the example source with `ast`, because the examples are too
expensive to run here, and compare it with what the MATLAB example does. The
tables below are that comparison written out: the `operator` calls of each
MATLAB example, which are literal there, and the parameters it no longer sets.
A last test pins the first change by value: on small spin systems in each
formalism, the operator `operator(...)` builds for `'Lx'` and `'Ly'` is the one
the old hand-built expression gave.

The tests after it start each example and stop it, through a stand-in, at the
call in question, before anything costly runs: what the example asks for at run
time, on its own spin system, is checked against the ladder matrices, the
commutator [Lx, Ly] = i Lz and the old expression. A sequence run with the
deleted keys set to values no reader could use must give the same bytes.

These checks span many examples and the experiment modules they run, so they
belong in `tests/crosscutting/` rather than in the mirrored test of one example.
"""

from __future__ import annotations

import ast
import importlib.util
import pathlib

import numpy as np
import pytest
import scipy.sparse as sps

# The literal operator(spin_system, <name>, <spins>) calls of each MATLAB example, and how many of each
OPERATOR_CALLS = {
    'esr_sol_pulsed/oop_eseem_photosystem_1': {('Ly', 'E'): 1},
    'fundamentals/operator_tests/commutation_1': {
        ('Lx', '1H'): 1,
        ('Ly', '1H'): 1,
        ('Lz', '1H'): 1,
        ('L+', '1H'): 1,
        ('L-', '1H'): 1,
    },
    'fundamentals/operator_tests/commutation_2': {
        ('L+', '235U'): 1,
        ('L-', '235U'): 1,
        ('Lx', '235U'): 1,
        ('Ly', '235U'): 1,
        ('Lz', '235U'): 1,
    },
    'fundamentals/pfg_test_2': {('Lx', '1H'): 1},
    'fundamentals/quadratures/product_quadratures_1': {('Lx', '1H'): 1},
    'nqr/pure_nqr_iodine': {('Lx', '127I'): 1},
    'nqr/pure_nqr_nitrogen': {('Lx', '14N'): 1},
    'parahydrogen/altadena_propanal': {('Ly', '1H'): 1},
    'parahydrogen/pasadena_ethylbenzene': {('Ly', '1H'): 1},
    'parahydrogen/pasadena_propanal': {('Ly', '1H'): 1},
    'relaxation_theory/sat_rec_1': {('Lx', '1H'): 1},
    'shaped_pulses/shaped_pulse_chirp_xy': {('Lx', '1H'): 1, ('Ly', '1H'): 1},
    'dnp_sol/cross_effect_freq_scan_3': {('Lx', 'E'): 1, ('Lz', 'E'): 1},
    'dnp_sol/solid_effect_field_scan_1': {('Lx', 'E8'): 1, ('Lz', 'E8'): 1},
    'dnp_sol/solid_effect_freq_scan_1': {('Lx', 'E'): 1, ('Lz', 'E'): 1},
    'dnp_sol/solid_effect_freq_scan_2': {('Lx', 'E'): 1, ('Lz', 'E'): 1},
    'nmr_liquids/noe_four_spin': {('Ly', '1H'): 1},
    'nmr_liquids/noe_strychnine': {('Ly', '1H'): 1},
}

# The steady-state DNP examples whose detection state MATLAB now names by species; every one is an {E, 1H} system
COIL_BY_SPECIES = [
    'top_q_con_time_single',
    'tppm_q_con_time_single',
    'xix_q_con_time_single',
    'xix_q_field_profile_ensemble_b1',
    'xix_q_field_profile_ensemble_r',
    'xix_q_field_profile_ensemble_r_T2e',
    'xix_q_field_profile_ensemble_r_T2n',
    'xix_q_field_profile_single',
    'xix_w_field_profile_ensemble_b1',
    'xix_w_field_profile_ensemble_r',
    'xix_w_field_profile_single',
    'xix_w_pulse_dur_ensemble_b1',
    'xix_w_pulse_dur_ensemble_b1_r',
    'xix_w_pulse_dur_ensemble_r',
    'xix_w_pulse_dur_single',
]

# The parameters each MATLAB example no longer sets, and the ones it still sets beside them
DELETED_PARAMETERS = {
    'liquid_crystals/rdc_twospin': (['decouple_f1', 'decouple_f2'], []),
    'nmr_liquids/hmbc_cyprinol': (['decouple_f1', 'decouple_f2'], []),
    'nmr_liquids/hoesy_camphor': (['decouple_f2'], ['decouple_f1']),
    'nmr_liquids/hoesy_ftyr_a': (['decouple_f2'], ['decouple_f1']),
    'nmr_liquids/hoesy_ftyr_b': (['decouple_f2'], ['decouple_f1']),
    'nmr_liquids/hoesy_strychnine': (['decouple_f2'], ['decouple_f1']),
    'nmr_liquids/inept_strychnine': (['beta'], ['sweep', 'spins', 'npoints', 'J']),
}

# The pulse sequences those examples run, with the deleted parameter each of them must not read
SEQUENCES_NOT_READING = {
    'experiments/nmr_liquids/clip_hsqc.py': ['decouple_f1', 'decouple_f2', 'beta'],
    'experiments/nmr_liquids/hmbc.py': ['decouple_f1', 'decouple_f2', 'beta'],
    'experiments/nmr_liquids/inept.py': ['decouple_f1', 'decouple_f2', 'beta'],
    'experiments/nmr_liquids/hoesy.py': ['decouple_f2', 'beta'],
    'kernel/contexts/liquid.py': ['decouple_f1', 'decouple_f2', 'beta'],
}


def _tree(module_name):
    """Parse the source the import system serves for a module, so that a swapped-in copy is what is read.

    An empty or missing file fails the test instead of passing it.
    """

    spec = importlib.util.find_spec(module_name)
    assert spec is not None and spec.origin, f'{module_name} cannot be found'
    text = pathlib.Path(spec.origin).read_text(encoding='utf-8')
    assert text.strip(), f'{module_name} is empty'
    return ast.parse(text)


def _example_tree(relative):
    return _tree('spintropy.examples.' + relative.replace('/', '.'))


def _string_constants(tree):
    return {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)}


def _operator_calls(tree):
    """The literal (name, spins) pairs of every operator(spin_system, name, spins) call, counted."""

    counts: dict = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or getattr(node.func, 'id', None) != 'operator' or len(node.args) != 3:
            continue
        name_arg, spins_arg = node.args[1], node.args[2]
        if isinstance(name_arg, ast.Constant) and isinstance(spins_arg, ast.Constant):
            key = (name_arg.value, spins_arg.value)
            counts[key] = counts.get(key, 0) + 1
    return counts


def _state_lz_species(tree):
    """The third argument of every state(spin_system, 'Lz', <species>) call that has a constant one."""

    species = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or getattr(node.func, 'id', None) != 'state' or len(node.args) != 3:
            continue
        if (
            isinstance(node.args[1], ast.Constant)
            and node.args[1].value == 'Lz'
            and isinstance(node.args[2], ast.Constant)
        ):
            species.append(node.args[2].value)
    return species


@pytest.mark.parametrize('relative', sorted(OPERATOR_CALLS))
def test_pulse_and_microwave_operators_are_asked_of_operator_directly(relative):
    """Every `operator` call with literal arguments is the one MATLAB's example makes, and no other."""

    found = _operator_calls(_example_tree(relative))
    assert found == OPERATOR_CALLS[relative]


@pytest.mark.parametrize('relative', COIL_BY_SPECIES)
def test_detection_state_names_the_proton_species(relative):
    """`state(spin_system, 'Lz', '1H')`, as MATLAB writes it, and no `state(spin_system, 'Lz', 1)`."""

    tree = _example_tree('dnp_sol/steady_state/' + relative)
    species = _state_lz_species(tree)
    assert species == ['1H']
    assert {'E', '1H'} <= _string_constants(tree)


@pytest.mark.parametrize('relative', sorted(DELETED_PARAMETERS))
def test_parameters_matlab_deleted_are_not_set(relative):
    """The example sets no key MATLAB's example dropped, and still sets the ones it kept."""

    deleted, kept = DELETED_PARAMETERS[relative]
    constants = _string_constants(_example_tree(relative))
    assert not [key for key in deleted if key in constants]
    assert [key for key in kept if key not in constants] == []


@pytest.mark.parametrize('relative', sorted(SEQUENCES_NOT_READING))
def test_the_deleted_parameters_are_read_by_no_sequence_the_examples_run(relative):
    """What makes deleting them safe: the sequence, and the context that runs it, never name them."""

    constants = _string_constants(_tree('spintropy.' + relative.removesuffix('.py').replace('/', '.')))
    assert not [key for key in SEQUENCES_NOT_READING[relative] if key in constants]


def _enable_assignments(tree):
    """The literal value of every `sys['enable'] = ...` assignment, in source order."""

    values = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if (
            isinstance(target, ast.Subscript)
            and getattr(target.value, 'id', None) == 'sys'
            and isinstance(target.slice, ast.Constant)
            and target.slice.value == 'enable'
        ):
            values.append(ast.literal_eval(node.value))
    return values


def test_mas_powder_dd_nqi_does_not_ask_for_the_gpu():
    """MATLAB's example enables zero-track elimination alone, its GPU variant commented out, so it runs on the CPU."""

    tree = _example_tree('nmr_solids/case_studies/mas_powder_dd_nqi')
    assert 'gpu' not in _string_constants(tree)
    assert _enable_assignments(tree) == [['zte']]


def test_header_lines_follow_the_matlab_examples():
    """`pfg_test_2` states its calculation time, and `xix_w_pulse_dur_single` states the one MATLAB gives."""

    pfg = ast.get_docstring(_example_tree('fundamentals/pfg_test_2'))
    pulse_dur = ast.get_docstring(_example_tree('dnp_sol/steady_state/xix_w_pulse_dur_single'))
    assert 'Calculation time: seconds' in pfg
    assert 'Calculation time: hours.' in pulse_dur


def _to_dense(matrix):
    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


# (isotope, formalism): a spin 1/2, a spin 1 and a spin 7/2 nucleus, each in the three formalisms
OPERATOR_CASES = [
    (isotope, formalism)
    for isotope in ('1H', '14N', '235U')
    for formalism in ('zeeman-hilb', 'zeeman-liouv', 'sphten-liouv')
]


@pytest.mark.parametrize(('isotope', 'formalism'), OPERATOR_CASES)
def test_lx_and_ly_are_what_the_hand_built_expressions_gave(isotope, formalism):
    """`operator('Lx')` and `operator('Ly')` equal `(L+ + L-)/2` and `(L+ - L-)/2i` entry for entry."""

    from spintropy import basis, create, operator

    # A one-spin system in the given formalism
    spin_system = create(
        {'magnet': 5.9, 'isotopes': [isotope], 'output': 'hush'},
        {'zeeman': {'scalar': [0.0]}},
    )
    spin_system = basis(spin_system, {'formalism': formalism, 'approximation': 'none'})

    # The ladder operators and the two ways of getting the Cartesian ones
    raised = _to_dense(operator(spin_system, 'L+', isotope))
    lowered = _to_dense(operator(spin_system, 'L-', isotope))
    lx_direct = _to_dense(operator(spin_system, 'Lx', isotope))
    ly_direct = _to_dense(operator(spin_system, 'Ly', isotope))

    # Entry-for-entry equality, with a nonzero operator so that the comparison is not vacuous
    assert np.count_nonzero(lx_direct) > 0
    assert np.array_equal((raised + lowered) / 2, lx_direct)
    assert np.array_equal((raised - lowered) / 2j, ly_direct)


class _Reached(Exception):
    """Raised by a stand-in to stop an example at the call under test, before anything costly runs."""


def _example_module(relative, monkeypatch):
    """Import an example with its figure call silenced."""

    module = importlib.import_module('spintropy.examples.' + relative.replace('/', '.'))
    monkeypatch.setattr(module, 'kfigure', lambda *args, **kwargs: None, raising=False)
    return module


def _run_to_the_stand_in(module, relative):
    """Run an example until a stand-in raises `_Reached`; finishing without reaching it fails the test."""

    with pytest.raises(_Reached):
        getattr(module, relative.rsplit('/', 1)[-1])()


def _sparse_equal(left, right):
    """Equal shape and equal value in every entry; a zero of either sign equals a zero of the other."""

    return left.shape == right.shape and (sps.csc_matrix(left) != sps.csc_matrix(right)).nnz == 0


def _ladder_cartesian(multiplicity):
    """Lx and Ly of one spin from the ladder coefficients of angular momentum, m running down from +I."""

    spin = (multiplicity - 1) / 2
    projections = spin - np.arange(multiplicity)
    raising = np.diag(np.sqrt(spin * (spin + 1) - projections[1:] * (projections[1:] + 1)), 1)
    return (raising + raising.T) / 2, (raising - raising.T) / 2j


# The operators each example asks for at run time, in MATLAB's order, up to the one the example is stopped at
FIRST_FORMALISM_CALLS = {
    'fundamentals/operator_tests/commutation_1': (('Lx', 'Ly', 'Lz', 'L+', 'L-'), '1H', 2),
    'fundamentals/operator_tests/commutation_2': (('L+', 'L-', 'Lx', 'Ly', 'Lz'), '235U', 8),
}


@pytest.mark.parametrize('relative', sorted(FIRST_FORMALISM_CALLS))
def test_commutation_examples_ask_for_the_cartesian_operators_at_run_time(relative, monkeypatch):
    """In the first formalism, Hilbert space, the example gets Lx and Ly from `operator`, the ladder's matrices."""

    names, isotope, multiplicity = FIRST_FORMALISM_CALLS[relative]
    module = _example_module(relative, monkeypatch)
    real_operator = module.operator
    asked = {}

    # Keep what the example asks for, in its order, and stop it at MATLAB's last call
    def stand_in(spin_system, name, spins):
        asked[name] = _to_dense(real_operator(spin_system, name, spins))
        assert spins == isotope
        if name == names[-1]:
            raise _Reached
        return real_operator(spin_system, name, spins)

    monkeypatch.setattr(module, 'operator', stand_in)
    _run_to_the_stand_in(module, relative)

    # The order is MATLAB's, and the matrices are the textbook ones
    assert tuple(asked) == names
    lx_ladder, ly_ladder = _ladder_cartesian(multiplicity)
    assert np.allclose(asked['Lx'], lx_ladder, rtol=0, atol=1e-14)
    assert np.allclose(asked['Ly'], ly_ladder, rtol=0, atol=1e-14)


# The transverse operators each example asks for at run time, and whether its basis is complete, so that the
# angular momentum commutator holds exactly on it
TRANSVERSE_CALLS = {
    'dnp_sol/cross_effect_freq_scan_3': (('Lx',), 'E', True),
    'dnp_sol/solid_effect_field_scan_1': (('Lx',), 'E8', False),
    'esr_sol_pulsed/oop_eseem_photosystem_1': (('Ly',), 'E', True),
    'fundamentals/pfg_test_2': (('Lx',), '1H', True),
    'fundamentals/quadratures/product_quadratures_1': (('Lx',), '1H', False),
    'nmr_liquids/noe_four_spin': (('Ly',), '1H', True),
    'nqr/pure_nqr_iodine': (('Lx',), '127I', True),
    'nqr/pure_nqr_nitrogen': (('Lx',), '14N', True),
    'parahydrogen/altadena_propanal': (('Ly',), '1H', True),
    'parahydrogen/pasadena_ethylbenzene': (('Ly',), '1H', False),
    'parahydrogen/pasadena_propanal': (('Ly',), '1H', True),
    'relaxation_theory/sat_rec_1': (('Lx',), '1H', True),
    'shaped_pulses/shaped_pulse_chirp_xy': (('Lx', 'Ly'), '1H', False),
}


@pytest.mark.parametrize('relative', sorted(TRANSVERSE_CALLS))
def test_examples_get_the_old_expressions_value_from_operator_at_run_time(relative, monkeypatch):
    """On the example's own spin system: no ladder operator is asked for, and the value did not move."""

    names, isotope, complete_basis = TRANSVERSE_CALLS[relative]
    module = _example_module(relative, monkeypatch)
    real_operator = module.operator
    asked = []

    # Check each transverse operator as the example asks for it, and stop the example at the last one
    def stand_in(spin_system, name, spins):
        result = real_operator(spin_system, name, spins)
        if name not in ('L+', 'L-', 'Lx', 'Ly') or spins != isotope:
            return result
        asked.append(name)
        assert name in names, f'the example asks for {name}'
        raised = real_operator(spin_system, 'L+', isotope)
        lowered = real_operator(spin_system, 'L-', isotope)
        old_form = (raised + lowered) / 2 if name == 'Lx' else (raised - lowered) / 2j
        assert _sparse_equal(result, old_form)
        assert result.dtype == old_form.dtype

        # With a complete basis, [Lx, Ly] = i Lz holds without reference to the ladder operators
        if complete_basis:
            lx_super = real_operator(spin_system, 'Lx', isotope)
            ly_super = real_operator(spin_system, 'Ly', isotope)
            lz_super = real_operator(spin_system, 'Lz', isotope)
            residual = lx_super @ ly_super - ly_super @ lx_super - 1j * lz_super
            assert abs(residual).max() < 1e-12
        if len(asked) == len(names):
            raise _Reached
        return result

    monkeypatch.setattr(module, 'operator', stand_in)
    _run_to_the_stand_in(module, relative)
    assert tuple(asked) == names


@pytest.mark.parametrize('relative', COIL_BY_SPECIES)
def test_detection_state_is_the_proton_of_the_examples_own_spin_system(relative, monkeypatch):
    """The coil is Lz on the proton alone, to the byte what the old spin index gave."""

    full_name = 'dnp_sol/steady_state/' + relative
    module = _example_module(full_name, monkeypatch)
    real_state = module.state

    # Compare the two spellings where the example asks for the coil, and stop it there
    def stand_in(spin_system, name, spins):
        assert (name, spins) == ('Lz', '1H')
        coil = _to_dense(real_state(spin_system, name, spins))
        old_form = _to_dense(real_state(spin_system, 'Lz', 1))
        assert spin_system['comp']['isotopes'] == ['E', '1H']
        assert coil.dtype == old_form.dtype
        assert coil.tobytes() == old_form.tobytes()

        # One basis state only: the electron untouched, the proton's T(1,0), linear index 2
        rows = np.flatnonzero(coil.ravel())
        assert rows.size == 1
        assert _to_dense(spin_system['bas']['basis'])[rows[0]].ravel().tolist() == [0, 2]
        raise _Reached

    monkeypatch.setattr(module, 'state', stand_in)
    _run_to_the_stand_in(module, full_name)


@pytest.mark.parametrize('relative', sorted(DELETED_PARAMETERS))
def test_the_sequence_is_handed_no_deleted_parameter(relative, monkeypatch):
    """The dictionary the example hands to its simulation holds no parameter MATLAB deleted."""

    deleted, kept = DELETED_PARAMETERS[relative]
    module = _example_module(relative, monkeypatch)
    handed = {}

    # A stand-in for each way these examples start the simulation
    def liquid_stand_in(spin_system, sequence, parameters, assumptions):
        handed.update(parameters)
        raise _Reached

    def parfor_stand_in(worker, items, arguments, **options):
        handed.update(arguments[1])
        raise _Reached

    monkeypatch.setattr(module, 'basis', lambda spin_system, bas: spin_system, raising=False)
    monkeypatch.setattr(module, 'liquid', liquid_stand_in, raising=False)
    monkeypatch.setattr(module, 'parfor', parfor_stand_in, raising=False)
    _run_to_the_stand_in(module, relative)

    assert handed
    assert not [key for key in deleted if key in handed]
    assert [key for key in kept if key not in handed] == []


def test_mas_powder_dd_nqi_hands_create_no_gpu_switch(monkeypatch):
    """`create` is given the `enable` list `['zte']`, as the .m gives it, so the example cannot ask for the device."""

    relative = 'nmr_solids/case_studies/mas_powder_dd_nqi'
    module = _example_module(relative, monkeypatch)
    handed = {}

    def create_stand_in(sys, inter):
        handed.update(sys)
        raise _Reached

    monkeypatch.setattr(module, 'create', create_stand_in)
    _run_to_the_stand_in(module, relative)

    assert 'isotopes' in handed
    assert handed['enable'] == ['zte']


def test_diffusion_weighted_2d_leaves_path_tracing_on(monkeypatch):
    """`create` is given no `disable` list, as the .m gives none, which is what brings its answer to MATLAB's."""

    relative = 'imaging/diffusion_weighted_2d'
    module = _example_module(relative, monkeypatch)
    handed = {}

    def create_stand_in(sys, inter):
        handed.update(sys)
        raise _Reached

    monkeypatch.setattr(module, 'create', create_stand_in)
    _run_to_the_stand_in(module, relative)

    assert 'isotopes' in handed
    assert 'disable' not in handed


# Each sequence, the parameters its example gives it (smaller grids), and the deleted keys set to a value no reader
# could use: an isotope that does not exist and a string where an angle goes
POISONED_SEQUENCES = {
    'clip_hsqc': (
        {'sweep': [3000, 1000], 'offset': [4250, 1200], 'npoints': [8, 8], 'zerofill': [8, 8]}
        | {'spins': ['13C', '1H'], 'needs': ['rdc'], 'J': 140},
        {'decouple_f1': ['poison'], 'decouple_f2': ['poison'], 'beta': 'poison'},
    ),
    'hmbc': (
        {'sweep': [3000, 1000], 'offset': [4250, 1200], 'npoints': [8, 8], 'zerofill': [8, 8]}
        | {'spins': ['13C', '1H'], 'J': 140, 'delta_b': 60e-3},
        {'decouple_f1': ['poison'], 'decouple_f2': ['poison'], 'beta': 'poison'},
    ),
    'hoesy': (
        {'sweep': [3000, 1000], 'offset': [1200, 4250], 'npoints': [8, 8], 'zerofill': [8, 8]}
        | {'spins': ['1H', '13C'], 'needs': ['rho_eq'], 'tmix': 0.1, 'decouple_f1': ['13C']},
        {'decouple_f2': ['poison'], 'beta': 'poison'},
    ),
    'inept': (
        {'sweep': 3000, 'offset': [4250, 1200], 'npoints': 16, 'zerofill': 16} | {'spins': ['13C', '1H'], 'J': 140},
        {'decouple_f1': ['poison'], 'decouple_f2': ['poison'], 'beta': 'poison'},
    ),
}


def _bytes_of(result):
    """The bytes of a simulation's output, which is an array or a dictionary of arrays."""

    if isinstance(result, dict):
        return {key: np.asarray(value).tobytes() for key, value in result.items()}
    return np.asarray(result).tobytes()


@pytest.mark.parametrize('sequence_name', sorted(POISONED_SEQUENCES))
def test_a_deleted_parameter_is_dead_in_the_sequence(sequence_name):
    """With the deleted keys set to values no reader could use, the sequence gives the same bytes."""

    import spintropy
    from spintropy import basis, create, liquid

    # A two-spin system with the couplings and the order matrix these sequences need
    spin_system = create(
        {'magnet': 5.9, 'isotopes': ['1H', '13C'], 'output': 'hush', 'disable': ['colorbar']},
        {
            'zeeman': {'scalar': [5.0, 65.0]},
            'coupling': {'scalar': [[None, 140], [None, None]]},
            'coordinates': [[0.0, 0.0, 0.0], [0.6, 0.7, 0.8]],
            'order_matrix': [np.diag([1e-3, 2e-3, -3e-3])],
            'temperature': 298,
        },
    )
    spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})

    # The same run without the deleted keys and with them poisoned
    sequence = getattr(spintropy, sequence_name)
    parameters, poison = POISONED_SEQUENCES[sequence_name]
    without_keys = liquid(spin_system, sequence, dict(parameters), 'nmr')
    with_poison = liquid(spin_system, sequence, dict(parameters) | poison, 'nmr')
    assert _bytes_of(without_keys) == _bytes_of(with_poison)
