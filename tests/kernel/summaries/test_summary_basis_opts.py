"""Contract tests for src/spintropy/kernel/summaries/summary_basis_opts.py.

Target: src/spintropy/kernel/summaries/summary_basis_opts.py

This function reads the level fields `bas.inter_level` and `bas.prox_level`,
prints a coupling-graph / cut-off line for IK-1, IK-2 and IK-DNP, a
`within each chemical substance.` suffix for IK-0, and a four-line IK-SBS case.

**Every expected line below was printed by MATLAB R2026a** running the live
`summary_basis_opts.m` on the same hand-built structs. Nothing here was
derived from the code under test.

The values are chosen to tell `num2str`/`int2str` apart from `str()`: `eps`
prints `2.2204e-16` where `str()` gives `2.220446049250313e-16`, `5.0` prints
`5` where `str()` gives `5.0`, and every level is passed at least once as an
integer-valued float (`3.0`), which `int2str` prints `3` and `str()` prints
`3.0`.

Output is captured the house way (`tests/kernel/summaries/test_summary_basis.py`):
`spin_system['sys']['output']` is an `io.StringIO` sink and the report prefix is
stripped at `' ]  '`. A monkeypatched `report` would also hide a wrong
`spin_system` routing.
"""

from __future__ import annotations

import io

import numpy as np
import pytest

from spintropy import summary_basis_opts

# report() writes '[' + a 50-column caller field + ' ]  ' before the text
_PREFIX_SEPARATOR = ' ]  '

_SPHTEN = 'spherical tensor basis set using Liouville space matrix formalism.'


def _printed(bas, tols=None):
    """The lines summary_basis_opts prints for a hand-built spin_system, prefix stripped."""
    sink = io.StringIO()
    spin_system = {'sys': {'output': sink}, 'bas': bas, 'tols': tols if tols is not None else {}}
    summary_basis_opts(spin_system)
    return [line.split(_PREFIX_SEPARATOR, 1)[1] for line in sink.getvalue().splitlines()]


# fmt: off
MATLAB_CASES = {
    'S01_hilb': (
        {'formalism': 'zeeman-hilb', 'approximation': 'none'}, {},
        ['Zeeman basis set using Hilbert space matrix formalism.'],
    ),
    'S02_wavef': (
        {'formalism': 'zeeman-wavef', 'approximation': 'none'}, {},
        ['Zeeman basis set using wavefunction formalism.'],
    ),
    'S03_zliouv': (
        {'formalism': 'zeeman-liouv', 'approximation': 'none'}, {},
        ['Zeeman basis set using Liouville space matrix formalism.'],
    ),
    'S04_none': (
        {'formalism': 'sphten-liouv', 'approximation': 'none'}, {},
        [_SPHTEN, 'starting with complete basis set on all spins...'],
    ),
    'S05_ik0': (
        {'formalism': 'sphten-liouv', 'approximation': 'IK-0', 'inter_level': 3.0}, {},
        [_SPHTEN, 'IK-0 approximation - all correlations of all spins up to order 3 within each chemical substance.'],
    ),
    'S06_ik1_default': (
        {'formalism': 'sphten-liouv', 'approximation': 'IK-1', 'inter_level': 4, 'prox_level': 2.0,
         'connectivity': 'scalar_couplings'},
        {'prox_cutoff': 100.0, 'inter_cutoff': 1e-10},
        [_SPHTEN,
         'IK-1 approximation - spin correlations up to order 4 between directly coupled spins.',
         'IK-1 approximation - spin correlations up to order 2 between all spins within 100 Angstrom of each other.',
         'IK-1 approximation - coupling graph from scalar couplings, tensors with 2-norm below 1e-10 Hz dropped.'],
    ),
    'S07_ik1_loose': (
        {'formalism': 'sphten-liouv', 'approximation': 'IK-1', 'inter_level': 4.0, 'prox_level': 2,
         'connectivity': 'full_tensors'},
        {'prox_cutoff': 3.5, 'inter_cutoff': 1e-2},
        [_SPHTEN,
         'IK-1 approximation - spin correlations up to order 4 between directly coupled spins.',
         'IK-1 approximation - spin correlations up to order 2 between all spins within 3.5 Angstrom of each other.',
         'IK-1 approximation - coupling graph from full tensors, tensors with 2-norm below 0.01 Hz dropped.'],
    ),
    'S08_ik1_paranoid': (
        {'formalism': 'sphten-liouv', 'approximation': 'IK-1', 'inter_level': 4, 'prox_level': 2,
         'connectivity': 'scalar_couplings'},
        {'prox_cutoff': np.inf, 'inter_cutoff': np.finfo(float).eps},
        [_SPHTEN,
         'IK-1 approximation - spin correlations up to order 4 between directly coupled spins.',
         'IK-1 approximation - spin correlations up to order 2 between all spins within Inf Angstrom of each other.',
         'IK-1 approximation - coupling graph from scalar couplings, tensors with 2-norm below 2.2204e-16 Hz dropped.'],
    ),
    'S09_ik2': (
        {'formalism': 'sphten-liouv', 'approximation': 'IK-2', 'prox_level': 1.0, 'connectivity': 'scalar_couplings'},
        {'prox_cutoff': 5.0, 'inter_cutoff': 1.5e-7},
        [_SPHTEN,
         'IK-2 approximation - spin correlations involving all nearest neighbours of each spin on the coupling graph.',
         'IK-2 approximation - spin correlations up to order 1 between all spins within 5 Angstrom of each other.',
         'IK-2 approximation - coupling graph from scalar couplings, tensors with 2-norm below 1.5e-07 Hz dropped.'],
    ),
    'S10_ikdnp_eps': (
        {'formalism': 'sphten-liouv', 'approximation': 'IK-DNP', 'inter_level': [1, 2.0, 3]},
        {'inter_cutoff': np.finfo(float).eps},
        [_SPHTEN,
         'IK-DNP approximation | Max inter-electron correlation level:   1',
         'IK-DNP approximation | max electron-nuclear correlation level: 2',
         'IK-DNP approximation | max inter-nuclear correlation level:    3',
         'IK-DNP approximation | with nearest neighbours on the coupling graph.',
         'IK-DNP approximation | tensors with 2-norm below 2.2204e-16 Hz dropped.'],
    ),
    'S11_ikdnp_5': (
        {'formalism': 'sphten-liouv', 'approximation': 'IK-DNP', 'inter_level': [1, 2, 3]},
        {'inter_cutoff': 5.0},
        [_SPHTEN,
         'IK-DNP approximation | Max inter-electron correlation level:   1',
         'IK-DNP approximation | max electron-nuclear correlation level: 2',
         'IK-DNP approximation | max inter-nuclear correlation level:    3',
         'IK-DNP approximation | with nearest neighbours on the coupling graph.',
         'IK-DNP approximation | tensors with 2-norm below 5 Hz dropped.'],
    ),
    'S12_iksbs_5': (
        {'formalism': 'sphten-liouv', 'approximation': 'IK-SBS', 'inter_level': [2.0, 3, 4],
         'connectivity': 'full_tensors'},
        {'inter_cutoff': 5.0},
        [_SPHTEN,
         'IK-SBS approximation | max boson-boson correlation level: 2',
         'IK-SBS approximation | max spin-boson correlation level:  3',
         'IK-SBS approximation | max spin-spin correlation level:   4',
         'IK-SBS approximation | coupling graph from full tensors, tensors with 2-norm below 5 Hz dropped.'],
    ),
    'S13_iksbs_eps': (
        {'formalism': 'sphten-liouv', 'approximation': 'IK-SBS', 'inter_level': [1, 1, 1],
         'connectivity': 'scalar_couplings'},
        {'inter_cutoff': np.finfo(float).eps},
        [_SPHTEN,
         'IK-SBS approximation | max boson-boson correlation level: 1',
         'IK-SBS approximation | max spin-boson correlation level:  1',
         'IK-SBS approximation | max spin-spin correlation level:   1',
         'IK-SBS approximation | coupling graph from scalar couplings, '
         'tensors with 2-norm below 2.2204e-16 Hz dropped.'],
    ),
    'S14_iksbs_123': (
        {'formalism': 'sphten-liouv', 'approximation': 'IK-SBS', 'inter_level': [2, 3, 4],
         'connectivity': 'full_tensors'},
        {'inter_cutoff': 123.456},
        [_SPHTEN,
         'IK-SBS approximation | max boson-boson correlation level: 2',
         'IK-SBS approximation | max spin-boson correlation level:  3',
         'IK-SBS approximation | max spin-spin correlation level:   4',
         'IK-SBS approximation | coupling graph from full tensors, tensors with 2-norm below 123.456 Hz dropped.'],
    ),
    'S15_ik2_full_eps': (
        {'formalism': 'sphten-liouv', 'approximation': 'IK-2', 'prox_level': 3, 'connectivity': 'full_tensors'},
        {'prox_cutoff': 2.5, 'inter_cutoff': np.finfo(float).eps},
        [_SPHTEN,
         'IK-2 approximation - spin correlations involving all nearest neighbours of each spin on the coupling graph.',
         'IK-2 approximation - spin correlations up to order 3 between all spins within 2.5 Angstrom of each other.',
         'IK-2 approximation - coupling graph from full tensors, tensors with 2-norm below 2.2204e-16 Hz dropped.'],
    ),
}
# fmt: on


@pytest.mark.parametrize('name', sorted(MATLAB_CASES))
def test_every_line_matches_matlab(name):
    """Each case prints exactly MATLAB R2026a's lines, in order, and nothing else."""
    bas, tols, expected = MATLAB_CASES[name]
    assert _printed(dict(bas), dict(tols)) == expected


@pytest.mark.parametrize(
    ('bas', 'message'),
    [
        (
            {'formalism': 'sphten-liouv', 'approximation': 'IK-9'},
            'unrecognized approximation level - see the basis set preparation manual.',
        ),
        (
            {'formalism': 'foo', 'approximation': 'none'},
            'unrecognized formalism - see the basis preparation section of the manual.',
        ),
    ],
)
def test_unknown_names_raise_matlabs_message(bas, message):
    """MATLAB R2026a raises these two messages for an unknown approximation and formalism."""
    with pytest.raises(ValueError) as caught:
        _printed(bas)
    assert str(caught.value) == message


def test_a_non_dict_spin_system_is_refused():
    """The grumble: MATLAB's isstruct refusal, `spin_system must be a structure.`"""
    with pytest.raises(ValueError) as caught:
        summary_basis_opts(1)
    assert str(caught.value) == 'spin_system must be a structure.'


def test_an_unknown_approximation_still_prints_the_formalism_line_first():
    """The formalism line is emitted before the approximation switch refuses."""
    sink = io.StringIO()
    spin_system = {'sys': {'output': sink}, 'bas': {'formalism': 'sphten-liouv', 'approximation': 'IK-9'}}
    with pytest.raises(ValueError):
        summary_basis_opts(spin_system)
    assert [line.split(_PREFIX_SEPARATOR, 1)[1] for line in sink.getvalue().splitlines()] == [_SPHTEN]


@pytest.mark.parametrize(
    ('approximation', 'old_only'),
    [
        ('IK-0', {'level': 3}),
        ('IK-1', {'level': 4, 'space_level': 2, 'connectivity': 'scalar_couplings'}),
        ('IK-2', {'space_level': 2, 'connectivity': 'scalar_couplings'}),
        ('IK-DNP', {'level': [1, 2, 3]}),
        ('IK-SBS', {'level': [1, 2, 3], 'connectivity': 'full_tensors'}),
    ],
)
def test_the_retired_level_names_are_no_longer_read(approximation, old_only):
    """A dict carrying only `level` / `space_level` fails with KeyError on the new name.

    That is the proof the old spellings are not read as a silent fallback. basis()
    refuses them by name before it ever calls this function.
    """
    bas = {'formalism': 'sphten-liouv', 'approximation': approximation, **old_only}
    with pytest.raises(KeyError) as caught:
        _printed(bas, {'prox_cutoff': 100.0, 'inter_cutoff': 1e-10})
    assert caught.value.args[0] in ('inter_level', 'prox_level')


@pytest.mark.parametrize('container', [list, tuple, np.array])
@pytest.mark.parametrize('approximation', ['IK-DNP', 'IK-SBS'])
def test_level_vectors_print_the_same_from_any_sequence(approximation, container):
    """list, tuple and ndarray inter_level vectors print identical lines."""
    reference_bas = {'formalism': 'sphten-liouv', 'approximation': approximation, 'inter_level': [2, 3, 4]}
    probe_bas = dict(reference_bas, inter_level=container([2, 3, 4]))
    if approximation == 'IK-SBS':
        reference_bas['connectivity'] = probe_bas['connectivity'] = 'full_tensors'
    tols = {'inter_cutoff': 5.0}
    assert _printed(probe_bas, tols) == _printed(reference_bas, tols)
    assert [line.split(':')[-1].strip() for line in _printed(probe_bas, tols) if 'correlation level' in line] == [
        '2',
        '3',
        '4',
    ]


def test_the_connectivity_name_loses_its_underscore():
    """strrep(bas.connectivity,'_',' '): the only transformation of that field."""
    lines = _printed(
        {'formalism': 'sphten-liouv', 'approximation': 'IK-2', 'prox_level': 1, 'connectivity': 'full_tensors'},
        {'prox_cutoff': 5.0, 'inter_cutoff': 5.0},
    )
    assert lines[-1] == 'IK-2 approximation - coupling graph from full tensors, tensors with 2-norm below 5 Hz dropped.'


def test_a_hushed_system_prints_nothing_and_still_validates():
    """With sys['output'] == 'hush' nothing is written, and an unknown approximation still raises."""
    spin_system = {
        'sys': {'output': 'hush'},
        'bas': {'formalism': 'sphten-liouv', 'approximation': 'IK-SBS', 'inter_level': [1, 1, 1], 'connectivity': 'x'},
        'tols': {'inter_cutoff': 1e-10},
    }
    summary_basis_opts(spin_system)
    spin_system['bas'] = {'formalism': 'sphten-liouv', 'approximation': 'IK-9'}
    with pytest.raises(ValueError):
        summary_basis_opts(spin_system)
