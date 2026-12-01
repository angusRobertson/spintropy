"""Tests for examples/fundamentals/state_tests/thermal_equilibrium_4.py.

relaxation.m's grumble() refuses rlx.keep='diagonal' in zeeman-liouv, and the
example sets

    inter.rlx_keep='labframe';

The example loops over sphten-liouv and zeeman-liouv, so with 'diagonal' its
second iteration would be refused, by relaxation.m and relaxation() alike. The
choice changes no number. The only theory is damp, which relaxation.m adds
after the keep switch, so the R entering the switch is the zero matrix and
'diagonal' and 'labframe' leave it the same.

The example is run as written, through its public function. create(), basis()
and relaxation() are wrapped in the example module's namespace only, to record
what the example passes and gets back; each wrapper calls the real function.

Coverage: SCOPE31-PARTIAL -- the retention policy the example declares, that
both formalism iterations reach relaxation() and the example reaches its PASSED
line, and that 'diagonal' and 'labframe' give the same R where both are allowed.
The two R*rho_eq checks are the example's own and are not re-derived here.
"""

from __future__ import annotations

import contextlib
import copy
import io

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create, relaxation
from spintropy.examples.fundamentals.state_tests import thermal_equilibrium_4 as module


@pytest.fixture(scope='module')
def example_run():
    """Run thermal_equilibrium_4() as written; return what it built, returned and printed."""

    recorded: dict = {'sys': [], 'inter': [], 'bas': [], 'relaxation': []}

    def recording_create(sys, inter):
        recorded['sys'].append(copy.deepcopy(sys))
        recorded['inter'].append(copy.deepcopy(inter))
        return create(sys, inter)

    def recording_basis(spin_system, bas):
        recorded['bas'].append(copy.deepcopy(bas))
        return basis(spin_system, bas)

    def recording_relaxation(spin_system, *args):
        R = relaxation(spin_system, *args)
        recorded['relaxation'].append((spin_system['bas']['formalism'], spin_system['rlx']['keep'], R))
        return R

    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'create', recording_create)
    patch.setattr(module, 'basis', recording_basis)
    patch.setattr(module, 'relaxation', recording_relaxation)
    stdout = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout):
            module.thermal_equilibrium_4()
    except Exception as error:
        recorded['error'] = error
    finally:
        patch.undo()
    recorded['printed'] = stdout.getvalue()
    return recorded


def _dense(matrix) -> np.ndarray:
    """A dense array from whatever relaxation() returned."""
    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


def test_the_example_runs_to_its_passed_line(example_run):
    """With rlx_keep='diagonal', the zeeman-liouv iteration would be refused."""
    assert 'error' not in example_run, repr(example_run.get('error'))
    assert 'R*rho_eq action test PASSED.' in example_run['printed']


def test_both_formalisms_reach_relaxation_with_full_retention(example_run):
    """The .m's formalisms={'sphten-liouv','zeeman-liouv'}, each with inter.rlx_keep='labframe'."""
    assert [bas['formalism'] for bas in example_run['bas']] == ['sphten-liouv', 'zeeman-liouv']
    assert [inter['rlx_keep'] for inter in example_run['inter']] == ['labframe', 'labframe']
    assert [(formalism, keep) for formalism, keep, _ in example_run['relaxation']] == [
        ('sphten-liouv', 'labframe'),
        ('zeeman-liouv', 'labframe'),
    ]


def test_the_retention_edit_changes_no_number(example_run):
    """In sphten-liouv, where 'diagonal' is still allowed, it gives the R 'labframe' gave.

    The damping rate is 5 s^-1 and the relaxation superoperator damps every
    state but the unit state, so the recorded R is checked to be non-zero first.
    """
    formalism, _, labframe = example_run['relaxation'][0]
    assert formalism == 'sphten-liouv'
    assert np.abs(_dense(labframe)).max() > 1

    sys = copy.deepcopy(example_run['sys'][0])
    sys['output'] = 'hush'
    inter = copy.deepcopy(example_run['inter'][0])
    inter['rlx_keep'] = 'diagonal'
    spin_system = basis(create(sys, inter), example_run['bas'][0])

    assert np.array_equal(_dense(relaxation(spin_system)), _dense(labframe))
