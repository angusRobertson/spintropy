"""Tests for examples/fundamentals/state_tests/thermal_equilibrium_5.py.

relaxation.m's grumble() refuses rlx.keep='diagonal' in zeeman-liouv, and the
example sets

    inter.rlx_keep='labframe';

The example builds its evolution generator with relaxation() in sphten-liouv
and in zeeman-liouv, once per thermalisation method. So with 'diagonal' the
third build, the first in zeeman-liouv, would be refused, by relaxation.m and
relaxation() alike, and the cross-check would never run. The choice changes no
number. The only theory is damp, which relaxation.m adds after the keep switch,
so the R entering the switch is the zero matrix and 'diagonal' and 'labframe'
leave it the same. Thermalisation comes after damping, in both.

The example is run as written, through its public function. create(), basis()
and relaxation() are wrapped in the example module's namespace only, to record
what the example passes and gets back; each wrapper calls the real function.

Coverage: SCOPE31-PARTIAL -- the retention policy the example declares, that
all four formalism and method builds reach relaxation() and the example reaches
its PASSED line, and that 'diagonal' and 'labframe' give the same thermalised R
where both are allowed. The trajectory cross-check is the example's own and is
not re-derived here.
"""

from __future__ import annotations

import contextlib
import copy
import io

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, basis, create, relaxation
from spintropy.examples.fundamentals.state_tests import thermal_equilibrium_5 as module


@pytest.fixture(scope='module')
def example_run():
    """Run thermal_equilibrium_5() as written; return what it built, returned and printed."""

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
        recorded['relaxation'].append(
            (spin_system['bas']['formalism'], spin_system['rlx']['keep'], spin_system['rlx']['equilibrium'], R)
        )
        return R

    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'create', recording_create)
    patch.setattr(module, 'basis', recording_basis)
    patch.setattr(module, 'relaxation', recording_relaxation)
    stdout = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout):
            module.thermal_equilibrium_5()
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
    """With rlx_keep='diagonal', the first zeeman-liouv build would be refused."""
    assert 'error' not in example_run, repr(example_run.get('error'))
    assert 'Thermalisation formalism-method cross-check PASSED.' in example_run['printed']


def test_every_build_reaches_relaxation_with_full_retention(example_run):
    """The .m's two formalisms times methods={'dibari','IME'}, each with inter.rlx_keep='labframe'."""
    assert [inter['rlx_keep'] for inter in example_run['inter']] == ['labframe'] * 4
    assert [(formalism, keep, method) for formalism, keep, method, _ in example_run['relaxation']] == [
        ('sphten-liouv', 'labframe', 'dibari'),
        ('sphten-liouv', 'labframe', 'IME'),
        ('zeeman-liouv', 'labframe', 'dibari'),
        ('zeeman-liouv', 'labframe', 'IME'),
    ]


@pytest.mark.parametrize('build', [0, 1], ids=['dibari', 'IME'])
def test_the_retention_edit_changes_no_number(example_run, build):
    """In sphten-liouv, where 'diagonal' is still allowed, it gives the thermalised R 'labframe' gave.

    The example calls relaxation() after assume(spin_system,'nmr'), so the
    rebuilt system takes the same assumption.
    """
    formalism, _, method, labframe = example_run['relaxation'][build]
    assert formalism == 'sphten-liouv'
    assert np.abs(_dense(labframe)).max() > 1

    sys = copy.deepcopy(example_run['sys'][build])
    sys['output'] = 'hush'
    inter = copy.deepcopy(example_run['inter'][build])
    assert inter['equilibrium'] == method
    inter['rlx_keep'] = 'diagonal'
    spin_system = assume(basis(create(sys, inter), example_run['bas'][build]), 'nmr')

    assert np.array_equal(_dense(relaxation(spin_system)), _dense(labframe))
