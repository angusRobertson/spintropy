"""Sequence-parameter tests for examples/esr_sol_pulsed/endor_mims_nox_powder.py.

The example itself is a powder average over `rep_2ang_12800pts_sph` and is not
run here -- that is the corpus tier's job. What IS checked is the example's
three cost parameters, npoints, sweep and zerofill: three transcribed numbers
with nothing but a reviewer's eye between them and a silent drift from the .m.

So the parameter block is read out of the `.py` under `src/`. It is not
executed: it is parsed with `ast` over its `parameters['<name>'] = <literal>`
assignments.

`test_the_post_resync_values_are_pinned` states the three current numbers
outright, and `test_the_pre_resync_values_are_gone` refuses those of the .m's
earlier revision.

The last test is the reason 3e8 is enough sweep, computed rather than asserted:
every Mims ENDOR line of this spin system is bounded by
`nu_N + sigma_max(A)/2`, and that bound has to fall inside the Nyquist window
the example asks for.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from spintropy import spin
from _paths import PACKAGE

_DOT_PY = PACKAGE / 'examples' / 'esr_sol_pulsed' / 'endor_mims_nox_powder.py'

# The example's own field, repeated here only so the physics bound below has a
# number to work with.
_MAGNET_TESLA = 3.5


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def _python_parameters(path: Path) -> dict[str, float | str | list[str]]:
    """Every `parameters['<name>'] = <literal>` assignment in a .py example."""
    out: dict[str, float | str | list[str]] = {}
    for node in ast.walk(ast.parse(path.read_text())):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Subscript):
            continue
        if not (isinstance(target.value, ast.Name) and target.value.id == 'parameters'):
            continue
        if not (isinstance(target.slice, ast.Constant) and isinstance(target.slice.value, str)):
            continue
        out[target.slice.value] = ast.literal_eval(node.value)
    return out


def _python_hyperfine(path: Path) -> np.ndarray:
    """The `inter['coupling']['matrix'][0][1] = np.array([...]) * <scale>` tensor, in Hz."""
    for node in ast.walk(ast.parse(path.read_text())):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        if ast.unparse(node.targets[0]) != "inter['coupling']['matrix'][0][1]":
            continue
        value = node.value
        assert isinstance(value, ast.BinOp) and isinstance(value.op, ast.Mult), (
            'expected `np.array([...]) * <scale>`; the extractor understands nothing else'
        )
        assert isinstance(value.left, ast.Call) and ast.unparse(value.left.func) == 'np.array'
        return np.array(ast.literal_eval(value.left.args[0])) * ast.literal_eval(value.right)
    raise AssertionError(f"no inter['coupling']['matrix'][0][1] assignment in {path}")


@pytest.fixture(scope='module')
def python_parameters() -> dict[str, float | str | list[str]]:
    return _python_parameters(_DOT_PY)


# ---------------------------------------------------------------------------
# The extractors have to have found something
# ---------------------------------------------------------------------------


class TestExtraction:
    """A parser that silently matches nothing reads as a clean bill of health."""

    def test_the_python_side_is_not_empty(self, python_parameters):
        assert len(python_parameters) == 8, sorted(python_parameters)


# ---------------------------------------------------------------------------
# The current values
# ---------------------------------------------------------------------------


class TestPostResyncValues:
    """One end nailed down, so that two stale files cannot agree their way to green.

    The live .m has npoints 128, sweep 3e8 and zerofill 512, where its earlier
    revision had 512, 10e8 and 4096.
    """

    @pytest.mark.parametrize(
        ('name', 'expected'),
        [('npoints', 128.0), ('sweep', 3e8), ('zerofill', 512.0), ('tau', 100e-9), ('offset', 0.0)],
    )
    def test_the_post_resync_values_are_pinned(self, name, expected, python_parameters):
        assert python_parameters[name] == expected

    @pytest.mark.parametrize('name', ['npoints', 'sweep', 'zerofill'])
    def test_the_pre_resync_values_are_gone(self, name, python_parameters):
        superseded = {'npoints': 512.0, 'sweep': 10e8, 'zerofill': 4096.0}
        assert python_parameters[name] != superseded[name]


# ---------------------------------------------------------------------------
# Why the cheaper grid is still enough
# ---------------------------------------------------------------------------


class TestTheWindowStillHoldsTheSpectrum:
    """A narrower sweep is only a saving if nothing folds into it.

    `endor_mims` steps the indirect dimension by `1/sweep`, so the Nyquist
    window is +/- sweep/2. For an S=1/2, I=1 pair with no quadrupolar term, the
    ENDOR frequency of either electron manifold at orientation `n` is the
    magnitude of `nu_N*n -/+ (A @ n)/2`, which is bounded above by
    `nu_N + sigma_max(A)/2` -- and A is symmetric here, so sigma_max is its
    largest absolute eigenvalue.
    """

    def test_zerofilling_pads_rather_than_truncates(self, python_parameters):
        assert float(python_parameters['zerofill']) >= float(python_parameters['npoints'])

    def test_every_endor_line_fits_inside_the_nyquist_window(self, python_parameters):
        _, gamma_14n, _ = spin('14N')
        nu_n = abs(gamma_14n) * _MAGNET_TESLA / (2 * np.pi)
        hyperfine = _python_hyperfine(_DOT_PY)
        bound = nu_n + np.linalg.norm(hyperfine, 2) / 2
        nyquist = float(python_parameters['sweep']) / 2
        assert bound < nyquist, f'lines reach {bound / 1e6:.2f} MHz, window is +/- {nyquist / 1e6:.2f} MHz'

    def test_the_window_is_no_longer_mostly_empty(self, python_parameters):
        # A wider sweep buys headroom that nothing in this spin system uses
        _, gamma_14n, _ = spin('14N')
        nu_n = abs(gamma_14n) * _MAGNET_TESLA / (2 * np.pi)
        bound = nu_n + np.linalg.norm(_python_hyperfine(_DOT_PY), 2) / 2
        assert (float(python_parameters['sweep']) / 2) / bound < 4.0
