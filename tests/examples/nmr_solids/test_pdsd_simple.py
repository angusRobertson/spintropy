"""Tests for examples/nmr_solids/pdsd_simple.py.

Two files must agree here: the read pulse in ``experiments/nmr_solids/pdsd.m``
is ``Cx``, and this example's F2 Fourier transform takes ``imag()``. The read
pulse multiplies the stored-magnetisation signal by ``1j``, and
``imag(fft(1j*s)) == real(fft(s))``, so changing either alone turns the F2
lineshape dispersive; only the pair keeps it absorptive.

The example as written is in the minutes tier -- a 100-point powder grid under
MAS -- so it is not run here. Three things are checked instead:

- the F2 transform takes ``np.imag`` of both States components, read out of the
  example's own source, and the final ``np.real`` is still there;
- the example's whole processing chain, fed by the REAL ``pdsd()`` on an
  isolated carbon in place of the powder simulation, gives one positive,
  absorptive peak on the diagonal. This is the test that the two files agree
  with each other; it is silent about which of the two conventions they agree
  on, which is what the source guard above and ``test_pdsd.py`` pin;
- ``kfigure()`` comes before ``scale_figure()``, as in the .m, so the figure
  that is scaled is the one plotted into.

Coverage: SCOPE31-PARTIAL -- the F2 transform and the figure order. The powder
simulation itself is covered only by the corpus run.
"""

from __future__ import annotations

import ast
import inspect

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

from spintropy import assume, basis, create, hamiltonian, kinetics, relaxation
from spintropy.examples.nmr_solids import pdsd_simple as module
from spintropy.kernel.plotting.scale_figure import _MATLAB_FIGURE_INCHES


def _example_function() -> ast.FunctionDef:
    """The parsed body of pdsd_simple()."""
    tree = ast.parse(inspect.getsource(module))
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'pdsd_simple')


def _assignments_to(name: str) -> list[ast.expr]:
    """Every right-hand side assigned to `name` inside pdsd_simple()."""
    return [
        node.value
        for node in ast.walk(_example_function())
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)
    ]


def _outer_call(expr: ast.expr) -> str:
    """The dotted name of the outermost call in `expr`, e.g. 'np.imag'."""
    assert isinstance(expr, ast.Call), ast.dump(expr)
    return ast.unparse(expr.func)


@pytest.mark.parametrize('name', ['f1_cos', 'f1_sin'])
def test_the_f2_transform_takes_the_imaginary_part(name):
    """pdsd_simple.m: f1_cos=imag(fftshift(fft(fid.cos,...),1)); f1_sin likewise."""
    values = _assignments_to(name)

    assert len(values) == 1
    assert _outer_call(values[0]) == 'np.imag'
    assert _outer_call(values[0].args[0]) == 'fftshift'


def test_the_final_spectrum_is_still_the_real_part():
    """The final spectrum=real(spectrum) must stay."""
    values = _assignments_to('spectrum')

    assert [ast.unparse(v) for v in values][-1] == 'np.real(spectrum)'


def _isolated_carbon_singlerot(spin_system, pulse_sequence, parameters, assumptions):
    """Stands in for singlerot(): runs the pulse sequence it is handed on a static isolated carbon."""
    sys_spec = {'magnet': 21.1356, 'isotopes': ['13C', '1H'], 'output': 'hush'}
    inter_spec = {'zeeman': {'scalar': [10.0, 0.0]}}
    bas_spec = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    carbon = assume(basis(create(sys_spec, inter_spec), bas_spec), assumptions)
    H, _ = hamiltonian(carbon)
    local = dict(parameters)
    local['spc_dim'] = 1
    return pulse_sequence(carbon, local, H, relaxation(carbon), kinetics(carbon))


@pytest.fixture(scope='module')
def example_run():
    """Run pdsd_simple() once with the powder simulation replaced; return the spectrum and figure state."""
    captured: dict = {}
    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'singlerot', _isolated_carbon_singlerot)
    patch.setattr(module, 'spinach_capture', lambda **outputs: captured.update(outputs))
    plt.close('all')
    try:
        module.pdsd_simple()
        figures = [plt.figure(n) for n in plt.get_fignums()]
        sizes = [tuple(f.get_size_inches()) for f in figures]
        default = tuple(_MATLAB_FIGURE_INCHES)
    finally:
        plt.close('all')
        patch.undo()
    return captured['spectrum'], sizes, default


def test_the_processing_chain_gives_a_positive_absorptive_diagonal_peak(example_run):
    """pdsd() and the example's F2 transform must agree, or the F2 lineshape turns dispersive.

    Absorptive: the deepest negative excursion is under 10% of the peak. A
    dispersive F2 lineshape has lobes of either sign of comparable height.
    """
    spectrum, _, _ = example_run

    assert spectrum.shape == (1024, 1024)
    row, col = np.unravel_index(np.argmax(spectrum), spectrum.shape)
    assert spectrum.max() > 0
    assert abs(spectrum.min()) < 0.1 * spectrum.max()
    assert row == col


def test_the_plotted_figure_is_the_one_that_was_scaled(example_run):
    """pdsd_simple.m: kfigure(); scale_figure([1.5 2.0]); -- one figure, scaled."""
    _, sizes, default = example_run

    assert len(sizes) == 1
    np.testing.assert_allclose(sizes[0], (1.5 * default[0], 2.0 * default[1]), rtol=1e-12)
