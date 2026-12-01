"""Contract tests for examples/nmr_solids/case_studies/mathies_14n_13c/powder_gly_14n.py.

Two facts about this example's text are pinned, and neither changes a number
it computes:

- **The header describes a static 14N powder spectrum.** The body calls the
  static `powder()` context and sets no spinning rate or axis, so the header
  must not call it a MAS spectrum or name the Fokker-Planck MAS formalism. It
  also says what the second trace is: a simulation with the quadrupolar
  parameters O'Dell and Schurko measured, not an experimental spectrum.
- **The file and its function are named `powder_gly_14n`**, as the `.m` is,
  and the name `mas_powder_gly_14n` is gone.

What is asserted is that text, the name, the absence of the other one, and --
as a guard on the header's truth rather than as proof of any code change --
that the calculation really is a static powder average.

`powder` is replaced by a recorder, so no powder average is run. `c2spinach`,
`castep2nqi`, `shift_iso`, `create`, `basis`, `state`, the apodisation and the
plotting run for real on the one-14N glycine system.
"""

from __future__ import annotations

import ast
import copy
import importlib
import pathlib

import numpy as np
import pytest

import spintropy.examples.nmr_solids.case_studies.mathies_14n_13c.powder_gly_14n as module
from spintropy import acquire, eeqq2nqi

# The first six lines of the .m header after df18b621, verbatim
UPSTREAM_HEADER = [
    'Static 14N powder spectrum of glycine (assuming decoupling of',
    '1H and 13C), computed on a spherical grid from CASTEP tensors',
    'and compared to a simulation using the quadrupolar parameters',
    "measured by O'Dell and Schurko (PCCP 2009, DOI 10.1039/b906114b).",
    'Numerical rotating frame transformation is used because 14N',
    'quadrupolar interaction is large.',
]


@pytest.fixture(scope='module', autouse=True)
def headless_backend():
    """Draw into a buffer, and put the backend back afterwards."""
    import matplotlib

    previous = matplotlib.get_backend()
    matplotlib.use('Agg', force=True)
    yield
    matplotlib.use(previous, force=True)


@pytest.fixture(scope='module')
def recorded():
    """Run the example once with `powder()` replaced by a recorder.

    The example overwrites `spin_system['inter']['coupling']['matrix'][0][0]`
    between its two `powder` calls, so the recorder deep-copies the coupling
    at call time rather than keeping a reference to the dict.
    """
    import matplotlib.pyplot as plt

    calls: list = []

    real_powder = module.powder
    real_capture = module.spinach_capture
    real_show = plt.show

    def fake_powder(spin_system, pulse_sequence, parameters, assumptions):
        calls.append(
            {
                'pulse_sequence': pulse_sequence,
                'parameters': dict(parameters),
                'assumptions': assumptions,
                'coupling': copy.deepcopy(spin_system['inter']['coupling']['matrix'][0][0]),
            }
        )
        return np.arange(parameters['npoints'], dtype=complex) + 1.0

    module.powder = fake_powder
    module.spinach_capture = lambda **outputs: None
    plt.show = lambda *args, **kwargs: None
    try:
        module.powder_gly_14n()
    finally:
        module.powder = real_powder
        module.spinach_capture = real_capture
        plt.show = real_show
        plt.close('all')

    return calls


def dense(matrix):
    """Whatever Spinach handed back, as a dense array."""
    return np.asarray(matrix.toarray() if hasattr(matrix, 'toarray') else matrix)


class TestTheCorrectedHeader:
    """The header describes a static calculation."""

    def test_the_module_header_is_the_m_header(self):
        assert module.__doc__.strip().splitlines()[:6] == UPSTREAM_HEADER

    def test_the_withdrawn_description_is_gone(self):
        """The text names neither MAS nor the Fokker-Planck formalism."""
        assert 'MAS' not in module.__doc__
        assert 'Fokker-Planck' not in module.__doc__

    def test_the_function_docstring_agrees(self):
        """The function's one-line docstring says neither "MAS" nor
        "experimental": both are false of this calculation."""
        doc = module.powder_gly_14n.__doc__
        assert doc.startswith('Static 14N powder spectrum')
        assert 'MAS' not in doc
        assert 'experimental' not in doc


class TestTheRename:
    """The example and its function are named powder_gly_14n, as the .m is."""

    def test_the_example_is_named_after_its_file(self):
        assert callable(module.powder_gly_14n)
        assert not hasattr(module, 'mas_powder_gly_14n')

    def test_the_old_module_is_gone(self):
        """A move done as a copy would leave the old file importable."""
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module('spintropy.examples.nmr_solids.case_studies.mathies_14n_13c.mas_powder_gly_14n')

    def test_the_script_entry_point_calls_the_new_name(self):
        """The example runner executes the file with `__name__` set to
        `'__main__'`, so this block is what a corpus run calls. Importing the
        module never reaches it, so a stale `mas_powder_gly_14n()` there
        would pass every other test and raise `NameError` in the corpus."""
        tree = ast.parse(pathlib.Path(module.__file__).read_text())
        blocks = [
            node
            for node in tree.body
            if isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'"
        ]
        assert len(blocks) == 1
        assert [ast.unparse(statement) for statement in blocks[0].body] == ['powder_gly_14n()']


class TestItIsAStaticPowderCalculation:
    """Guards the header's claim against the code: evidence that the header
    is true, not proof of a code change."""

    def test_two_static_powder_averages(self, recorded):
        assert len(recorded) == 2
        for call in recorded:
            assert call['pulse_sequence'] is acquire
            assert call['assumptions'] == 'nmr'

    def test_nothing_spins(self, recorded):
        """A MAS context needs a rate and a rotor axis; neither is set."""
        for call in recorded:
            assert 'rate' not in call['parameters']
            assert 'axis' not in call['parameters']

    def test_the_grid_is_the_spherical_one(self, recorded):
        for call in recorded:
            assert call['parameters']['grid'] == 'rep_2ang_12800pts_sph'

    def test_the_second_trace_uses_the_measured_nqi(self, recorded):
        """`dell_nqi=2*pi*eeqq2nqi(1.18e6,0.53,1,[0 0 0]);` -- the
        O'Dell and Schurko parameters, in rad/s. The first trace is the
        CASTEP tensor and must differ from it."""
        measured = 2 * np.pi * eeqq2nqi(1.18e6, 0.53, 1, np.array([0, 0, 0]))
        assert np.allclose(dense(recorded[1]['coupling']), measured, rtol=0, atol=0)
        assert not np.allclose(dense(recorded[0]['coupling']), measured)
