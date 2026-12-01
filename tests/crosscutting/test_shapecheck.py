"""Proves what the runtime shape-check tier does and does not catch.

`spintropy._shapecheck` rewrites modules as they are imported, so it cannot be
switched on inside a test process that has already imported the package. Every
check here therefore runs in a subprocess, which is also the honest way to
measure it: the tier is a property of a whole interpreter run, not of a call.

The negative controls matter as much as the positive ones. A wrong shape must
sail through with the hook OFF -- that is the boundary this tier exists to
close, and it is what mypy could not close no matter how it was configured.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

# Enough of a wait that a loaded box does not fail the suite spuriously
_TIMEOUT = 300


def _run(body: str, *, shapecheck: bool) -> subprocess.CompletedProcess[str]:
    """Run a snippet in a fresh interpreter, with the hook on or off."""

    # The hook must be installed before the modules it instruments are imported
    preamble = 'from spintropy import _shapecheck\n_shapecheck.install()\n' if shapecheck else ''

    return subprocess.run(
        [sys.executable, '-c', preamble + textwrap.dedent(body)],
        capture_output=True,
        text=True,
        timeout=_TIMEOUT,
    )


# ----------------------------------------------------------------- shapes

# euler2dcm promises a 3x3; frac2cart promises its output shares the input's
# leading dimension. Each snippet breaks exactly one of those promises.
_VIOLATIONS = {
    'valid_call_survives': """
        from spintropy import euler2dcm

        # The control: a correct call must still return, and return a 3x3
        print('CALLED', euler2dcm(0.1, 0.2, 0.3).shape)
    """,
    'trailing_axis_not_3': """
        import numpy as np
        from spintropy import frac2cart

        # ABC is declared Real[np.ndarray, 'n 3'] -- this one has 4 columns
        frac2cart(1.0, 1.0, 1.0, 90.0, 90.0, 90.0, np.zeros((5, 4)))
        print('CALLED')
    """,
    'not_3_by_3': """
        import numpy as np
        from spintropy import mat2sphten

        # M is declared Num[np.ndarray, '3 3']
        mat2sphten(np.zeros((4, 4)))
        print('CALLED')
    """,
}


@pytest.mark.parametrize('case', sorted(_VIOLATIONS))
def test_shape_violation_is_caught_when_enabled(case: str) -> None:
    """With the tier on, a declared extent that is wrong stops the call."""

    result = _run(_VIOLATIONS[case], shapecheck=True)

    # One of the three is a valid call and must survive; the other two must not
    if case == 'valid_call_survives':
        assert result.returncode == 0, result.stderr
        assert 'CALLED (3, 3)' in result.stdout
        return

    assert result.returncode != 0, f'{case} was accepted with the tier ON:\n{result.stdout}'
    assert 'TypeCheckError' in result.stderr, result.stderr


@pytest.mark.parametrize('case', ['trailing_axis_not_3', 'not_3_by_3'])
def test_shape_violation_is_invisible_when_disabled(case: str) -> None:
    """Negative control: with the tier off, nothing checks the extents.

    Both calls reach the function's own `_grumble`, which is what actually
    rejects them today -- so this asserts the FAILURE MODE differs, not that
    the call succeeds. A jaxtyping annotation with the hook off is inert.
    """

    result = _run(_VIOLATIONS[case], shapecheck=False)

    # Whatever happens, it is not the shape checker that happened
    assert 'TypeCheckError' not in result.stderr, (
        f'{case} raised a jaxtyping error with the tier OFF -- the hook leaked:\n{result.stderr}'
    )


def test_scalar_widening_holds() -> None:
    """Integers reach functions whose signatures were widened to admit them.

    The physics tier passes spin quantum numbers, angles and amplitudes as
    `1`, `2`, `0`, which a bare `float` annotation rejects under the shape
    checker.
    """

    result = _run(
        """
        import numpy as np
        from spintropy import clebsch_gordan, euler2dcm, marange, wigner, wigner_3j

        # Python ints throughout -- the form the .m-derived tests actually use
        euler2dcm(0, 0, 0)
        wigner(1, 0, 0, 0)
        wigner_3j(1, 0, 1, 0, 0, 0)
        clebsch_gordan(1, 0, 1, 0, 1, 0)
        marange(-2, 1, 2)

        # ...and numpy integer scalars, which no numeric-tower setting covers
        euler2dcm(np.int64(0), np.int64(0), np.int64(0))
        print('OK')
        """,
        shapecheck=True,
    )

    assert result.returncode == 0, result.stderr
    assert 'OK' in result.stdout
