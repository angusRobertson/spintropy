"""Tests for experiments/nmr_liquids/ct_hsqc.py. SCOPE31-PARTIAL

Target: src/spintropy/experiments/nmr_liquids/ct_hsqc.py

`ct_hsqc.m` fills the t1 stack with `rho_stack(:,n)=rho_current`, and
MATLAB assigns a sparse column into a full array without complaint. Here
`rho_current` comes straight out of `evolution(...,'final')`, which builds
its answer as a scipy `csc_matrix` and hands it to `clean_up`. `clean_up` makes
a column dense only when it has non-zeros and clean-up is enabled, so the
column stays sparse in three cases, and the fill must accept it in each:

- **the carbon has no proton partner.** With no C-H coupling the INEPT block
  leaves the carbon in its identity component, so the coherence selection
  `step(Cx,rho,pi/2)-step(Cx,rho,-pi/2)` of the `.m` is exactly zero and
  every later evolution returns an empty sparse column. This is what
  `ct_hsqc_strychnine` reaches through `dilute()`, on the isotopomers of its
  five quaternary carbons. MATLAB runs that example to completion.
- **`sys.disable` holds `'clean-up'`**, a legal option that `create.m`
  accepts, so `clean_up` returns its input untouched.
- **`sys.enable` holds `'paranoia'`**, which sets `zte_tol` to NaN, and
  `clean_up` returns early on a NaN tolerance.

The claims pinned here, against answers that do not come from the code under
test:

- **An uncoupled carbon gives two FIDs that are exactly zero.** The Cx
  selection difference is zero by the argument above, and every later step is
  linear, so MATLAB's `fid.pos` and `fid.neg` are zero arrays of shape
  `[npoints(2) npoints(1)]`. Checked against a coupled pair on the same grid,
  whose FIDs are not zero, so the zero is a statement about the physics and
  not about a sequence that returns nothing.
- **Switching clean-up off, or paranoia on, does not change the answer.**
  Clean-up governs how small values are tidied and paranoia how tightly the
  propagation converges; neither changes the dynamics. On this system the FIDs
  of both differ from the default run by 1.7e-13 on a signal of 1.0, and the
  tolerance is 1e-10.

One call after the fill, the last two options reach `evolution()`'s
`'observable'` body with a sparse `coil'*rho` product, a separate site in
`kernel/evolution.py` with a test of its own. So the two options are tested
twice. First the detection calls are handed a dense state, which changes no
value but steps around the `evolution.py` site, so what is left under test is
everything `ct_hsqc.py` does itself. Then they run end to end, through both
sites. The end-to-end test cannot tell the two sites apart; the stack-fill test
is the one that pins this one.

MATLAB has one numeric type, so `ct_hsqc.m`'s grumbler admits `npoints` written as
`[256.0 256.0]`, and `zeros`, the `1:npoints(1)` loop and `npoints(2)-1` then run. The
grumbler here admits the same whole-number floats, and numpy's `zeros`, `arange` and
`range` and the step count of `evolution()` refuse a float. A whole-number float
`npoints`, as a list or an array, must give exactly the integer `npoints`' FIDs.

Coverage: the t1 stack fill and the point counts only. The rest of `ct_hsqc()` is exercised end to
end by `src/spintropy/tests/kernel/test_nmr_liquids_alignment_suite.py` and by
the corpus examples `nmr_liquids/ct_hsqc_2spins` and `nmr_liquids/ct_hsqc_sucrose`.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create, ct_hsqc, liquid
from spintropy.experiments.nmr_liquids import ct_hsqc as ct_hsqc_module

NPOINTS = [3, 5]


def _run(J: float, disable: tuple[str, ...] = (), enable: tuple[str, ...] = (), npoints=None) -> dict:
    """Run ct_hsqc on a 13C-1H pair through the liquid context, as ct_hsqc_2spins does."""

    # A 13C-1H pair with the given one-bond coupling
    sys_data = {'isotopes': ['13C', '1H'], 'magnet': 5.9, 'output': 'hush'}
    sys_data['disable'] = list(disable)
    sys_data['enable'] = list(enable)
    inter = {'zeeman': {'scalar': [50.00, 3.00]}, 'coupling': {'scalar': [[None, J], [None, 0]]}}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys_data, inter)
    spin_system = basis(spin_system, bas)

    # A deliberately non-square grid, so that the output orientation is pinned
    npoints = list(NPOINTS) if npoints is None else npoints
    parameters = {'J': 140, 'sweep': [2500, 950], 'offset': [3000, 600], 'npoints': npoints}
    parameters['spins'] = ['13C', '1H']
    parameters['decouple_f2'] = ['13C']
    return liquid(spin_system, ct_hsqc, parameters, 'nmr')


@pytest.fixture(scope='module')
def coupled() -> dict:
    """The default run on a coupled pair, the reference for the other two options."""
    return _run(140.0)


def test_coupled_pair_gives_a_nonzero_signal(coupled):
    """The control: a coupled pair transfers, so the zero test below is not vacuous."""
    for name in ('pos', 'neg'):
        assert np.shape(coupled[name]) == (NPOINTS[1], NPOINTS[0])
        assert np.all(np.isfinite(coupled[name]))
        assert np.max(np.abs(coupled[name])) > 0.1


def test_uncoupled_carbon_returns_two_zero_fids():
    """A carbon with no proton partner returns zeros, as MATLAB does, instead of raising."""
    fid = _run(0.0)
    for name in ('pos', 'neg'):
        assert np.shape(fid[name]) == (NPOINTS[1], NPOINTS[0])
        assert np.array_equal(np.asarray(fid[name]), np.zeros((NPOINTS[1], NPOINTS[0])))


@pytest.mark.parametrize(
    'npoints',
    [
        pytest.param([float(NPOINTS[0]), float(NPOINTS[1])], id='float-list'),
        pytest.param(np.array(NPOINTS, dtype=float), id='float-array'),
        pytest.param([np.float64(NPOINTS[0]), np.float64(NPOINTS[1])], id='numpy-float-list'),
        pytest.param(np.array(NPOINTS, dtype=np.int64), id='int-array'),
        pytest.param([float(NPOINTS[0]), NPOINTS[1]], id='mixed-list'),
    ],
)
def test_whole_number_float_npoints_give_the_integer_answer(coupled, npoints):
    """npoints written as 3.0 and 5.0 passes the grumbler, as in MATLAB, and gives the integer run's FIDs."""
    fid = _run(140.0, npoints=npoints)
    for name in ('pos', 'neg'):
        assert np.shape(fid[name]) == (NPOINTS[1], NPOINTS[0])
        np.testing.assert_array_equal(fid[name], coupled[name])


def test_the_callers_npoints_are_left_as_given():
    """The float npoints the caller passed are still floats afterwards."""
    npoints = [float(NPOINTS[0]), float(NPOINTS[1])]
    _run(140.0, npoints=npoints)
    assert all(isinstance(count, float) for count in npoints)


OPTIONS = [
    pytest.param({'disable': ('clean-up',)}, id='clean-up-disabled'),
    pytest.param({'enable': ('paranoia',)}, id='paranoia-enabled'),
]


@pytest.mark.parametrize('option', OPTIONS)
def test_sparse_preserving_options_clear_the_stack_fill(coupled, option, monkeypatch):
    """With clean-up off or paranoia on, ct_hsqc's own code runs and the FIDs match the default run.

    The detection calls are handed a dense state, which changes no value. That
    steps around the separate evolution.py site, so what is under test here is
    everything ct_hsqc.py does itself.
    """

    # Densify only the state that goes into the two detection calls
    real_evolution = ct_hsqc_module.evolution

    def dense_detection(spin_system, L, coil, rho, timestep, nsteps, output):
        if output == 'observable' and sps.issparse(rho):
            rho = rho.toarray()
        return real_evolution(spin_system, L, coil, rho, timestep, nsteps, output)

    monkeypatch.setattr(ct_hsqc_module, 'evolution', dense_detection)

    # The stack fill must accept the sparse columns these options leave behind
    fid = _run(140.0, **option)
    for name in ('pos', 'neg'):
        assert np.shape(fid[name]) == (NPOINTS[1], NPOINTS[0])
        np.testing.assert_allclose(fid[name], coupled[name], rtol=0, atol=1e-10)


@pytest.mark.parametrize('option', OPTIONS)
def test_sparse_preserving_options_end_to_end(coupled, option):
    """End to end the same two options match the default run, through ct_hsqc.py's fill and evolution.py's."""
    fid = _run(140.0, **option)
    for name in ('pos', 'neg'):
        np.testing.assert_allclose(fid[name], coupled[name], rtol=0, atol=1e-10)
