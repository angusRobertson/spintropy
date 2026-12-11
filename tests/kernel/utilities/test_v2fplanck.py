"""Tests for kernel/utilities/v2fplanck.py.

Target: src/spintropy/kernel/utilities/v2fplanck.py

Four behaviours of the `.m`'s `grumble()` and body each have their own section
below.

**The per-voxel tensor guards.** A symmetry test and a positive
semidefiniteness test, in both the 2-D and the 3-D branch of `grumble()`. The
semidefiniteness test stacks the per-voxel tensors and tests the spectrum,
because a chain of leading principal minors against a bare `<0` rejects
legitimate rank-deficient tensor fields whose minors round negative. The
sections below name the minor each case is aimed at, because that is what
makes each input interesting, but the gate they drive is

```
d_ten=reshape([parameters.dxx(:) d_off(:) d_off(:) parameters.dyy(:)]',...
              [2 2 numel(d_off)]); d_eig=pageeig(d_ten);
if any(min(d_eig,[],1)<-20*eps()*max(abs(d_eig),[],1),'all')
    error('the diffusion tensor field must be positive semidefinite at every voxel.');
```

and every verdict asserted here is the same under the principal-minor chain. The
one input whose verdict the two gates disagree on has its own test, below the
boundary case.

**The 1-D `dxx` clause**, which applies whether or not a velocity field is
present.

**The off-diagonal sign rule.** Off-diagonal diffusion components are
legitimately negative, so the component loops test no sign of them; asserted
here so a future edit cannot introduce `any(d(:)<0)`.

**The uniform-velocity predicate.** A scalar `u`/`v`/`w` is legal, meaning
spatially uniform flow. MATLAB's `isscalar` is a SIZE test where `np.isscalar`
is a CLASS test, so `v2fplanck` spells the `.m` body's
`if isscalar(parameters.u)` as `np.size(parameters['u']) == 1` and extracts the
value with `.item()`. Every scalar spelling numpy has is checked against the
explicit full-field answer.

`diffusion_test_2c` is pinned because it sits exactly on the semidefiniteness
boundary: with `dxx=dxy=dyx=dyy=5e-5` the tensor is exactly rank one at every
voxel. Its leading 2x2 minor is exactly `0.0`, which a bare `<0` passes by a
margin of nothing; its smallest eigenvalue is exactly `0.0`, which
`-20*eps*1e-4` passes with room.

**The polyadic lift.** With 'polyadic' enabled, `hydrodynamics` hands back
polyadics for a two- or three-dimensional sample, and `kron(F,opium(spn_dim,1))`
then appends the spin identity to every term of the polyadic generator. The
last section pins that the generator stays a Polyadic, that each term ends in
the spin-space identity, and that it inflates to the sparse generator of the
same sample. For the same two-dimensional sample MATLAB R2025b returns two
terms with the same cores, `[opium(12,-0.2i), D_x, opium(3,1)]` and
`[D_y, opium(30,-0.1i)]`, equal to its sparse generator with a largest
difference of 0. The port scales `D_x` rather than `opium(12)` by `-0.2i`,
which changes no entry of the product, so the coefficient of that identity is
not asserted.

Apart from that last section, nothing here has been compared against MATLAB.
"""

from __future__ import annotations

import copy
import warnings

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Opium, Polyadic
from spintropy.kernel.overloads.polyadic.inflate import inflate
from spintropy.kernel.utilities.v2fplanck import _grumble, v2fplanck

SYMMETRY = 'the diffusion tensor field must be symmetric at every voxel.'
SEMIDEFINITE = 'the diffusion tensor field must be positive semidefinite at every voxel.'
COLUMN = "parameters\\['dxx'\\] must be a non-negative real column vector."

# `flow_test_1a` / `diffusion_test_1`
NPTS_1D = 100
BASE_1D = {'npts': NPTS_1D, 'dims': 0.02, 'deriv': ['period', 7]}

# `diffusion_test_2c`, which sits on the semidefiniteness boundary
NPTS_2D = [108, 90]
BASE_2D = {'npts': NPTS_2D, 'dims': [0.02, 0.02], 'deriv': ['period', 7]}

# `flow_test_3`, on the smallest grid the minimum-grid rule allows
NPTS_3D = [10, 10, 10]
BASE_3D = {'npts': NPTS_3D, 'dims': [0.02, 0.02, 0.02], 'deriv': ['period', 7]}


def _check(base, **fields):
    """`_grumble` on a fresh dict: it normalises `npts` and `dims` in place."""

    return _grumble({**base, **fields})


def _iso_2d(value=5e-5, off=5e-5):
    one = np.ones(NPTS_2D)
    return {'dxx': value * one, 'dxy': off * one, 'dyx': off * one, 'dyy': value * one}


def _iso_3d(value=8e-6):
    one = np.ones(NPTS_3D)
    zero = np.zeros(NPTS_3D)
    return {
        'dxx': value * one,
        'dxy': zero,
        'dxz': zero,
        'dyx': zero,
        'dyy': value * one,
        'dyz': zero,
        'dzx': zero,
        'dzy': zero,
        'dzz': value * one,
    }


# ----------------------------------------------------------------- 1-D dxx --


def test_one_dimensional_dxx_column_is_accepted():
    """`flow_test_1a` spells the field `5e-5*np.ones((npts, 1))`, i.e. Nx1."""

    assert _check(BASE_1D, dxx=5e-5 * np.ones((NPTS_1D, 1))) is None


def test_one_dimensional_dxx_flat_is_accepted():
    """Shape `(n,)` is the Python spelling of a MATLAB 1-D field."""

    assert _check(BASE_1D, dxx=5e-5 * np.ones(NPTS_1D)) is None


def test_one_dimensional_dxx_row_is_rejected():
    """`iscolumn` is what upstream is defending: a 1xN field is not a column."""

    with pytest.raises(ValueError, match=COLUMN):
        _check(BASE_1D, dxx=5e-5 * np.ones((1, NPTS_1D)))


def test_one_dimensional_dxx_negative_is_rejected():
    """`any(parameters.dxx<0)`. The diagonal keeps its sign check; only off-diagonals lost theirs."""

    with pytest.raises(ValueError, match=COLUMN):
        _check(BASE_1D, dxx=-5e-5 * np.ones((NPTS_1D, 1)))


def test_one_dimensional_dxx_nonfinite_is_rejected():
    """`any(~isfinite(parameters.dxx))`."""

    with pytest.raises(ValueError, match=COLUMN):
        _check(BASE_1D, dxx=np.full((NPTS_1D, 1), np.nan))


def test_one_dimensional_dxx_complex_is_rejected():
    """`~isreal(parameters.dxx)`."""

    with pytest.raises(ValueError, match=COLUMN):
        _check(BASE_1D, dxx=(5e-5 + 0j) * np.ones((NPTS_1D, 1)))


def test_one_dimensional_dxx_clause_applies_without_a_velocity_field():
    """The 1-D `dxx` clause runs whether or not `u` is present.

    Nested inside `if isfield(parameters,'u')`, the check would let a bad `dxx`
    on its own straight through. Both parameter sets are driven here, with and
    without `u`, and both must be refused.
    """

    bad = -5e-5 * np.ones((NPTS_1D, 1))
    with pytest.raises(ValueError, match=COLUMN):
        _check(BASE_1D, dxx=bad)
    with pytest.raises(ValueError, match=COLUMN):
        _check(BASE_1D, dxx=bad, u=0.3 * np.ones((NPTS_1D, 1)))


# ------------------------------------------------------------- 2-D tensors --


def test_two_dimensional_isotropic_field_is_accepted():
    """`diffusion_test_2c` verbatim: an exactly rank-one field, on the semidefiniteness edge."""

    assert _check(BASE_2D, **_iso_2d()) is None


def test_two_dimensional_boundary_field_sits_exactly_on_the_edge():
    """`diffusion_test_2c` is exactly rank one, asserted rather than asserted about.

    `d_off=(dxy+dyx)/2` reproduces `5e-5` bit for bit, so the per-voxel tensor is
    `[[5e-5,5e-5],[5e-5,5e-5]]` and its smallest eigenvalue is exactly `0.0` at
    every one of the 9720 voxels. A principal-minor gate and the spectral gate
    both let it through, and this asserts the quantity each one looks at:

    - the leading 2x2 minor is exactly `0.0` against a bare `<0`, so it passes
      by a margin of nothing;
    - the smallest eigenvalue is exactly `0.0` against a threshold of
      `-20*eps*1e-4`, so it passes with room.

    This test goes red if anyone reassociates the assembly of the tensor.
    """

    field = _iso_2d()
    d_off = (field['dxy'] + field['dyx']) / 2

    minor = field['dxx'] * field['dyy'] - d_off**2
    assert minor.min() == 0.0
    assert minor.max() == 0.0

    d_ten = np.empty((d_off.size, 2, 2))
    d_ten[:, 0, 0] = field['dxx'].ravel(order='F')
    d_ten[:, 0, 1] = d_off.ravel(order='F')
    d_ten[:, 1, 0] = d_off.ravel(order='F')
    d_ten[:, 1, 1] = field['dyy'].ravel(order='F')
    d_eig = np.linalg.eigvalsh(d_ten)
    assert np.all(d_eig.min(axis=-1) == 0.0)
    assert np.all(d_eig.max(axis=-1) == 1e-4)
    assert not np.any(d_eig.min(axis=-1) < -20 * np.finfo(float).eps * np.abs(d_eig).max(axis=-1))


def test_two_dimensional_rank_deficient_field_whose_minor_rounds_negative_is_accepted():
    """The one verdict the spectral gate changes, and the reason upstream uses it.

    A rank-one field written `dxx=L*cos(t)**2`, `dyy=L*sin(t)**2`,
    `d_off=L*cos(t)*sin(t)` is positive semidefinite by construction at every
    voxel, but `dxx*dyy-d_off**2` is a difference of two nearly equal products
    and rounds to a small negative. A principal-minor gate's bare `<0` rejects
    it; the spectral gate's `-20*eps*max|eig|` threshold accepts it.

    The minor is asserted negative first, so this cannot pass vacuously on a
    draw that happens to round the other way.
    """

    theta = np.random.default_rng(0).uniform(0.0, np.pi, NPTS_2D)
    scale = 1e-4
    dxx = scale * np.cos(theta) ** 2
    dyy = scale * np.sin(theta) ** 2
    d_off = scale * np.cos(theta) * np.sin(theta)

    assert np.min(dxx * dyy - d_off**2) < 0

    assert _check(BASE_2D, dxx=dxx, dxy=d_off, dyx=d_off, dyy=dyy) is None


def test_two_dimensional_asymmetric_field_is_rejected():
    """`max(abs(dxy(:)-dyx(:)))>1e-10*max(sym_scl,eps())`."""

    field = _iso_2d()
    field['dyx'] = 1e-5 * np.ones(NPTS_2D)
    with pytest.raises(ValueError, match=SYMMETRY):
        _check(BASE_2D, **field)


def test_two_dimensional_asymmetry_at_a_single_voxel_is_rejected():
    """The test is per-voxel, not a field average: one bad voxel out of 9720 is enough."""

    field = _iso_2d()
    field['dyx'] = field['dyx'].copy()
    field['dyx'][17, 42] = 4e-5
    with pytest.raises(ValueError, match=SYMMETRY):
        _check(BASE_2D, **field)


def test_two_dimensional_negative_diagonal_is_rejected():
    """The first leading principal minor, and the sign of the smallest eigenvalue.

    With `dxy=dyx=0` the tensor is diagonal, so its eigenvalues are `dxx` and
    `dyy` and a negative `dxx` is a negative eigenvalue outright.
    """

    field = _iso_2d(off=0.0)
    field['dxx'] = -5e-5 * np.ones(NPTS_2D)
    with pytest.raises(ValueError, match=SEMIDEFINITE):
        _check(BASE_2D, **field)


def test_two_dimensional_indefinite_field_is_rejected():
    """Both diagonals positive, both off-diagonals larger: eigenvalues `1e-5 +/- 1e-4`."""

    field = _iso_2d(value=1e-5, off=1e-4)
    with pytest.raises(ValueError, match=SEMIDEFINITE):
        _check(BASE_2D, **field)


def test_two_dimensional_negative_off_diagonals_are_accepted():
    """The off-diagonal loop has no `any(d(:)<0)`, and must not gain one.

    A symmetric field with negative off-diagonals and a positive minor is a
    legitimate diffusion tensor, and rejecting it would be a defect.
    """

    assert _check(BASE_2D, **_iso_2d(value=5e-5, off=-1e-5)) is None


# ------------------------------------------------------------- 3-D tensors --


def test_three_dimensional_isotropic_field_is_accepted():
    """`flow_test_3`'s tensor field, on the smallest grid the minimum-grid rule allows."""

    assert _check(BASE_3D, **_iso_3d()) is None


def test_three_dimensional_asymmetric_field_is_rejected():
    """`sym_gap` is taken over all six off-diagonals; `dxy` against `dyx` is one of them."""

    field = _iso_3d()
    field['dxy'] = 1e-6 * np.ones(NPTS_3D)
    with pytest.raises(ValueError, match=SYMMETRY):
        _check(BASE_3D, **field)


@pytest.mark.parametrize('pair', [('dxz', 'dzx'), ('dyz', 'dzy')])
def test_three_dimensional_symmetry_covers_every_off_diagonal_pair(pair):
    """The 3-D clause has three pairs where the 2-D one has a single pair."""

    field = _iso_3d()
    field[pair[0]] = 1e-6 * np.ones(NPTS_3D)
    with pytest.raises(ValueError, match=SYMMETRY):
        _check(BASE_3D, **field)


@pytest.mark.parametrize('component', ['dxx', 'dyy', 'dzz'])
def test_three_dimensional_negative_diagonal_is_rejected(component):
    """One negative diagonal of an otherwise diagonal tensor is one negative eigenvalue."""

    field = _iso_3d()
    field[component] = -8e-6 * np.ones(NPTS_3D)
    with pytest.raises(ValueError, match=SEMIDEFINITE):
        _check(BASE_3D, **field)


def test_three_dimensional_indefinite_two_by_two_minor_is_rejected():
    """The diagonals stay positive and the XY block does not: eigenvalues `8e-6 +/- 1e-3`."""

    field = _iso_3d()
    field['dxy'] = 1e-3 * np.ones(NPTS_3D)
    field['dyx'] = 1e-3 * np.ones(NPTS_3D)
    with pytest.raises(ValueError, match=SEMIDEFINITE):
        _check(BASE_3D, **field)


def test_three_dimensional_negative_determinant_is_rejected():
    """The case no 2x2 block can catch on its own.

    All three diagonals are positive and all three 2x2 leading minors are
    positive; only the full 3x3 determinant is negative, which under the
    spectral gate means exactly one negative eigenvalue.
    """

    one = np.ones(NPTS_3D)
    a = 6e-6
    field = {
        'dxx': 8e-6 * one,
        'dyy': 8e-6 * one,
        'dzz': 8e-6 * one,
        'dxy': a * one,
        'dyx': a * one,
        'dxz': -a * one,
        'dzx': -a * one,
        'dyz': a * one,
        'dzy': a * one,
    }
    M = np.array([[8e-6, a, -a], [a, 8e-6, a], [-a, a, 8e-6]])
    assert M[0, 0] > 0 and np.linalg.det(M[:2, :2]) > 0
    assert np.linalg.det(M) < 0

    with pytest.raises(ValueError, match=SEMIDEFINITE):
        _check(BASE_3D, **field)


# ------------------------------------------------- the uniform-flow branch --

SPIN_SYSTEM = {
    'tols': {'liouv_zero': 1e-10, 'small_matrix': 200, 'dense_matrix': 0.15},
    'bas': {'basis': np.zeros((3, 1))},
    'sys': {'output': 'hush'},
}
FLOW_GRID = {'npts': 10, 'dims': 1.0, 'deriv': ['period', 3]}
FLOW_SPEED = 0.2


@pytest.fixture(scope='module')
def uniform_flow_reference():
    """The generator for an explicit, spatially constant `u` field of shape (10, 1)."""

    return v2fplanck(SPIN_SYSTEM, {**FLOW_GRID, 'u': FLOW_SPEED * np.ones((10, 1))})


@pytest.mark.parametrize(
    'scalar',
    [
        pytest.param(FLOW_SPEED, id='python-float'),
        pytest.param(np.float64(FLOW_SPEED), id='numpy-float64'),
        pytest.param(np.asarray(FLOW_SPEED), id='zero-d-array'),
        pytest.param(np.array([FLOW_SPEED]), id='one-element-1d'),
        pytest.param(np.array([[FLOW_SPEED]]), id='one-by-one-2d'),
    ],
)
def test_every_scalar_spelling_means_uniform_flow(scalar, uniform_flow_reference):
    """MATLAB `isscalar` is `numel(x)==1`, so all five spellings are one input.

    `np.isscalar` is a class test and answers `False` for the last three, which
    would send them down the non-uniform branch and raise
    `matmul: dimension mismatch` instead of scaling the generator. `.item()` is
    required for the same reason: a one-element array multiplied into a sparse
    operator does not scale it.
    """

    F = v2fplanck(SPIN_SYSTEM, {**FLOW_GRID, 'u': scalar})
    assert abs(F - uniform_flow_reference).nnz == 0


def test_non_uniform_flow_still_takes_the_other_branch():
    """The control: a genuine per-voxel field must not be read as a scalar."""

    u = np.linspace(0.0, 1.0, 10).reshape(10, 1)
    F = v2fplanck(SPIN_SYSTEM, {**FLOW_GRID, 'u': u})
    reference = v2fplanck(SPIN_SYSTEM, {**FLOW_GRID, 'u': FLOW_SPEED * np.ones((10, 1))})
    assert abs(F - reference).nnz > 0


# ------------------------------------------------------------ the per-field loop --
#
# `for n={'dxx','dxy','dyx','dyy'} ... any(~isfinite(d(:)))` runs ahead of the spectral gate, and np.linalg.eigvalsh
# does not propagate NaN reliably: a page with NaN on the DIAGONAL returns a fabricated finite spectrum, so without
# the loop a NaN voxel would be refused by the semidefiniteness message instead of by the field's own


def test_a_nan_voxel_is_refused_by_its_own_fields_message():
    """The `.m` catches it at the per-field loop, well before the spectrum."""

    fields = _iso_2d()
    fields['dxx'] = fields['dxx'].copy()
    fields['dxx'][3, 4] = np.nan

    with pytest.raises(ValueError, match=r"parameters\['dxx'\] must be a real array of dimension"):
        _check(BASE_2D, **fields)


def test_eigvalsh_fabricates_a_finite_spectrum_for_a_nan_on_the_diagonal():
    """Why the loop above is load-bearing rather than cosmetic.

    This is a property of the LAPACK call, not of `v2fplanck`, and it is asserted
    here so that a future numpy that changed it would say so.
    """

    page = np.array([[np.nan, 5e-5], [5e-5, 5e-5]])
    spectrum = np.linalg.eigvalsh(page)
    assert np.all(np.isfinite(spectrum))
    assert np.min(spectrum) < 0.0

    # The off-diagonal position does propagate, so without the loop the message would depend on where in the
    # tensor the NaN landed
    off_diagonal = np.array([[5e-5, np.nan], [np.nan, 5e-5]])
    assert np.all(np.isnan(np.linalg.eigvalsh(off_diagonal)))


def test_an_infinite_voxel_is_refused():
    fields = _iso_2d()
    fields['dyy'] = fields['dyy'].copy()
    fields['dyy'][0, 0] = np.inf

    with pytest.raises(ValueError, match=r"parameters\['dyy'\] must be a real array of dimension"):
        _check(BASE_2D, **fields)


def test_a_misshaped_tensor_component_is_refused_by_the_loop():
    """`any(size(d)~=parameters.npts)`, refused with the field's own message rather than a broadcast error."""

    fields = _iso_2d()
    fields['dxy'] = np.ones((50, 40)) * 5e-5
    fields['dyx'] = np.ones((50, 40)) * 5e-5

    with pytest.raises(ValueError, match=r"parameters\['dxy'\] must be a real array of dimension"):
        _check(BASE_2D, **fields)


def test_a_complex_tensor_component_is_refused():
    """`~isreal(d)` is a type test, so a zero imaginary part does not save it."""

    fields = _iso_2d()
    fields['dxx'] = fields['dxx'].astype(complex)

    with pytest.raises(ValueError, match=r"parameters\['dxx'\] must be a real array of dimension"):
        _check(BASE_2D, **fields)


def test_a_nan_voxel_in_three_dimensions_is_refused_too():
    fields = _iso_3d()
    fields['dzz'] = fields['dzz'].copy()
    fields['dzz'][1, 2, 3] = np.nan

    with pytest.raises(ValueError, match=r"parameters\['dzz'\] must be a real array of dimension"):
        _check(BASE_3D, **fields)


def test_a_well_formed_field_still_passes_the_loop():
    """The control: the loop must not reject what the corpus actually runs."""

    assert _check(BASE_2D, **_iso_2d()) is None
    assert _check(BASE_3D, **_iso_3d()) is None


# ------------------------------------------------------- velocity fields --

VELOCITY_MESSAGE = 'must be a finite real double-precision scalar or array of dimension'


@pytest.mark.parametrize(
    'bad',
    [
        pytest.param(np.full(NPTS_1D, np.nan), id='nan'),
        pytest.param(np.ones(NPTS_1D, dtype=int), id='integer-array'),
        pytest.param(np.ones(NPTS_1D, dtype=complex), id='complex'),
        pytest.param(np.ones((1, NPTS_1D)), id='row'),
        pytest.param(np.ones((NPTS_1D - 1, 1)), id='wrong-length'),
        pytest.param(True, id='bool'),
    ],
)
def test_one_dimensional_velocity_is_refused(bad):
    """The `u` clause of the one-dimensional branch refuses what it names."""

    with pytest.raises(ValueError, match=r"parameters\['u'\]"):
        _check(BASE_1D, u=bad)


def test_one_dimensional_velocity_length_message():
    """A column of the wrong length gets the element-count message."""

    with pytest.raises(ValueError, match='must be equal to'):
        _check(BASE_1D, u=np.ones((NPTS_1D - 1, 1)))


@pytest.mark.parametrize('good', [0.3, np.ones((NPTS_1D, 1)), np.ones(NPTS_1D), np.float64(2.0)])
def test_one_dimensional_velocity_that_worked_still_passes(good):
    _check(BASE_1D, u=good)


@pytest.mark.parametrize('name', ['u', 'v'])
@pytest.mark.parametrize(
    'bad',
    [
        pytest.param(np.ones(NPTS_2D, dtype=int), id='integer-array'),
        pytest.param(np.ones(NPTS_2D, dtype=complex), id='complex'),
        pytest.param(np.full(NPTS_2D, np.inf), id='inf'),
        pytest.param(np.ones((5, 5)), id='misshaped'),
        pytest.param(True, id='bool'),
    ],
)
def test_two_dimensional_velocity_is_refused(name, bad):
    with pytest.raises(ValueError, match=rf"parameters\['{name}'\] {VELOCITY_MESSAGE}"):
        _check(BASE_2D, **{name: bad})


@pytest.mark.parametrize('name', ['u', 'v', 'w'])
@pytest.mark.parametrize(
    'bad',
    [
        pytest.param(np.ones(NPTS_3D, dtype=int), id='integer-array'),
        pytest.param(np.ones(NPTS_3D, dtype=complex), id='complex'),
        pytest.param(np.full(NPTS_3D, np.nan), id='nan'),
        pytest.param(np.ones((5, 5, 5)), id='misshaped'),
    ],
)
def test_three_dimensional_velocity_is_refused(name, bad):
    with pytest.raises(ValueError, match=rf"parameters\['{name}'\] {VELOCITY_MESSAGE}"):
        _check(BASE_3D, **{name: bad})


@pytest.mark.parametrize(
    'base, grid',
    [(BASE_2D, NPTS_2D), (BASE_3D, NPTS_3D)],
)
def test_multi_dimensional_velocity_that_worked_still_passes(base, grid):
    _check(base, u=np.zeros(grid), v=0.5)


def test_a_list_of_whole_numbers_is_the_array_of_doubles_a_caller_wrote():
    """MATLAB's literal arrays are double, so a list of ints passes where an integer-class array is refused."""
    assert _check(BASE_1D, dxx=5e-5 * np.ones(NPTS_1D), u=[0] * NPTS_1D) is None
    whole = np.zeros(NPTS_2D, dtype=int).tolist()
    assert _check(BASE_2D, **_iso_2d(), u=whole, v=whole) is None
    with pytest.raises(ValueError, match="parameters\\['u'\\]"):
        _check(BASE_1D, dxx=5e-5 * np.ones(NPTS_1D), u=np.zeros(NPTS_1D, dtype=int))


# ------------------------------------- npts is checked as it was passed --

NPTS_MESSAGE = "parameters\\['npts'\\] must be a 1, 2 or 3-element row vector of positive integers."


@pytest.mark.parametrize(
    'bad',
    [
        pytest.param([64.5], id='one-fractional'),
        pytest.param(64.5, id='scalar-fractional'),
        pytest.param([10.5, 10], id='first-of-two'),
        pytest.param([10, 10, 10.5], id='last-of-three'),
        pytest.param(np.array([10.0, 10.0 + 1e-3j]), id='complex'),
        pytest.param(np.array([True]), id='boolean'),
        pytest.param([np.nan], id='nan'),
    ],
)
def test_a_non_integer_grid_size_is_refused_instead_of_truncated(bad):
    """A grid size of [64.5] is refused, not cast to [64] before the check to build a 64-point generator."""

    with pytest.raises(ValueError, match=NPTS_MESSAGE):
        _check(BASE_1D, npts=bad)


def test_a_refused_grid_size_leaves_the_callers_dict_as_it_was():
    parameters = {**BASE_1D, 'npts': [64.5]}
    with pytest.raises(ValueError, match=NPTS_MESSAGE):
        _grumble(parameters)
    assert parameters['npts'] == [64.5]


@pytest.mark.parametrize('good', [64, [64], 64.0, [64.0], np.array([64]), np.array([64.0], dtype=complex)])
def test_a_whole_grid_size_in_any_spelling_still_passes_and_becomes_an_integer_array(good):
    parameters = {**BASE_1D, 'npts': good, 'dxx': 5e-5 * np.ones(64)}
    _grumble(parameters)
    assert parameters['npts'].dtype.kind == 'i'
    assert parameters['npts'].tolist() == [64]


def test_a_whole_float_grid_gives_the_generator_of_the_integer_grid():
    as_integer = v2fplanck(SPIN_SYSTEM, {**FLOW_GRID})
    as_float = v2fplanck(SPIN_SYSTEM, {**FLOW_GRID, 'npts': 10.0})
    assert abs(as_integer - as_float).nnz == 0


def test_a_fractional_grid_size_is_refused_by_the_function_itself():
    with pytest.raises(ValueError, match=NPTS_MESSAGE):
        v2fplanck(SPIN_SYSTEM, {**FLOW_GRID, 'npts': 10.5})


@pytest.mark.parametrize(
    'bad',
    [
        pytest.param(True, id='boolean-scalar'),
        pytest.param([True], id='boolean-list'),
        pytest.param('10', id='string'),
        pytest.param(np.inf, id='infinite'),
        pytest.param(10.0 + 1e-3j, id='complex-scalar'),
        pytest.param(np.array([10.0 + 1e-300j]), id='tiny-imaginary'),
    ],
)
def test_what_a_cast_would_have_made_into_a_grid_is_refused_by_the_function(bad):
    """MATLAB's isnumeric, isreal and mod refuse each of these; int() or a dtype=int cast would pass most of them."""

    with pytest.raises(ValueError, match=NPTS_MESSAGE):
        v2fplanck(SPIN_SYSTEM, {**FLOW_GRID, 'npts': bad})


@pytest.mark.parametrize('spelling', [10, [10], 10.0, np.array([10.0]), np.array([10.0], dtype=complex)])
def test_the_caller_reads_an_integer_array_back_from_a_passing_call(spelling):
    """Callers read npts from their own dict after the call and hand it on as a grid; only the check writes it."""

    parameters = {**FLOW_GRID, 'npts': spelling}
    v2fplanck(SPIN_SYSTEM, parameters)
    assert parameters['npts'].dtype.kind == 'i'
    assert parameters['npts'].tolist() == [10]


def test_a_zero_imaginary_part_reaches_no_cast_that_would_discard_one():
    """The check takes the real part before its cast, so numpy has nothing to warn about."""

    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*[Cc]asting complex.*')
        v2fplanck(SPIN_SYSTEM, {**FLOW_GRID, 'npts': np.array([10.0], dtype=complex)})


# ------------------------------------------------------- the polyadic lift --


def _flow_system(enable):
    """A three-state spin system with the given sys.enable list."""

    return {
        'tols': {'liouv_zero': 1e-10, 'small_matrix': 200, 'dense_matrix': 0.15},
        'bas': {'basis': np.zeros((3, 1))},
        'sys': {'output': 'hush', 'enable': list(enable)},
    }


def _flow_grid():
    """A fresh two-dimensional grid with uniform flow along both axes."""

    return {'npts': [10, 12], 'dims': [1.0, 1.2], 'deriv': ['period', 3], 'u': 0.2, 'v': 0.1}


def test_polyadic_enabled_lifts_a_polyadic_generator_into_spin_space():
    """With 'polyadic' enabled the generator is a Polyadic that inflates to the sparse one."""

    polyadic_generator = v2fplanck(_flow_system(['polyadic']), _flow_grid())
    sparse_generator = v2fplanck(_flow_system([]), _flow_grid())
    assert isinstance(polyadic_generator, Polyadic)
    assert sps.issparse(sparse_generator)
    assert polyadic_generator.shape == sparse_generator.shape == (360, 360)
    difference = inflate(polyadic_generator).toarray() - sparse_generator.toarray()
    assert np.max(np.abs(difference)) == 0.0


def test_the_spin_identity_closes_every_term_of_the_polyadic_generator():
    """kron(F, opium(spn_dim,1)) appends the three-state identity to each of the two flow terms.

    The polyadic kron simplifies its result, which merges adjacent identities:
    the u*Fx term keeps [I_y, D_x, I_spin], and in the v*Fy term the x identity,
    which carries the flow coefficient, and the spin identity become one Opium
    of dimension 10*3.
    """

    polyadic_generator = v2fplanck(_flow_system(['polyadic']), _flow_grid())
    assert not polyadic_generator.prefix and not polyadic_generator.suffix
    assert len(polyadic_generator.cores) == 2
    x_term, y_term = polyadic_generator.cores
    assert [isinstance(core, Opium) for core in x_term] == [True, False, True]
    assert (x_term[0].dim, x_term[2].dim, x_term[2].coeff) == (12, 3, 1)
    assert [isinstance(core, Opium) for core in y_term] == [False, True]
    assert (y_term[1].dim, y_term[1].coeff) == (10 * 3, -0.1j)


def test_a_one_dimensional_sample_stays_sparse_with_polyadic_enabled():
    """In one dimension the flow generator is a plain matrix, so the lift is the sparse Kronecker product."""

    grid = {'npts': 10, 'dims': 1.0, 'deriv': ['period', 3], 'u': 0.2}
    polyadic_generator = v2fplanck(_flow_system(['polyadic']), dict(grid))
    sparse_generator = v2fplanck(_flow_system([]), dict(grid))
    assert sps.issparse(polyadic_generator)
    assert abs(polyadic_generator - sparse_generator).nnz == 0


def _diffusion_cases():
    """Two- and three-dimensional samples whose generators need polyadic products, sums and affixes."""

    grid_2d = [10, 12]
    grid_3d = [10, 11, 12]
    ramp_2d = np.arange(1, 121, dtype=float).reshape(grid_2d, order='F') / 120
    ramp_3d = np.arange(1, 1321, dtype=float).reshape(grid_3d, order='F') / 1320
    tensor_3d = {
        name: (0.02 if name[1] == name[2] else 0.001) * np.ones(grid_3d)
        for name in ['dxx', 'dxy', 'dxz', 'dyx', 'dyy', 'dyz', 'dzx', 'dzy', 'dzz']
    }
    base_2d = {'npts': grid_2d, 'dims': [1.0, 1.2]}
    base_3d = {'npts': grid_3d, 'dims': [1.0, 1.1, 1.2]}
    return [
        pytest.param({**base_2d, 'deriv': ['period', 3], 'u': 0.2, 'v': 0.1, 'diff': 0.01}, id='2d-isotropic'),
        pytest.param(
            {**base_2d, 'deriv': ['period', 5], 'diff': np.array([[0.02, 0.005, 0], [0.005, 0.01, 0], [0, 0, 0.03]])},
            id='2d-anisotropic',
        ),
        pytest.param(
            {**base_2d, 'deriv': ['fourier'], 'u': ramp_2d, 'v': ramp_2d.T.reshape(grid_2d)}, id='2d-voxel-flow'
        ),
        pytest.param(
            {
                **base_2d,
                'deriv': ['period', 3],
                'u': 0.3,
                'dxx': 0.01 + 0.01 * ramp_2d,
                'dxy': 0.001 * np.ones(grid_2d),
                'dyx': 0.001 * np.ones(grid_2d),
                'dyy': 0.02 * np.ones(grid_2d),
            },
            id='2d-tensor-field',
        ),
        pytest.param(
            {**base_3d, 'deriv': ['period', 3], 'u': 0.1, 'v': 0.2, 'w': 0.3, 'diff': 0.01}, id='3d-isotropic'
        ),
        pytest.param(
            {
                **base_3d,
                'deriv': ['fourier'],
                'diff': np.array([[0.02, 0.005, 0.001], [0.005, 0.01, 0.002], [0.001, 0.002, 0.03]]),
            },
            id='3d-anisotropic',
        ),
        pytest.param({**base_3d, 'deriv': ['period', 3], 'w': ramp_3d, **tensor_3d}, id='3d-tensor-field'),
    ]


@pytest.mark.parametrize('grid', _diffusion_cases())
def test_a_polyadic_diffusion_generator_inflates_to_the_sparse_one(grid):
    """Polyadic products, sums and affixes give the operator that sparse arithmetic gives, to rounding.

    The two arms share only the derivative matrices: one combines Polyadic
    objects through mtimes, plus and the affixed kron, the other multiplies
    sparse matrices. With clean-up disabled, so that rounding each core is not
    rounding the product, the two must agree to a few units in the last place.
    """

    def without_clean_up(enable):
        system = _flow_system(enable)
        system['sys']['disable'] = ['clean-up']
        return system

    # Build the same sample in both arms
    polyadic_generator = v2fplanck(without_clean_up(['polyadic']), copy.deepcopy(grid))
    sparse_generator = v2fplanck(without_clean_up([]), copy.deepcopy(grid))
    assert isinstance(polyadic_generator, Polyadic)
    assert sps.issparse(sparse_generator)

    # Fourier derivatives are applied by FFT under 'polyadic': the generator acts, and has no matrix to open
    if grid['deriv'][0] == 'fourier':
        with pytest.raises(ValueError, match='function handle cores cannot be materialised'):
            inflate(polyadic_generator)
        states = _complex_states(sparse_generator.shape[0])
        reference = sparse_generator @ states
        difference = polyadic_generator @ states - reference
        assert np.max(np.abs(difference)) <= 1e-11 * np.max(np.abs(reference))
        return

    # The inflated polyadic is the sparse generator to rounding
    reference = sparse_generator.toarray()
    difference = inflate(polyadic_generator).toarray() - reference
    assert np.max(np.abs(difference)) <= 1e-13 * np.max(np.abs(reference))


def _flow_system_without_clean_up(enable):
    """The three-state system with clean-up off, so that rounding each core is not rounding their product."""

    system = _flow_system(enable)
    system['sys']['disable'] = ['clean-up']
    return system


def _complex_states(dimension):
    """Two complex columns with no symmetry."""

    ramp = np.arange(1, 2 * dimension + 1)
    return (np.sin(ramp) + 1j * np.cos(ramp)).reshape(dimension, 2, order='F')


def _fourier_cases():
    """Samples in one to three dimensions whose Fourier generators compose flow with every kind of diffusion."""

    cases = []
    for npts in ([11], [10, 11], [10, 11, 12]):
        ndim = len(npts)
        nvoxels = int(np.prod(npts))
        grid_shape = tuple(npts) if ndim > 1 else (npts[0], 1)
        base = {'npts': list(npts), 'dims': [float(n + 1) for n in range(ndim)], 'deriv': ['fourier']}
        flow = (0.02 + 0.01 * np.sin(np.arange(1, nvoxels + 1))).reshape(grid_shape, order='F')
        coefficient = (0.01 + 0.001 * np.cos(np.arange(1, nvoxels + 1))).reshape(grid_shape, order='F')

        # Variable flow with a uniform diffusion tensor that couples every pair of axes
        tensor = 0.1 * np.eye(ndim) + 0.01 * np.ones((ndim, ndim))
        uniform = {**base, 'u': flow, 'diff': float(tensor[0, 0]) if ndim == 1 else tensor}
        cases.append(pytest.param(uniform, id=f'{ndim}d-flow-and-tensor'))

        # Variable flow with a diffusion coefficient that varies from voxel to voxel
        field = {**base, 'u': flow, 'dxx': coefficient}
        if ndim > 1:
            field.update(dxy=np.zeros(grid_shape), dyx=np.zeros(grid_shape), dyy=coefficient)
        if ndim > 2:
            field.update(
                dxz=np.zeros(grid_shape),
                dyz=np.zeros(grid_shape),
                dzx=np.zeros(grid_shape),
                dzy=np.zeros(grid_shape),
                dzz=coefficient,
            )
        cases.append(pytest.param(field, id=f'{ndim}d-flow-and-tensor-field'))
    return cases


@pytest.mark.parametrize('grid', _fourier_cases())
def test_a_fourier_polyadic_generator_acts_as_the_sparse_one(grid):
    """With 'polyadic' enabled the Fourier generator is applied by FFT, and acts as the sparse generator does.

    Action and adjoint action on complex columns, in one, two and three
    dimensions: variable-coefficient flow composed with a uniform anisotropic
    diffusion tensor, and with a diffusion coefficient that varies by voxel.
    """

    polyadic_generator = v2fplanck(_flow_system_without_clean_up(['polyadic']), copy.deepcopy(grid))
    sparse_generator = v2fplanck(_flow_system_without_clean_up([]), copy.deepcopy(grid))
    assert isinstance(polyadic_generator, Polyadic)
    assert sps.issparse(sparse_generator)
    assert polyadic_generator.shape == sparse_generator.shape
    with pytest.raises(ValueError, match='function handle cores cannot be materialised'):
        inflate(polyadic_generator)

    states = _complex_states(sparse_generator.shape[0])
    reference = sparse_generator @ states
    tolerance = 1e-10 * np.max(np.abs(reference))
    np.testing.assert_allclose(polyadic_generator @ states, reference, rtol=0, atol=tolerance)
    adjoint_reference = sparse_generator.conj().T @ states
    np.testing.assert_allclose(
        polyadic_generator.conj().T @ states, adjoint_reference, rtol=0, atol=1e-10 * np.max(np.abs(adjoint_reference))
    )


def test_a_finite_difference_polyadic_generator_keeps_numeric_cores():
    """Finite differences are unchanged by the FFT route: the polyadic generator still inflates."""

    grid = {'npts': [10, 12], 'dims': [1.0, 1.2], 'deriv': ['period', 5], 'u': 0.2, 'v': 0.1, 'diff': 0.01}
    polyadic_generator = v2fplanck(_flow_system_without_clean_up(['polyadic']), copy.deepcopy(grid))
    sparse_generator = v2fplanck(_flow_system_without_clean_up([]), copy.deepcopy(grid))
    assert isinstance(polyadic_generator, Polyadic)
    reference = sparse_generator.toarray()
    assert np.max(np.abs(inflate(polyadic_generator).toarray() - reference)) <= 1e-13 * np.max(np.abs(reference))
