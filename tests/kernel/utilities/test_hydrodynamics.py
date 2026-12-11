"""Tests for kernel/utilities/hydrodynamics.py.

Target: src/spintropy/kernel/utilities/hydrodynamics.py

`hydrodynamics` builds its derivative operators as polyadics,
`-1j*polyadic({{opium(...),D}})`, and inflates them only when 'polyadic' is
absent from `spin_system['sys']['enable']`. The tests below pin both arms of
that switch, the direct product order Z(x)Y(x)X that the header promises, and
that the inflated operators are, entry for entry, the Kronecker products the
header describes.

In one dimension the polyadic has a single core, and multiplying it by `-1j`
simplifies it back into that core, so a one-dimensional finite-difference
operator is a plain sparse matrix whether or not 'polyadic' is enabled, and
inflation leaves a plain matrix as it is. A one-dimensional Fourier operator
is the full matrix with 'polyadic' off.

With 'polyadic' on, a Fourier derivative is never a matrix: it is applied by
FFT, in one, two and three dimensions, and the operator can act and cannot be
inflated. The finite-difference polyadics keep their numeric cores.

The order is checked against an identity that does not depend on the port:
Fourier differentiation is exact for a band-limited periodic function, so
`1j*Fx` applied to the column-wise vectorisation of a sampled
`sin(2*pi*x/Lx)` returns its analytic derivative along x and nothing along
the other two axes.

The last section pins the input checks where they follow the `.m`'s
`grumble`: a 1-by-n row is a row, any numeric whole stencil is a stencil, a
logical is not numeric, and a complex extent gets the extent message.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

import spintropy.kernel.utilities.hydrodynamics as hydrodynamics_module
from spintropy import Opium, Polyadic, fdmat, fourdif, hydrodynamics
from spintropy.kernel.overloads.polyadic.inflate import inflate

POLYADIC_SYSTEM: dict = {'sys': {'enable': ['polyadic']}}
SPARSE_SYSTEM: dict = {'sys': {'enable': []}}

# Unequal extents and point counts, so that a swapped axis changes the answer
DIMS_3D = [0.3, 0.5, 0.7]
NPTS_3D = [12, 10, 11]

# Two and three dimensions, where the operators are genuine polyadics
MULTI_GRIDS = [
    pytest.param([0.4, 0.6], [12, 10], id='2d'),
    pytest.param(DIMS_3D, NPTS_3D, id='3d'),
]

# Both arms of the polyadic switch
SYSTEMS = [pytest.param(POLYADIC_SYSTEM, id='polyadic'), pytest.param(SPARSE_SYSTEM, id='sparse')]

DIMS_MESSAGE = r"parameters\['dims'\] must be a 1, 2, or 3-element list of positive real numbers\."
NPTS_MESSAGE = r"parameters\['npts'\] must be a 1, 2, or 3-element row vector of real integers\."
STENCIL_MESSAGE = r"stencil size in the second element of parameters\['deriv'\] must be a positive integer\."


def _parameters(dims, npts, deriv):
    """A fresh parameters dictionary for one call."""

    return {'dims': dims, 'npts': npts, 'deriv': list(deriv)}


def _fd_derivative(npts, stencil, extent):
    """The one-axis finite-difference derivative, as dense numpy."""

    return (fdmat(npts, stencil, 1) / (extent / npts)).toarray()


def _fourier_derivative(npts, extent):
    """The one-axis Fourier derivative, as dense numpy."""

    _, derivative = fourdif(SPARSE_SYSTEM, npts, 1)
    return (2 * np.pi / extent) * np.asarray(derivative)


def _dense(operator):
    """The dense matrix of a Polyadic, a sparse matrix or a full matrix."""

    if isinstance(operator, Polyadic):
        try:
            return inflate(operator).toarray()
        except ValueError:
            # An action-only polyadic is opened by acting on the unit vectors
            return operator @ np.eye(operator.shape[1])
    if sps.issparse(operator):
        return operator.toarray()
    return np.asarray(operator)


# ------------------------------------------------ the polyadic switch --


@pytest.mark.parametrize('dims, npts', MULTI_GRIDS)
@pytest.mark.parametrize('deriv', [('period', 3), ('fourier',)], ids=['period', 'fourier'])
def test_polyadic_enabled_returns_polyadics(dims, npts, deriv):
    """With 'polyadic' enabled every existing axis of a 2-D or 3-D sample is a Polyadic."""

    operators = hydrodynamics(POLYADIC_SYSTEM, _parameters(dims, npts, deriv))
    ndim = np.size(npts)
    for axis in range(3):
        if axis < ndim:
            assert isinstance(operators[axis], Polyadic)
        else:
            assert operators[axis] is None


@pytest.mark.parametrize('dims, npts', MULTI_GRIDS)
@pytest.mark.parametrize('deriv', [('period', 3), ('fourier',)], ids=['period', 'fourier'])
def test_polyadic_disabled_returns_sparse_matrices(dims, npts, deriv):
    """Without 'polyadic' every existing axis of a 2-D or 3-D sample is inflated into a sparse matrix."""

    operators = hydrodynamics(SPARSE_SYSTEM, _parameters(dims, npts, deriv))
    ndim = np.size(npts)
    for axis in range(3):
        if axis < ndim:
            assert sps.issparse(operators[axis])
        else:
            assert operators[axis] is None


def test_the_three_dimensional_polyadics_hold_opium_identities_in_header_order():
    """Fx is [I_zy, D_x], Fy is [I_z, D_y, I_x] and Fz is [D_z, I_yx], adjacent identities merged."""

    Fx, Fy, Fz = hydrodynamics(POLYADIC_SYSTEM, _parameters(DIMS_3D, NPTS_3D, ('period', 3)))
    nx, ny, nz = NPTS_3D
    for operator in (Fx, Fy, Fz):
        assert len(operator.cores) == 1 and not operator.prefix and not operator.suffix
    x_cores, y_cores, z_cores = Fx.cores[0], Fy.cores[0], Fz.cores[0]
    assert [isinstance(core, Opium) for core in x_cores] == [True, False]
    assert [isinstance(core, Opium) for core in y_cores] == [True, False, True]
    assert [isinstance(core, Opium) for core in z_cores] == [False, True]
    assert x_cores[0].dim == nz * ny
    assert (y_cores[0].dim, y_cores[2].dim) == (nz, nx)
    assert z_cores[1].dim == ny * nx


@pytest.mark.parametrize(
    'system, deriv, storage_check',
    [
        pytest.param(POLYADIC_SYSTEM, ('period', 3), sps.issparse, id='period-sparse-polyadic'),
        pytest.param(SPARSE_SYSTEM, ('period', 3), sps.issparse, id='period-sparse-sparse'),
        pytest.param(
            SPARSE_SYSTEM, ('fourier',), lambda matrix: isinstance(matrix, np.ndarray), id='fourier-full-sparse'
        ),
    ],
)
def test_a_one_dimensional_operator_is_the_derivative_matrix_in_either_arm(system, deriv, storage_check):
    """A 1-D sample gets -1j times the derivative matrix itself, in the storage of that matrix.

    The single-core polyadic simplifies into its core, and inflation leaves a
    plain matrix unchanged, so a finite-difference operator is sparse whether
    or not 'polyadic' is enabled, and a Fourier one is full when it is not.
    """

    Fx, Fy, Fz = hydrodynamics(system, _parameters(0.5, 12, deriv))
    if deriv[0] == 'period':
        expected = -1j * _fd_derivative(12, deriv[1], 0.5)
    else:
        expected = -1j * _fourier_derivative(12, 0.5)
    assert not isinstance(Fx, Polyadic)
    assert storage_check(Fx)
    assert np.max(np.abs(_dense(Fx) - expected)) == 0.0
    assert Fy is None and Fz is None


def test_an_absent_enable_list_reads_as_polyadic_disabled():
    """A spin system whose 'sys' carries no 'enable' list gets inflated sparse matrices."""

    Fx, Fy, Fz = hydrodynamics({'sys': {'output': 'hush'}}, _parameters([0.4, 0.6], [12, 10], ('period', 3)))
    assert sps.issparse(Fx) and sps.issparse(Fy)
    assert Fz is None


@pytest.mark.parametrize('stencil', [3, 5])
def test_the_inflated_finite_difference_polyadic_is_the_sparse_operator(stencil):
    """Finite differences keep numeric cores: inflating the polyadic gives exactly the answer of the sparse arm."""

    deriv = ('period', stencil)
    poly_ops = hydrodynamics(POLYADIC_SYSTEM, _parameters(DIMS_3D, NPTS_3D, deriv))
    sparse_ops = hydrodynamics(SPARSE_SYSTEM, _parameters(DIMS_3D, NPTS_3D, deriv))
    for poly_op, sparse_op in zip(poly_ops, sparse_ops):
        difference = inflate(poly_op).toarray() - sparse_op.toarray()
        assert np.max(np.abs(difference)) == 0.0


# ------------------------------------------ the action-only Fourier operators --

FOURIER_GRIDS = [
    pytest.param(1.0, 11, id='1d-odd'),
    pytest.param(0.5, 12, id='1d-even'),
    pytest.param([1.0, 2.0], [10, 11], id='2d'),
    pytest.param([1.0, 2.0, 3.0], [10, 11, 12], id='3d'),
]


def _complex_states(nvoxels):
    """Two complex columns with no symmetry."""

    ramp = np.arange(1, 2 * nvoxels + 1)
    return (np.sin(ramp) + 1j * np.cos(ramp)).reshape(nvoxels, 2, order='F')


@pytest.mark.parametrize('dims, npts', FOURIER_GRIDS)
def test_a_fourier_polyadic_acts_and_cannot_be_inflated(dims, npts):
    """With 'polyadic' enabled a Fourier operator is a Polyadic in every dimension, with no matrix behind it."""

    operators = hydrodynamics(POLYADIC_SYSTEM, _parameters(dims, npts, ('fourier',)))
    ndim = np.size(npts)
    for axis in range(3):
        if axis < ndim:
            assert isinstance(operators[axis], Polyadic)
            with pytest.raises(ValueError, match='function handle cores cannot be materialised'):
                inflate(operators[axis])
        else:
            assert operators[axis] is None


@pytest.mark.parametrize('dims, npts', FOURIER_GRIDS)
def test_a_fourier_polyadic_acts_as_the_explicit_operator(dims, npts):
    """Action, adjoint action and the derivative of a constant, against the matrices of the sparse arm."""

    implicit_ops = hydrodynamics(POLYADIC_SYSTEM, _parameters(dims, npts, ('fourier',)))
    explicit_ops = hydrodynamics(SPARSE_SYSTEM, _parameters(dims, npts, ('fourier',)))
    nvoxels = int(np.prod(npts))
    states = _complex_states(nvoxels)
    for axis in range(np.size(npts)):
        explicit = _dense(explicit_ops[axis])
        tolerance = 1e-12 * np.abs(explicit).max() * np.abs(states).max()
        np.testing.assert_allclose(implicit_ops[axis] @ states, explicit @ states, rtol=0, atol=tolerance)
        np.testing.assert_allclose(
            implicit_ops[axis].conj().T @ states, explicit.conj().T @ states, rtol=0, atol=tolerance
        )
        np.testing.assert_allclose(implicit_ops[axis] @ np.ones((nvoxels, 1)), 0.0, rtol=0, atol=tolerance)


@pytest.mark.parametrize('system', SYSTEMS)
def test_the_fourier_derivative_is_asked_of_the_callers_spin_system(system, monkeypatch):
    """fourdif is handed the spin system itself, so its 'polyadic' switch is the caller's."""

    received = []
    real_fourdif = hydrodynamics_module.fourdif

    def recording_fourdif(spin_system, *args, **kwargs):
        received.append(spin_system)
        return real_fourdif(spin_system, *args, **kwargs)

    monkeypatch.setattr(hydrodynamics_module, 'fourdif', recording_fourdif)
    hydrodynamics(system, _parameters(DIMS_3D, NPTS_3D, ('fourier',)))

    assert len(received) == 3
    assert all(spin_system is system for spin_system in received)


def test_finite_differences_never_ask_for_a_fourier_derivative(monkeypatch):
    """The 'period' arm builds its cores from fdmat alone, with 'polyadic' on or off."""

    def refuse(*args, **kwargs):
        raise AssertionError('finite differences must not call fourdif')

    monkeypatch.setattr(hydrodynamics_module, 'fourdif', refuse)
    for system in (POLYADIC_SYSTEM, SPARSE_SYSTEM):
        hydrodynamics(system, _parameters(DIMS_3D, NPTS_3D, ('period', 3)))


def test_fourier_differentiation_needs_the_option_list():
    """The Fourier arm hands the spin system to fourdif, which refuses one with no 'enable' list."""

    with pytest.raises(ValueError, match='spin_system.sys.enable must be a list of option names'):
        hydrodynamics({'sys': {'output': 'hush'}}, _parameters([0.4, 0.6], [12, 10], ('fourier',)))


# --------------------------------------- the Kronecker products themselves --


def test_one_dimensional_operator_is_minus_i_times_the_derivative():
    """In one dimension Fx is -1j times the finite-difference matrix."""

    Fx, _, _ = hydrodynamics(SPARSE_SYSTEM, _parameters(10.0, 10, ('period', 3)))
    expected = -1j * _fd_derivative(10, 3, 10.0)
    assert np.max(np.abs(Fx.toarray() - expected)) == 0.0


def test_two_dimensional_operators_are_the_header_kronecker_products():
    """In two dimensions Fx = -1j*kron(I_y, D_x) and Fy = -1j*kron(D_y, I_x)."""

    dims = [0.4, 0.6]
    npts = [12, 10]
    Fx, Fy, Fz = hydrodynamics(SPARSE_SYSTEM, _parameters(dims, npts, ('period', 3)))
    d_x = _fd_derivative(npts[0], 3, dims[0])
    d_y = _fd_derivative(npts[1], 3, dims[1])
    assert np.max(np.abs(Fx.toarray() - (-1j) * np.kron(np.eye(npts[1]), d_x))) == 0.0
    assert np.max(np.abs(Fy.toarray() - (-1j) * np.kron(d_y, np.eye(npts[0])))) == 0.0
    assert Fz is None


def test_three_dimensional_operators_are_the_header_kronecker_products():
    """In three dimensions the order is Z(x)Y(x)X for each of the three operators."""

    Fx, Fy, Fz = hydrodynamics(SPARSE_SYSTEM, _parameters(DIMS_3D, NPTS_3D, ('fourier',)))
    d_x = _fourier_derivative(NPTS_3D[0], DIMS_3D[0])
    d_y = _fourier_derivative(NPTS_3D[1], DIMS_3D[1])
    d_z = _fourier_derivative(NPTS_3D[2], DIMS_3D[2])
    eye_x = np.eye(NPTS_3D[0])
    eye_y = np.eye(NPTS_3D[1])
    eye_z = np.eye(NPTS_3D[2])
    expected_x = -1j * np.kron(np.kron(eye_z, eye_y), d_x)
    expected_y = -1j * np.kron(np.kron(eye_z, d_y), eye_x)
    expected_z = -1j * np.kron(np.kron(d_z, eye_y), eye_x)
    assert np.max(np.abs(Fx.toarray() - expected_x)) == 0.0
    assert np.max(np.abs(Fy.toarray() - expected_y)) == 0.0
    assert np.max(np.abs(Fz.toarray() - expected_z)) == 0.0


# ------------------------------------------------ the analytic identity --


@pytest.mark.parametrize('system', SYSTEMS)
@pytest.mark.parametrize('axis', [0, 1, 2], ids=['x', 'y', 'z'])
def test_fourier_operators_differentiate_a_sine_along_their_own_axis(system, axis):
    """1j*F applied to vec(sin(2*pi*q/L)) gives (2*pi/L)*cos(2*pi*q/L) along axis q only."""

    operators = hydrodynamics(system, _parameters(DIMS_3D, NPTS_3D, ('fourier',)))

    # Sample sin along the chosen axis on the periodic grid of each axis
    grids = [DIMS_3D[k] * np.arange(NPTS_3D[k]) / NPTS_3D[k] for k in range(3)]
    mesh = np.meshgrid(*grids, indexing='ij')
    wavenumber = 2 * np.pi / DIMS_3D[axis]
    field_vec = np.sin(wavenumber * mesh[axis]).ravel(order='F')

    # Each operator returns the analytic derivative along its own axis and zero elsewhere
    for operator_axis in range(3):
        derivative = 1j * (operators[operator_axis] @ field_vec)
        if operator_axis == axis:
            expected = wavenumber * np.cos(wavenumber * mesh[axis]).ravel(order='F')
        else:
            expected = np.zeros(field_vec.size)
        assert np.max(np.abs(np.ravel(derivative) - expected)) < 1e-10 * wavenumber


# ------------------------------------------------------ the input checks --


@pytest.mark.parametrize(
    'dims, npts, flat_dims, flat_npts',
    [
        pytest.param(np.array([[0.4, 0.6]]), np.array([[12, 10]]), [0.4, 0.6], [12, 10], id='1-by-2'),
        pytest.param(np.array([[0.5]]), np.array([[12]]), 0.5, 12, id='1-by-1'),
        pytest.param(np.array(DIMS_3D).reshape(1, 1, 3), np.array([NPTS_3D]), DIMS_3D, NPTS_3D, id='1-by-1-by-3'),
    ],
)
def test_a_row_array_is_accepted_and_gives_the_operators_of_the_flat_spelling(dims, npts, flat_dims, flat_npts):
    """A 1-by-n array is a row, as size(x,1)==1 is in the .m, and builds the same operators as a list."""

    row_ops = hydrodynamics(SPARSE_SYSTEM, _parameters(dims, npts, ('period', 3)))
    flat_ops = hydrodynamics(SPARSE_SYSTEM, _parameters(flat_dims, flat_npts, ('period', 3)))
    for row_op, flat_op in zip(row_ops, flat_ops):
        if flat_op is None:
            assert row_op is None
        else:
            assert np.max(np.abs(_dense(row_op) - _dense(flat_op))) == 0.0


def test_a_column_of_extents_is_refused():
    """An n-by-1 dims with n > 1 is a column, which the .m refuses."""

    with pytest.raises(ValueError, match=DIMS_MESSAGE):
        hydrodynamics(SPARSE_SYSTEM, _parameters(np.array([[0.4], [0.6]]), [12, 10], ('period', 3)))


def test_a_column_of_grid_sizes_is_refused():
    """An n-by-1 npts with n > 1 is a column, which the .m refuses."""

    with pytest.raises(ValueError, match=NPTS_MESSAGE):
        hydrodynamics(SPARSE_SYSTEM, _parameters([0.4, 0.6], np.array([[12], [10]]), ('period', 3)))


@pytest.mark.parametrize(
    'stencil',
    [
        pytest.param(3, id='int'),
        pytest.param(3.0, id='whole-float'),
        pytest.param(np.int64(3), id='numpy-int64'),
        pytest.param(np.int32(3), id='numpy-int32'),
        pytest.param(np.uint8(3), id='numpy-uint8'),
        pytest.param(np.float32(3.0), id='numpy-float32'),
    ],
)
def test_every_numeric_whole_stencil_is_accepted_and_gives_one_operator(stencil):
    """isnumeric accepts every numeric class, so each spelling of 3 builds the three-point operator."""

    Fx, _, _ = hydrodynamics(SPARSE_SYSTEM, _parameters(0.5, 12, ('period', stencil)))
    expected = -1j * _fd_derivative(12, 3, 0.5)
    assert np.max(np.abs(Fx.toarray() - expected)) == 0.0


@pytest.mark.parametrize(
    'stencil',
    [
        pytest.param(True, id='python-bool'),
        pytest.param(np.True_, id='numpy-bool'),
        pytest.param(2.5, id='fractional'),
        pytest.param(3 + 1j, id='complex'),
        pytest.param('3', id='string'),
        pytest.param(float('nan'), id='nan'),
    ],
)
def test_a_stencil_that_is_not_a_numeric_whole_number_is_refused(stencil):
    """A logical is not numeric in the .m, so True is refused along with fractions, strings and NaN."""

    with pytest.raises(ValueError, match=STENCIL_MESSAGE):
        hydrodynamics(SPARSE_SYSTEM, _parameters(0.5, 12, ('period', stencil)))


@pytest.mark.parametrize(
    'dims',
    [
        pytest.param(0.5 + 1j, id='complex-scalar'),
        pytest.param([0.4 + 1j, 0.6], id='complex-list'),
        pytest.param(True, id='python-bool'),
        pytest.param(np.array([True, True]), id='bool-array'),
        pytest.param('0.5', id='string'),
    ],
)
def test_an_extent_that_is_not_numeric_and_real_gets_the_extent_message(dims):
    """A complex or logical dims is refused with the extent message, not a TypeError from a cast."""

    npts = 12 if np.size(dims) == 1 else [12, 10]
    with pytest.raises(ValueError, match=DIMS_MESSAGE):
        hydrodynamics(SPARSE_SYSTEM, _parameters(dims, npts, ('period', 3)))


def test_a_zero_imaginary_part_is_real():
    """A complex dtype whose imaginary part is zero holds a real extent, and builds the real operator."""

    complex_ops = hydrodynamics(
        SPARSE_SYSTEM, _parameters(np.array([0.4, 0.6], dtype=complex), [12, 10], ('period', 3))
    )
    real_ops = hydrodynamics(SPARSE_SYSTEM, _parameters([0.4, 0.6], [12, 10], ('period', 3)))
    for complex_op, real_op in zip(complex_ops[:2], real_ops[:2]):
        assert np.max(np.abs(complex_op.toarray() - real_op.toarray())) == 0.0


@pytest.mark.parametrize('system', SYSTEMS)
@pytest.mark.parametrize(
    'npts',
    [
        pytest.param([12.0, 10.0], id='whole-floats'),
        pytest.param(np.array([12, 10], dtype=complex), id='zero-imaginary-complex'),
        pytest.param(np.array([12, 10], dtype=np.uint8), id='uint8'),
    ],
)
def test_a_whole_grid_size_in_any_numeric_spelling_builds_the_integer_grids_operators(system, npts):
    """isnumeric and mod(npts,1)==0 accept a whole float or a zero imaginary part, and the body uses its real part."""

    # Build the operators from the spelling and from plain integers
    spelled_ops = hydrodynamics(system, _parameters([0.4, 0.6], npts, ('period', 3)))
    integer_ops = hydrodynamics(system, _parameters([0.4, 0.6], [12, 10], ('period', 3)))

    # Each existing axis is the same operator, of the same class
    for spelled_op, integer_op in zip(spelled_ops[:2], integer_ops[:2]):
        assert type(spelled_op) is type(integer_op)
        assert np.max(np.abs(_dense(spelled_op) - _dense(integer_op))) == 0.0
    assert spelled_ops[2] is None
