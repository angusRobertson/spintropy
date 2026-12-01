"""Parity tests for kernel/utilities/tikhonov.py against a MATLAB golden.

`tikhonov.m` runs `fmincon` interior-point with the exact constant Hessian
supplied through `'HessianFcn',@(varargin)H`. `tikhonov` supplies the same `H`
to `trust-constr`, which is the scipy method that takes both bounds and an
exact Hessian. Against `tests/reference_data/tikhonov_reference.json` (R2025b)
it lands 2.3e-12 from the exact stationary point of the `interior` case, the
one case of the three where the minimiser is uniquely determined; L-BFGS-B, a
quasi-Newton method that estimates curvature from gradient history, lands
7.1e-6 from it.

**Where MATLAB's `x` is and is not a reference.** With the positivity bounds
active (`hard`, `easy`), `fmincon` stops on its loose default
`OptimalityTolerance` -- 1e-6, as MATLAB's `fmincon` documentation gives it,
against an objective of order 1e-6 -- at roughly TWICE the objective scipy
reaches on the identical function. MATLAB's `x` there is a valid feasible
point but not the minimum, so `tikhonov` cannot and should not reproduce it.
Those two cases are therefore asserted on the objective (`tikhonov` must never
be worse), and `x` parity is asserted only on `interior`, where the bounds
never bind and the answer is the solution of `H*x = 2*real(K'*y)`.
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest
from scipy.optimize import Bounds, minimize

from _reference import load_reference
from spintropy import fdmat
from spintropy.kernel.utilities.tikhonov import tikhonov

CASES = ('hard', 'easy', 'interior')


@pytest.fixture(scope='module')
def ref():
    return load_reference('tikhonov_reference')


def _dense(mat):
    return np.asarray(mat.todense()) if hasattr(mat, 'todense') else np.asarray(mat)


def _solve(case):
    """Run tikhonov() on a golden case, swallowing its MATLAB-faithful chatter."""
    K = np.asarray(case['K'], dtype=float)
    y = np.asarray(case['y'], dtype=float)
    with contextlib.redirect_stdout(io.StringIO()):
        return tikhonov(K, None, None, None, None, y, case['lambda'])


def _objective(case):
    """The functional tikhonov.m minimises, built from the golden's own data."""
    K = np.asarray(case['K'], dtype=float)
    y = np.asarray(case['y'], dtype=float)
    lam = case['lambda']
    D = _dense(fdmat(K.shape[1], 5, 2, 'wall'))

    def f(x):
        return float(np.linalg.norm(K @ x - y, 2) ** 2 + lam * np.linalg.norm(D @ x, 2) ** 2)

    return f


class TestTheHessianIsExactAndIsMatlabs:
    """`H=2*real(KtK+lambda*DtD)`, as the `.m` builds it."""

    def test_the_default_regularisation_matrix_agrees_with_matlab(self, ref):
        """`fdmat(outsize,5,2,'wall')`. Nothing below means anything if this
        disagrees, since D enters both the objective and the Hessian."""
        expected = np.asarray(ref['hard']['D'], dtype=float)
        got = _dense(fdmat(expected.shape[0], 5, 2, 'wall'))
        assert np.array_equal(got, expected)

    def test_the_hessian_agrees_with_matlab(self, ref):
        case = ref['hard']
        K = np.asarray(case['K'], dtype=float)
        D = _dense(fdmat(K.shape[1], 5, 2, 'wall'))
        H = 2.0 * np.real(K.conj().T @ K + case['lambda'] * (D.conj().T @ D))
        assert np.max(np.abs(H - np.asarray(case['H'], dtype=float))) < 1e-15

    def test_matlab_confirms_it_is_positive_definite(self, ref):
        """So the minimiser is unique, which is what makes `interior` a test."""
        assert ref['hard']['H_is_spd'] == 1

    def test_it_really_is_the_second_derivative(self, ref):
        """Central differences of the analytic gradient, independently of
        MATLAB. A Hessian that is merely *a* matrix would pass every
        assertion above and fail this one."""
        case = ref['interior']
        K = np.asarray(case['K'], dtype=float)
        y = np.asarray(case['y'], dtype=float)
        lam = case['lambda']
        n = K.shape[1]
        D = _dense(fdmat(n, 5, 2, 'wall'))
        KtK, DtD, Kty = K.conj().T @ K, D.conj().T @ D, K.conj().T @ y
        H = 2.0 * np.real(KtK + lam * DtD)

        def grad(x):
            return 2.0 * np.real(KtK @ x - Kty + lam * (DtD @ x))

        x0 = np.asarray(case['x_true'], dtype=float)
        step = 1e-6
        for j in (0, n // 2, n - 1):
            bump = np.zeros(n)
            bump[j] = step
            column = (grad(x0 + bump) - grad(x0 - bump)) / (2.0 * step)
            assert np.max(np.abs(column - H[:, j])) < 1e-6 * max(1.0, np.max(np.abs(H[:, j])))


class TestWhereTheMinimiserIsDetermined:
    """The `interior` case: bounds inactive, unique minimiser, x comparable."""

    def test_no_bound_is_active_so_the_case_means_what_it_claims(self, ref):
        """Guard on the premise. min(x) is 0.5, nowhere near the 0 floor."""
        assert ref['interior']['min_x'] > 0.4

    def test_x_matches_matlab(self, ref):
        case = ref['interior']
        x, _, _ = _solve(case)
        x_m = np.asarray(case['x'], dtype=float)
        assert np.max(np.abs(x - x_m)) / np.max(np.abs(x_m)) < 1e-7

    def test_x_matches_the_exact_stationary_point_more_closely_than_matlab(self, ref):
        """`H*x = 2*real(K'*y)` solved directly. `tikhonov` reaches 2.3e-12
        where MATLAB's fmincon stops at 1.4e-8 -- both are right, `tikhonov` is
        simply more converged, and this pins that it stays so."""
        case = ref['interior']
        x, _, _ = _solve(case)
        x_exact = np.asarray(case['x_exact'], dtype=float)
        scale = np.max(np.abs(x_exact))
        assert np.max(np.abs(x - x_exact)) / scale < 1e-10
        assert np.max(np.abs(np.asarray(case['x'], dtype=float) - x_exact)) / scale > 1e-10

    def test_a_quasi_newton_method_cannot_do_this(self, ref):
        """Negative control on the exact Hessian. L-BFGS-B given the same
        objective, gradient, bounds, start and iteration cap lands 7.1e-6
        from the answer -- six orders of magnitude worse -- because it has to
        estimate the curvature that the .m hands over for free.
        """
        case = ref['interior']
        K = np.asarray(case['K'], dtype=float)
        y = np.asarray(case['y'], dtype=float)
        lam = case['lambda']
        n = K.shape[1]
        D = _dense(fdmat(n, 5, 2, 'wall'))
        KtK, DtD, Kty = K.conj().T @ K, D.conj().T @ D, K.conj().T @ y

        def lsq_err(x):
            residual = K @ x - y
            value = np.real(residual.conj() @ residual) + lam * np.real((D @ x).conj() @ (D @ x))
            return value, 2.0 * np.real(KtK @ x - Kty + lam * (DtD @ x))

        quasi = minimize(
            lsq_err,
            np.ones(n),
            jac=True,
            method='L-BFGS-B',
            bounds=Bounds(np.zeros(n), np.full(n, np.inf)),
            options={'maxiter': 100, 'maxfun': np.inf},
        )
        x_exact = np.asarray(case['x_exact'], dtype=float)
        assert np.max(np.abs(quasi.x - x_exact)) / np.max(np.abs(x_exact)) > 1e-7


class TestWhereMatlabStopsEarly:
    """`hard` and `easy`: the bounds bind and fmincon's default tolerance is
    loose, so the assertion is on the objective and not on x."""

    @pytest.mark.parametrize('name', ['hard', 'easy'])
    def test_the_port_never_reaches_a_worse_objective_than_matlab(self, ref, name):
        case = ref[name]
        x, _, _ = _solve(case)
        f = _objective(case)
        assert f(x) <= case['f'] * (1.0 + 1e-9)

    @pytest.mark.parametrize('name', ['hard', 'easy'])
    def test_matlab_stopped_measurably_short(self, ref, name):
        """Recorded, not asserted about `tikhonov`: this is the reason x is not
        compared here. Its objective is about half MATLAB's on both cases."""
        case = ref[name]
        x, _, _ = _solve(case)
        assert _objective(case)(x) / case['f'] < 0.75

    @pytest.mark.parametrize('name', CASES)
    def test_the_positivity_constraint_holds(self, ref, name):
        """`lbound=zeros(outsize,1)`, as the `.m` sets it."""
        x, _, _ = _solve(ref[name])
        assert np.min(x) >= -1e-12


class TestTheReportedSignals:
    """`err=norm(K*x-y,2)^2` and `reg=norm(D*x,2)^2`, as the `.m` computes them."""

    @pytest.mark.parametrize('name', CASES)
    def test_err_and_reg_are_recomputed_from_the_returned_x(self, ref, name):
        """They are outputs of the same x, so they must agree with a fresh
        evaluation. This is what catches a stale-state bug, and it does not
        depend on the optimiser having converged anywhere in particular."""
        case = ref[name]
        K = np.asarray(case['K'], dtype=float)
        y = np.asarray(case['y'], dtype=float)
        D = _dense(fdmat(K.shape[1], 5, 2, 'wall'))
        x, err, reg = _solve(case)
        assert err == pytest.approx(float(np.linalg.norm(K @ x - y, 2) ** 2), rel=1e-12)
        assert reg == pytest.approx(float(np.linalg.norm(D @ x, 2) ** 2), rel=1e-12)

    def test_err_plus_lambda_reg_is_the_objective(self, ref):
        """Ties the two reported signals back to what was minimised."""
        case = ref['interior']
        x, err, reg = _solve(case)
        assert err + case['lambda'] * reg == pytest.approx(_objective(case)(x), rel=1e-12)

    def test_reg_matches_matlab_where_x_does(self, ref):
        """Only on `interior`. On the other two, x differs so reg must too."""
        case = ref['interior']
        _, _, reg = _solve(case)
        assert reg == pytest.approx(case['reg'], rel=1e-6)
