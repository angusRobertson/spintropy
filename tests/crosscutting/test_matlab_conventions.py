"""Convention-parity tests for MATLAB-vs-numpy numerical divergences.

Two silent-wrong-number classes, where numpy's default differs from MATLAB's
and nothing raises:

1. ``norm(x, 2)`` on an interaction tensor -- MATLAB uses the SPECTRAL norm at
   the coupling-significance cut-offs of ``create.m`` and ``hamiltonian.m``.
   numpy's default is Frobenius, up to sqrt(3) larger for a 3x3 tensor, so it
   lets couplings through a cut-off MATLAB rejects. Tested below.

2. ``round()`` -- MATLAB rounds halves AWAY FROM ZERO; numpy/cupy use banker's
   rounding (ties to even). Verified live in MATLAB R2026a:
   ``round([0.5 1.5 2.5 -0.5 -1.5 -2.5 3.5]) == [1 2 3 -1 -2 -3 4]``.
   Tested below.
"""

from __future__ import annotations

import numpy as np


class TestMatlabRounding:
    """MATLAB round(): ties away from zero, on every container type."""

    def test_real_ties_go_away_from_zero(self):
        from spintropy.kernel.utilities.clean_up import _round_half_away

        got = _round_half_away(np.array([0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 3.5]))
        np.testing.assert_array_equal(got, [1, 2, 3, -1, -2, -3, 4])

    def test_complex_rounds_componentwise(self):
        from spintropy.kernel.utilities.clean_up import _round_half_away

        got = _round_half_away(np.array([2.5 + 0.5j, -2.5 - 1.5j]))
        np.testing.assert_array_equal(got, [3 + 1j, -3 - 2j])

    def test_sparse_input_stays_sparse(self):
        import scipy.sparse as sps
        from spintropy.kernel.utilities.clean_up import _round_half_away

        a = sps.csr_matrix(np.array([[2.5, 0.0], [0.0, -2.5]]))
        out = _round_half_away(a)
        assert sps.issparse(out) and out.nnz == 2
        np.testing.assert_array_equal(out.toarray(), [[3.0, 0.0], [0.0, -3.0]])

    def test_np_matrix_is_rounded_elementwise_not_multiplied(self):
        """np.matrix input is rounded elementwise, never multiplied.

        scipy's .todense() returns np.matrix, whose `*` is matrix
        multiplication, so `sign(A) * floor(|A|+0.5)` silently computes a
        matrix PRODUCT on it.
        """
        from spintropy.kernel.utilities.clean_up import _round_half_away

        a = np.matrix([[3.5, -2.5], [1.5, 4.5]])
        out = _round_half_away(a)
        np.testing.assert_array_equal(np.asarray(out), [[4.0, -3.0], [2.0, 5.0]])
        assert isinstance(out, np.matrix), 'container type must be preserved'
        # The matrix-product form, pinned so that it cannot come back
        broken = np.sign(a) * np.floor(np.abs(a) + 0.5)
        assert not np.array_equal(np.asarray(broken), np.asarray(out))

    def test_no_floor_plus_half_ulp_error(self):
        """floor(|x| + 0.5) is NOT MATLAB round().

        MATLAB R2025b: round(0.49999999999999994) == 0 and
        round(-0.49999999999999994) == -0. But 0.49999999999999994 + 0.5
        rounds up to exactly 1.0 in IEEE double, so the floor gives 1.
        """
        from spintropy.kernel.utilities.clean_up import _round_half_away

        eps_below_half = 0.49999999999999994
        got = _round_half_away(np.array([eps_below_half, -eps_below_half]))
        np.testing.assert_array_equal(got, [0.0, -0.0])
        assert np.floor(eps_below_half + 0.5) == 1.0, 'the trap this test exists for has changed shape'

    def test_matlab_r2025b_goldens(self):
        """Values generated live by MATLAB R2025b round(), including both
        signed zeros and magnitudes past 2**52."""
        from spintropy.kernel.utilities.clean_up import _round_half_away

        # fmt: off
        x = np.array([0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 3.5, 0.0,
                      0.49999999999999994, -0.49999999999999994, 2.675,
                      1e15 + 0.5, -1e15 - 0.5, 4503599627370497.0,
                      1e-3, -1e-3, 123456789.5, -123456789.5])
        # fmt: on
        # fmt: off
        want = np.array([1, 2, 3, -1, -2, -3, 4, 0, 0, -0.0, 3,
                         1000000000000001, -1000000000000001,
                         4503599627370497, 0, -0.0, 123456790, -123456790])
        # fmt: on
        got = _round_half_away(x)
        np.testing.assert_array_equal(got, want)
        # signed zero is part of the contract: MATLAB prints -0 for round(-1e-3)
        assert np.signbit(got[15]) and not np.signbit(got[7])


class TestNumpyRoundingIsNotMatlab:
    """numpy's default rounding differs from MATLAB's, and clean_up() follows MATLAB's."""

    def test_numpy_default_disagrees_with_matlab(self):
        # MATLAB R2025b/R2026a: round([2.5 -2.5]) == [3 -3]
        np.testing.assert_array_equal(np.round([2.5, -2.5]), [2, -2])

    def test_clean_up_now_uses_the_matlab_rule(self):
        """The kernel path, not just the helper: clean_up() itself."""
        from spintropy import clean_up

        spin_system = {'sys': {'disable': []}, 'tols': {'small_matrix': 200, 'dense_matrix': 0.15}}
        # 2.5 and -2.5 sit exactly on a half-grid-point of a tol=1.0 grid
        out = clean_up(spin_system, np.array([[2.5, -2.5]]), 1.0)
        np.testing.assert_array_equal(np.asarray(out).ravel(), [3.0, -3.0])


class TestSpectralNormCutoff:
    """Coupling cut-offs must use the spectral norm, not Frobenius."""

    def test_spectral_and_frobenius_actually_differ(self):
        """The two norms straddle a cut-off for a real isotropic tensor."""
        tensor = np.diag([1.0, 1.0, 1.0])
        spectral = np.linalg.norm(tensor, 2)
        frobenius = np.linalg.norm(tensor)
        assert np.isclose(spectral, 1.0)
        assert np.isclose(frobenius, np.sqrt(3.0))
        # A cut-off between the two: MATLAB drops this coupling, Frobenius keeps it.
        cutoff = 1.5
        assert spectral < cutoff < frobenius

    def test_kernel_cutoff_norms_are_spectral(self):
        """Every inline norm compared against inter_cutoff must pass ord=2.

        AST-based so it is robust to line wrapping, and so it ignores
        comparisons against an already-spectral precomputed array (e.g.
        create.py's `norms` matrix, built with np.linalg.norm(..., 2)).
        """
        import ast
        import inspect
        from spintropy.kernel import create as create_mod
        from spintropy.kernel import hamiltonian as ham_mod

        for mod in (create_mod, ham_mod):
            tree = ast.parse(inspect.getsource(mod))
            offenders = []
            for node in ast.walk(tree):
                if not isinstance(node, ast.Compare):
                    continue
                if 'inter_cutoff' not in ast.unparse(node):
                    continue
                for sub in ast.walk(node):
                    if not (
                        isinstance(sub, ast.Call)
                        and ast.unparse(sub.func).endswith('linalg.norm')
                        and len(sub.args) < 2
                    ):
                        continue
                    arg = ast.unparse(sub.args[0]) if sub.args else ''
                    # Scalar couplings are exempt: for a 1x1 element the spectral, Frobenius
                    # and abs norms coincide, and numpy RAISES on np.linalg.norm(0-d array, 2)
                    if 'sc_val' in arg:
                        continue
                    offenders.append(ast.unparse(sub)[:80])
            assert not offenders, (
                f'{mod.__name__} compares a Frobenius norm against inter_cutoff (MATLAB uses norm(x,2)): {offenders}'
            )
