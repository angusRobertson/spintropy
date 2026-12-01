"""Tests for examples/fundamentals/tensor_structures/polyadic_test_1.py.

Target: src/spintropy/examples/fundamentals/tensor_structures/polyadic_test_1.py

The example's whole job is to hold each polyadic overload against a dense
reference matrix. These tests therefore pin that the checks can fail: a stand-in
overload that gives the wrong answer must stop the example with the check's own
message, as the .m's error() calls do. They also pin the ten PASSED lines of the
.m, which MATLAB R2025b prints in that order, the structure of the polyadic
that reaches step(), and the reference matrix, which is recomputed here from
the cores, prefixes and suffixes of that polyadic and so without the polyadic
class's full() or inflate().
"""

from __future__ import annotations

import sys

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Polyadic
from spintropy.examples.fundamentals.tensor_structures import polyadic_test_1 as module
from spintropy.kernel.overloads.polyadic.ctranspose import ctranspose
from spintropy.kernel.overloads.polyadic.full import full
from spintropy.kernel.overloads.polyadic.inflate import inflate
from spintropy.kernel.overloads.polyadic.kron import kron
from spintropy.kernel.overloads.polyadic.prefix import prefix
from spintropy.kernel.overloads.polyadic.suffix import suffix

# polyadic_test_1.m's lines, in its order
PASSED_LINES = [
    'Create-inflate test PASSED.',
    'Matrix-vector test PASSED.',
    'Addition test 1 PASSED.',
    'Addition test 2 PASSED.',
    'Conjugate-transpose test 1 PASSED.',
    'Conjugate-transpose test 2 PASSED.',
    'Size test PASSED.',
    'Kron test 1 PASSED.',
    'Kron test 2 PASSED.',
    'Step test PASSED.',
]


@pytest.fixture(autouse=True)
def fixed_draws():
    """The example draws from the global generator, so every test starts it at one place."""

    # Restore the generator's state afterwards
    state = np.random.get_state()
    np.random.seed(20261106)
    yield
    np.random.set_state(state)


def test_the_example_prints_the_ten_passed_lines_of_the_m(capsys):
    """Nothing but the .m's ten lines reaches the console, in the .m's order."""

    # Run the example as written
    module.polyadic_test_1()

    # The same lines as MATLAB's
    assert capsys.readouterr().out.splitlines() == PASSED_LINES


def _step_arguments(monkeypatch):
    """Run the example and return what it handed step() in its two calls."""

    # Keep the generators and the vector of both calls, and do the real step
    calls = []
    real_step = module.step

    def recording_step(spin_system, generator, vector, time_step):
        calls.append((generator, vector, time_step))
        return real_step(spin_system, generator, vector, time_step)

    monkeypatch.setattr(module, 'step', recording_step)
    module.polyadic_test_1()
    return calls


def test_the_step_test_takes_the_polyadic_against_the_dense_matrix(monkeypatch):
    """step(spin_system,P,v,dt) and step(spin_system,M,v,dt), with one v and one dt."""

    # Two calls, on the two representations of one matrix
    (polyadic_call, dense_call) = _step_arguments(monkeypatch)
    assert isinstance(polyadic_call[0], Polyadic)
    assert isinstance(dense_call[0], np.ndarray)
    np.testing.assert_array_equal(polyadic_call[1], dense_call[1])
    assert polyadic_call[2] == dense_call[2]

    # dt=1/norm(M,1)
    assert polyadic_call[2] == 1 / np.linalg.norm(dense_call[0], 1)


def test_the_polyadic_has_the_structure_the_m_builds(monkeypatch):
    """Two terms, a nested polyadic in the first, two prefixes and two suffixes."""

    # The polyadic the example ends on
    polyadic = _step_arguments(monkeypatch)[0][0]

    # polyadic({{polyadic({{a,b}}),c},{a b c}})
    assert [len(term) for term in polyadic.cores] == [2, 3]
    assert isinstance(polyadic.cores[0][0], Polyadic)
    assert sps.issparse(polyadic.cores[0][1])

    # prefix(p2,P), prefix(p1,P), suffix(P,s1), suffix(P,s2)
    assert len(polyadic.prefix) == 2
    assert len(polyadic.suffix) == 2


def test_the_reference_matrix_carries_the_prefixes_and_suffixes(monkeypatch):
    """M=2*p1*p2*kron(a,kron(b,c))*s1*s2, recomputed from the polyadic's own parts."""

    # The polyadic and the reference matrix the example compared
    (polyadic_call, dense_call) = _step_arguments(monkeypatch)
    polyadic, dense = polyadic_call[0], dense_call[0]

    # The second term's three cores, opened up here
    a_core, b_core, c_core = polyadic.cores[1]
    middle = np.kron(a_core, np.kron(b_core, c_core.toarray()))

    # Both terms hold one matrix, so the sum of the two is twice the second
    expected = 2 * polyadic.prefix[0] @ polyadic.prefix[1] @ middle @ polyadic.suffix[0] @ polyadic.suffix[1]
    np.testing.assert_allclose(dense, expected, rtol=0.0, atol=1e-13)
    assert np.linalg.norm(dense, 1) > 1e-6


def test_the_sparse_core_draws_are_normal():
    """sprandn's nonzeros: both signs, about half negative, mean near zero."""

    # MATLAB R2025b measured 0.4986 negative and a mean of 0.0028 over 200 draws at 32 x 32
    values = np.concatenate([module._sprandn(32, 32, 5 / 32).data for _ in range(200)])
    assert 0.45 < np.mean(values < 0) < 0.55
    assert abs(np.mean(values)) < 0.1
    assert 0.9 < np.std(values) < 1.1


def test_the_vector_is_a_column_of_63_as_the_m_draws_it(monkeypatch):
    """v=randn(7*9,1)+1i*randn(7*9,1), normalised."""

    # The vector the step test received
    vector = _step_arguments(monkeypatch)[0][1]
    assert vector.shape == (63, 1)
    assert np.isclose(np.linalg.norm(vector, 2), 1.0)


@pytest.mark.parametrize(
    'name, wrong_answer, message',
    [
        ('polyadic_full', lambda polyadic: 1.001 * full(polyadic), 'Create-inflate test FAILED.'),
        ('polyadic_prefix', lambda left, polyadic: polyadic, 'Create-inflate test FAILED.'),
        ('polyadic_suffix', lambda polyadic, right: polyadic, 'Create-inflate test FAILED.'),
        ('polyadic_ctranspose', lambda polyadic: polyadic, 'Conjugate-transpose test 1 FAILED.'),
        ('polyadic_kron', lambda left, right: kron(right, left), 'Kron test 1 FAILED.'),
    ],
)
def test_a_wrong_overload_stops_the_example_with_the_check_s_message(monkeypatch, name, wrong_answer, message):
    """Each stand-in makes one overload wrong, and the example must say so and stop."""

    # The example holds the overloads in its own namespace
    monkeypatch.setattr(module, name, wrong_answer)

    # error() in the .m, RuntimeError here
    with pytest.raises(RuntimeError, match=message):
        module.polyadic_test_1()


def test_a_wrong_polyadic_action_stops_the_example(monkeypatch):
    """P*v is computed through Polyadic.__matmul__, so a wrong one fails the matrix-vector test."""

    # One real product, scaled
    real_matmul = Polyadic.__matmul__

    def wrong_matmul(self, other):
        return 1.001 * real_matmul(self, other)

    monkeypatch.setattr(Polyadic, '__matmul__', wrong_matmul)
    with pytest.raises(RuntimeError, match='Matrix-vector test FAILED.'):
        module.polyadic_test_1()


def test_a_wrong_step_on_the_polyadic_stops_the_example(monkeypatch):
    """step(spin_system,P,...) is held against step(spin_system,M,...)."""

    # Only the polyadic's step is wrong
    real_step = module.step

    def wrong_step(spin_system, generator, vector, time_step):
        result = real_step(spin_system, generator, vector, time_step)
        return 1.001 * result if isinstance(generator, Polyadic) else result

    monkeypatch.setattr(module, 'step', wrong_step)
    with pytest.raises(RuntimeError, match='Step test FAILED.'):
        module.polyadic_test_1()


def _draws_and_step_arguments(monkeypatch):
    """Run the example, returning every normal draw, both sparse draws and what step() received."""

    # Each array the generator hands out, in the order the example asks for them
    normal_draws = []
    sparse_draws = []
    real_randn = np.random.randn
    real_sprandn = module._sprandn

    # The kernel's iseye probes with draws of its own, which the example does not ask for
    def recording_randn(*dimensions):
        draw = real_randn(*dimensions)
        if not sys._getframe(1).f_globals['__name__'].startswith('spintropy.kernel'):
            normal_draws.append(draw)
        return draw

    def recording_sprandn(rows, cols, density):
        sparse_draws.append(real_sprandn(rows, cols, density))
        return sparse_draws[-1]

    monkeypatch.setattr(np.random, 'randn', recording_randn)
    monkeypatch.setattr(module, '_sprandn', recording_sprandn)
    return normal_draws, sparse_draws, _step_arguments(monkeypatch)


def test_the_draws_have_the_shapes_the_m_asks_for_in_its_order(monkeypatch):
    """Read off polyadic_test_1.m: a, b, the two sprandn(9,9,0.1), v, p1 to s2, K, then the four cores of K."""

    # sprandn(9,9,0.1) fills round(0.1*81) places, so each sparse draw is a vector of 8 values
    expected = [(7, 7)] * 2 + [(1, 1)] * 2 + [(8,)] * 2 + [(63, 1)] * 2 + [(63, 63)] * 8 + [(2, 2)] * 10
    assert [draw.shape for draw in _draws_and_step_arguments(monkeypatch)[0]] == expected


def test_the_reference_matrix_is_the_m_s_formula_on_the_raw_draws(monkeypatch):
    """M=2*p1*p2*kron(a,kron(b,c))*s1*s2, from the generator's own output and nothing the example stored."""

    # The seven complex matrices of the .m, each normalised by its 2-norm, and c on its own
    normal_draws, sparse_draws, (_, dense_call) = _draws_and_step_arguments(monkeypatch)
    pairs = [draw for draw in normal_draws if draw.ndim == 2]
    a, b, v, p1, p2, s1, s2 = [
        (pairs[2 * k] + 1j * pairs[2 * k + 1]) / np.linalg.norm(pairs[2 * k] + 1j * pairs[2 * k + 1], 2)
        for k in range(7)
    ]
    c = (sparse_draws[0] + 1j * sparse_draws[1]).toarray()
    c = c / np.linalg.norm(c, 2)

    # The order of the two prefixes and of the two suffixes is the .m's
    expected = 2 * p1 @ p2 @ np.kron(a, np.kron(b, c)) @ s1 @ s2
    np.testing.assert_allclose(dense_call[0], expected, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(dense_call[1], v, rtol=0.0, atol=1e-15)


@pytest.mark.parametrize(
    'method, wrong_method, message',
    [
        ('__rmatmul__', lambda real: lambda self, other: 1.001 * real(self, other), 'Matrix-vector test FAILED.'),
        ('__sub__', lambda real: lambda self, other: self, 'Addition test 1 FAILED.'),
        (
            '__rmul__',
            lambda real: lambda self, other: real(self, 1.001 * other if other == 2 else other),
            'Addition test 2 FAILED.',
        ),
    ],
)
def test_a_wrong_polyadic_method_stops_the_example(monkeypatch, method, wrong_method, message):
    """v'*P, P-P and 2*P go through these three, which the checks exist to hold against M."""

    # The polyadic class answers wrongly from here on
    monkeypatch.setattr(Polyadic, method, wrong_method(getattr(Polyadic, method)))
    with pytest.raises(RuntimeError, match=message):
        module.polyadic_test_1()


def test_a_wrong_inflate_stops_the_example(monkeypatch):
    """inflate(P) is held against M on its own, beside full(P)."""

    # Only inflate is wrong, and full stays right
    monkeypatch.setattr(module, 'polyadic_inflate', lambda polyadic: 1.001 * inflate(polyadic))
    with pytest.raises(RuntimeError, match='Create-inflate test FAILED.'):
        module.polyadic_test_1()


def test_the_v_times_p_check_sums_its_row_as_the_m_s_norm_does(monkeypatch):
    """norm(vP-vM,1) of a row is the sum of its magnitudes, in MATLAB R2025b as for any vector.

    A row wrong by 1e-15 in each of 63 places reads 6.3e-14 there, above the .m's 1e-14, so the
    .m stops. numpy's norm of a 1 x 63 array with ord=1 is the matrix norm, the largest
    magnitude, which reads 1e-15 and lets it through. In MATLAB R2025b,
    norm(ones(1,63)*1e-15,1) is 6.3e-14.
    """

    # Every v'*P is wrong by the same small amount, and everything else is right
    real_rmatmul = Polyadic.__rmatmul__

    def slightly_wrong_rmatmul(self, other):
        return real_rmatmul(self, other) + 1e-15

    monkeypatch.setattr(Polyadic, '__rmatmul__', slightly_wrong_rmatmul)
    with pytest.raises(RuntimeError, match='Matrix-vector test FAILED.'):
        module.polyadic_test_1()


def test_the_overloads_named_in_the_stand_ins_are_the_real_ones():
    """The stand-ins above replace these, so the example must import them under these names."""

    assert module.polyadic_full is full
    assert module.polyadic_prefix is prefix
    assert module.polyadic_suffix is suffix
    assert module.polyadic_ctranspose is ctranspose
    assert module.polyadic_kron is kron
