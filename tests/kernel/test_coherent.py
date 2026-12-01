"""Tests for kernel/coherent.py.

`coherent.m` is 95 lines and reads only four fields -- `comp.mults`,
`comp.types`, `comp.nspins` and `bas.formalism` -- so almost everything it does
is checkable against MATLAB directly. Every number below is a MATLAB R2025b
measurement, marked at the constant that carries it, and the systems are built
through `create()` and `basis()` on BOTH sides so that nothing is asserted
against a structure no user can produce.

The constants marked as hand-built come from MATLAB structs that carry only
those four fields and never reach `create()`. On the systems measured both
ways, the two routes agree element for element and on every report line.

Agreement between `coherent` and MATLAB is 1.11e-16 in the worst matrix element
across all seven systems, and exact on four of them, so the element comparisons
on those systems allow `abs=1e-15`.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, coherent, create, num2str

# ---------------------------------------------------------------------------
# MATLAB R2025b oracle values
# ---------------------------------------------------------------------------

# resonator_decay.m, the one caller in the whole of MATLAB Spinach:
# coherent(spin_system,1,1.5) on sys.isotopes={'C5'}, bas.formalism='zeeman-liouv'
CALLER_C5_LIOUV = [
    0.1143176109405526,
    0.1714764164108289,
    0.18187820528649792,
    0.1575111461728284,
    0.1181333596296213,
    0.1714764164108289,
    0.25721462461624334,
    0.2728173079297469,
    0.23626671925924264,
    0.17720003944443197,
    0.18187820528649792,
    0.2728173079297469,
    0.2893664526932737,
    0.2505986990353631,
    0.18794902427652233,
    0.1575111461728284,
    0.23626671925924264,
    0.2505986990353631,
    0.21702483951995538,
    0.16276862963996652,
    0.1181333596296213,
    0.17720003944443197,
    0.18794902427652233,
    0.16276862963996652,
    0.12207647222997489,
]

# coherent(spin_system,1,0.7+0.4i) on {'C3'}, zeeman-hilb. The imaginary parts on
# the diagonal are MATLAB's own rounding and are reproduced here deliberately
C3_HILB_COMPLEX = [
    [0.5372733378106112 + 0j, 0.37609133646742776 - 0.21490933512424445j, 0.1253701747704825 - 0.21274938748930372j],
    [
        0.37609133646742776 + 0.21490933512424445j,
        0.34922766957689716 + 4.4277148503202225e-18j,
        0.17285887733505925 - 0.09877650133431957j,
    ],
    [
        0.1253701747704825 + 0.21274938748930372j,
        0.17285887733505925 + 0.09877650133431956j,
        0.11349899261249155 + 2.3052404688742713e-18j,
    ],
]

# coherent(spin_system,2,1.0) on {'E','C3'}, zeeman-hilb -- first row, and the
# trace, which is 2 rather than 1 because the electron carries a UNIT operator
E_C3_HILB_ROW0 = [0.4, 0.4, 0.282842712474619, 0.0, 0.0, 0.0]
E_C3_HILB_TRACE = 1.9999999999999998
E_C3_HILB_NNZ = 18

# coherent(spin_system,1,-0.6) on {'V3','E'}, zeeman-liouv -- the mode comes
# FIRST here, so the stretched vector starts with the whole first mode block
V3_E_LIOUV_HEAD = [
    0.7018528916339135,
    0.0,
    -0.42111173498034804,
    0.0,
    0.17866257806510183,
    0.0,
    0.0,
    0.7018528916339135,
]
V3_E_LIOUV_NNZ = 18

# coherent(spin_system,2,0.25-1.1i) on {'E','C3','E'}, zeeman-hilb
E_C3_E_TRACE = 4 - 3.624667873104559e-17j
E_C3_E_02 = 0.08111278631546182 + 0.356896259788032j
E_C3_E_NNZ = 36

# coherent(spin_system,1,2.0) on {'V11'}, zeeman-hilb -- optomech_sideband.m's
# eleven-level mode, the deepest truncation anywhere in the examples
V11_00 = 0.018367799142447305
V11_010 = 0.00987360074412719
V11_1010 = 0.005307548873895178

# nnz(rho) and issparse(rho), measured on the hand-built structs
C3_LIOUV_ALPHA0_NNZ = 1
C5_LIOUV_NNZ = 25

# MATLAB R2025b's factorial, which a running product reproduces and a gamma
# function does not, at exactly these two arguments
MATLAB_FACTORIAL_25 = 1.5511210043330986e25
MATLAB_FACTORIAL_170 = 7.257415615307994e306

# The report line, character for character, at three amplitudes
REPORT_C5_1P5 = 'coherent state truncation lost 0.078014 of the norm.'
REPORT_C3_COMPLEX = 'coherent state truncation lost 0.028342 of the norm.'
REPORT_T4_ALPHA0 = 'coherent state truncation lost 0 of the norm.'

# The four grumble refusals and the one in the switch body, verbatim
NO_BAS = 'basis set information is missing, run basis() before calling this function.'
BAD_MODE = 'mode must be the index of a particle in sys.isotopes.'
NOT_BOSONIC = 'the specified particle is not a bosonic mode.'
BAD_ALPHA = 'alpha must be a finite complex scalar.'
BAD_FORMALISM = 'coherent states are only available in Zeeman formalisms.'


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def particle_system(isotopes=('C5',), formalism='zeeman-liouv'):
    """A system built the only supported way, through create() and basis().

    `coherent()` reads no part of `inter`, so an empty interaction structure is
    enough -- and `create()`'s "no inter.modes, zeros assumed" branch is exactly
    what the corpus's coherent-state caller does not exercise either.
    """

    spin_system = create({'magnet': 0.0, 'isotopes': list(isotopes), 'output': 'hush'}, {})

    return basis(spin_system, {'formalism': formalism, 'approximation': 'none'})


def captured(spin_system, mode, alpha):
    """Run coherent() and hand back both the state and everything it said."""

    sink = io.StringIO()
    spin_system['sys']['output'] = sink
    rho = coherent(spin_system, mode, alpha)

    return rho, sink.getvalue()


def dense(rho):
    """The state as a dense array, whichever of the two formalisms produced it."""

    return rho.toarray() if sps.issparse(rho) else np.asarray(rho)


def refused(spin_system, mode, alpha):
    """Call coherent() expecting a refusal, and hand back the message verbatim.

    The messages are compared with `==` rather than pytest's `match=`, which is a
    regex search: every one of the five is a MATLAB string that must survive
    character for character, trailing full stop included.
    """

    with pytest.raises(ValueError) as excinfo:
        coherent(spin_system, mode, alpha)

    return str(excinfo.value)


# ---------------------------------------------------------------------------
# The one caller in MATLAB Spinach
# ---------------------------------------------------------------------------


def test_the_shipping_caller_reproduces_matlab_element_for_element():
    """`resonator_decay.m`'s `coherent(spin_system,1,1.5)`, the only `coherent(` call in Spinach.

    Twenty-five numbers, all of them MATLAB R2025b's, on the system that example
    builds. This is the single strongest assertion in the file: it pins the
    amplitudes, the normalisation, the outer product, the column-major stretch
    and the sparse return type in one comparison.
    """

    spin_system = particle_system(['C5'], 'zeeman-liouv')
    rho = coherent(spin_system, 0, 1.5)

    assert sps.issparse(rho)
    assert rho.shape == (25, 1)
    assert rho.nnz == C5_LIOUV_NNZ

    assert dense(rho).ravel() == pytest.approx(CALLER_C5_LIOUV, abs=1e-15, rel=0)


def test_the_caller_is_addressed_by_a_zero_based_mode_index():
    """coherent.m takes a ONE-based particle index; `coherent` takes a zero-based one.

    `DIV: a5d78e758b932f9568729f`. MATLAB's `coherent(spin_system,1,1.5)` and
    `coherent(spin_system, 0, 1.5)` here are the same call, and index 1 is off
    the end of a one-particle system here where it is the only legal value there.
    """

    spin_system = particle_system(['C5'], 'zeeman-liouv')

    assert dense(coherent(spin_system, 0, 1.5)).ravel() == pytest.approx(CALLER_C5_LIOUV, abs=1e-15, rel=0)

    assert refused(spin_system, 1, 1.5) == BAD_MODE


# ---------------------------------------------------------------------------
# The two formalisms
# ---------------------------------------------------------------------------


def test_zeeman_hilb_returns_a_dense_square_density_matrix():
    """The `.m`'s `zeeman-hilb` case, `rho=full(rho)`. Dense on purpose, and NOT harmonised
    with the Liouville branch, which stays sparse."""

    spin_system = particle_system(['C3'], 'zeeman-hilb')
    rho = coherent(spin_system, 0, 0.7 + 0.4j)

    assert not sps.issparse(rho)
    assert isinstance(rho, np.ndarray)
    assert rho.shape == (3, 3)

    assert rho == pytest.approx(np.array(C3_HILB_COMPLEX), abs=1e-15, rel=0)


def test_zeeman_liouv_stretches_column_major_and_stays_sparse():
    """The `.m`'s `zeeman-liouv` case, `rho=rho(:)`. MATLAB stretches down columns; a `.ravel()`
    would stretch along rows and be silently wrong on any non-symmetric block.

    `KEEP: 43cd1492f1de677bdd7b78`.

    Checked against the Hilbert-space answer for the same system rather than
    against a second oracle dump, because that is the property at issue. The
    second system carries a complex amplitude on purpose: a coherent state is
    Hermitian but not symmetric, and only a non-symmetric matrix can tell the
    two stretchings apart at all.
    """

    hilb = coherent(particle_system(['V3', 'E'], 'zeeman-hilb'), 0, -0.6)
    liouv = coherent(particle_system(['V3', 'E'], 'zeeman-liouv'), 0, -0.6)

    assert sps.issparse(liouv)
    assert liouv.shape == (36, 1)
    assert liouv.nnz == V3_E_LIOUV_NNZ

    stretched = dense(liouv).ravel()

    assert stretched == pytest.approx(hilb.flatten(order='F'), abs=0, rel=0)
    assert stretched[:8] == pytest.approx(V3_E_LIOUV_HEAD, abs=1e-15, rel=0)

    hilb = coherent(particle_system(['C3'], 'zeeman-hilb'), 0, 0.7 + 0.4j)
    liouv = coherent(particle_system(['C3'], 'zeeman-liouv'), 0, 0.7 + 0.4j)
    stretched = dense(liouv).ravel()

    assert stretched == pytest.approx(hilb.flatten(order='F'), abs=0, rel=0)
    assert not np.allclose(stretched, hilb.flatten(order='C'))


def test_a_non_zeeman_formalism_is_refused():
    """The `otherwise` of the `.m`'s formalism switch: in the SWITCH BODY, not in grumble."""

    spin_system = particle_system(['C5'], 'sphten-liouv')

    assert refused(spin_system, 0, 1.5) == BAD_FORMALISM


def test_the_formalism_refusal_arrives_after_the_report_line():
    """`KEEP: 25076751df4554d08ddc68`. Hoisting the formalism test into _grumble
    would tidy the function and suppress a console line MATLAB prints, because
    the `.m` reports the lost weight before its formalism switch reaches its
    `otherwise`."""

    spin_system = particle_system(['C5'], 'sphten-liouv')
    sink = io.StringIO()
    spin_system['sys']['output'] = sink

    assert refused(spin_system, 0, 1.5) == BAD_FORMALISM
    assert REPORT_C5_1P5 in sink.getvalue()


# ---------------------------------------------------------------------------
# The Kronecker product
# ---------------------------------------------------------------------------


def test_the_other_particles_get_unit_operators_not_projectors():
    """The `.m` krons in `speye(mults(n))` for every other particle, so the trace
    is the product of the other particles' multiplicities rather than one.

    This is what the header means by "with unit operators on all other
    particles", and it is the difference between a state you can hand to a
    propagator unchanged and one that is silently 2x too large.
    """

    rho = coherent(particle_system(['E', 'C3'], 'zeeman-hilb'), 1, 1.0)

    assert rho.shape == (6, 6)
    assert np.trace(rho) == pytest.approx(E_C3_HILB_TRACE, abs=1e-15, rel=0)
    assert np.count_nonzero(rho) == E_C3_HILB_NNZ
    assert rho[0] == pytest.approx(E_C3_HILB_ROW0, abs=1e-15, rel=0)


def test_the_mode_block_lands_in_its_own_slot_whichever_side_it_is_on():
    """The `.m`'s Kronecker loop walks the particles in ASCENDING order and krons
    on the right, so the mode's block sits where the mode sits.

    Two systems that differ only in which particle is bosonic, each checked
    against MATLAB: {'E','C3'} gives kron(eye(2), rho_mode) -- block diagonal in
    2x2 blocks of the mode -- and {'V3','E'} gives kron(rho_mode, eye(2)).
    """

    mode_second = coherent(particle_system(['E', 'C3'], 'zeeman-hilb'), 1, 1.0)
    mode_first = coherent(particle_system(['V3', 'E'], 'zeeman-hilb'), 0, -0.6)

    # kron(eye(2), block): the top-right 3x3 quadrant is empty
    assert np.count_nonzero(mode_second[0:3, 3:6]) == 0
    assert mode_second[0:3, 0:3] == pytest.approx(mode_second[3:6, 3:6], abs=0, rel=0)

    # kron(block, eye(2)): every 2x2 tile is a multiple of the identity
    for j in range(3):
        for k in range(3):
            tile = mode_first[2 * j : 2 * j + 2, 2 * k : 2 * k + 2]
            assert tile[0, 1] == 0.0 and tile[1, 0] == 0.0
            assert tile[0, 0] == tile[1, 1]

    assert mode_first.flatten(order='F')[:8] == pytest.approx(V3_E_LIOUV_HEAD, abs=1e-15, rel=0)


def test_a_mode_in_the_middle_of_three_particles():
    """The Kronecker loop with a particle on each side of the mode, complex alpha."""

    rho = coherent(particle_system(['E', 'C3', 'E'], 'zeeman-hilb'), 1, 0.25 - 1.1j)

    assert rho.shape == (12, 12)
    assert np.count_nonzero(rho) == E_C3_E_NNZ
    assert np.trace(rho) == pytest.approx(E_C3_E_TRACE, abs=1e-15, rel=0)
    assert rho[0, 2] == pytest.approx(E_C3_E_02, abs=1e-15, rel=0)


# ---------------------------------------------------------------------------
# The amplitudes
# ---------------------------------------------------------------------------


def test_the_outer_product_does_not_conjugate_the_left_factor():
    """The `.m` builds the mode block as `amps.'*conj(amps)`, and `.'` does NOT conjugate.

    Writing `amps'*amps` instead flips the sign of every off-diagonal imaginary
    part, which leaves the trace, the norm and every real part untouched -- so
    only an off-diagonal complex element can catch it.
    """

    rho = coherent(particle_system(['C3'], 'zeeman-hilb'), 0, 0.7 + 0.4j)

    assert rho[0, 1] == pytest.approx(C3_HILB_COMPLEX[0][1], abs=1e-15, rel=0)
    assert rho[0, 1].imag < 0
    assert rho[1, 0] == pytest.approx(np.conj(rho[0, 1]), abs=0, rel=0)


def test_hermiticity_and_unit_trace_hold_only_to_rounding_on_both_sides():
    """`ishermitian(rho)` is 0 in MATLAB R2025b and the trace is 0.99999999999999989.

    An assertion of exact Hermiticity or of an exact unit trace would fail on
    both implementations, so this pins the tolerance instead of the ideal.
    """

    rho = coherent(particle_system(['C3'], 'zeeman-hilb'), 0, 0.7 + 0.4j)

    assert not np.array_equal(rho, rho.conj().T)
    assert np.max(np.abs(rho - rho.conj().T)) < 1e-15

    assert np.trace(rho) != 1.0
    assert np.trace(rho) == pytest.approx(1.0, abs=1e-14, rel=0)


def test_a_zero_amplitude_gives_the_fock_vacuum_projector():
    """alpha=0 makes amps [1 0 0 ...], so rho is |0><0| and nothing is lost."""

    spin_system = particle_system(['T4'], 'zeeman-hilb')
    rho, said = captured(spin_system, 0, 0)

    assert rho.shape == (4, 4)
    assert np.count_nonzero(rho) == 1
    assert rho[0, 0] == 1.0
    assert REPORT_T4_ALPHA0 in said

    liouv, _ = captured(particle_system(['C3'], 'zeeman-liouv'), 0, 0)
    assert liouv.nnz == C3_LIOUV_ALPHA0_NNZ


def test_the_deepest_truncation_in_the_examples():
    """`optomech_sideband.m` declares a V11. Eleven levels, alpha=2."""

    rho = coherent(particle_system(['V11'], 'zeeman-hilb'), 0, 2.0)

    assert rho.shape == (11, 11)
    assert rho[0, 0] == pytest.approx(V11_00, abs=1e-15, rel=0)
    assert rho[0, 10] == pytest.approx(V11_010, abs=1e-15, rel=0)
    assert rho[10, 10] == pytest.approx(V11_1010, abs=1e-15, rel=0)


def test_the_factorial_is_a_running_product_and_not_a_gamma_function():
    """`DIV: bfd994d7e8357320d60f10`. MATLAB's `factorial` agrees exactly with a running product.

    `scipy.special.factorial` evaluates `gamma(n+1)` instead and is two ULP out
    at 25 and at 170 against MATLAB R2025b, both shown below. The expression in
    coherent.py is the cumprod, so it agrees exactly, and it overflows to Inf
    at 171.
    """

    import scipy.special as special

    facts = np.cumprod(np.concatenate(([1.0], np.arange(1.0, 171.0))))

    assert facts[25] == MATLAB_FACTORIAL_25
    assert facts[170] == MATLAB_FACTORIAL_170
    assert special.factorial(25) != MATLAB_FACTORIAL_25
    assert special.factorial(170) != MATLAB_FACTORIAL_170

    with np.errstate(over='ignore'):
        assert np.isinf(np.cumprod(np.concatenate(([1.0], np.arange(1.0, 172.0))))[171])


def test_the_running_product_is_the_one_coherent_itself_uses():
    """`DIV: bfd994d7e8357320d60f10`, pinned in coherent()'s OWN output.

    The test above proves a property of numpy against scipy and never calls
    coherent(), so a `scipy.special.factorial` in coherent.py would leave it
    green. This one compares the returned state against both spellings.

    The discriminating regime has to be chosen rather than assumed. The two
    factorials part company at n = 25, but on a `C26` mode at `alpha = 1` the
    25th Fock amplitude is ~2.5e-13 and the 2-ULP difference is annihilated by
    the normalisation -- both spellings give a bit-identical state. It
    becomes observable once the Poisson peak sits ON the divergent index: at
    `alpha = 5` the distribution peaks at `n = alpha^2 = 25`, and a `C30` mode
    then carries the difference into 59 elements of rho.
    """

    import scipy.special as special

    nlev, alpha = 30, 5.0
    spin_system = particle_system(['C30'], 'zeeman-hilb')
    assert int(spin_system['comp']['mults'][0]) == nlev

    def state_from(facts):
        amps = np.power(np.float64(alpha), np.arange(nlev)) / np.sqrt(facts)
        amps = amps / np.linalg.norm(amps, 2)
        return np.outer(amps, np.conj(amps))

    running_product = state_from(np.cumprod(np.concatenate(([1.0], np.arange(1.0, nlev)))))
    gamma_function = state_from(special.factorial(np.arange(nlev)))

    # The premise: the two spellings really are distinguishable on this system
    assert np.count_nonzero(running_product != gamma_function) == 59

    rho = dense(coherent(spin_system, 0, alpha))

    assert np.array_equal(rho, running_product)
    assert not np.array_equal(rho, gamma_function)


def test_a_logical_mode_is_refused_where_the_index_it_aliases_would_be_legal():
    """`DIV: a7666456fd27c1450f4074`'s `bool` exclusion, on a system that can see it.

    The parametrized refusal test above passes `True` against a one-particle
    `C5` system, where `int(True) == 1` is out of range anyway -- so the RANGE
    test fires and the `isinstance(mode, bool)` clause is never reached there.

    Here particle 1 is a bosonic mode, so `True` would be a perfectly legal
    index if it were allowed to decay to `1`. MATLAB refuses it because
    `isnumeric(true)` is FALSE, and so must `coherent`.
    """

    spin_system = particle_system(['E', 'C3'], 'zeeman-hilb')

    assert spin_system['comp']['types'][1] == 'C'
    assert coherent(spin_system, 1, 1.5).shape == (6, 6)
    assert refused(spin_system, True, 1.5) == BAD_MODE


def test_a_real_amplitude_gives_a_real_state_and_a_complex_one_does_not():
    """`DIV: 4724043cb98b1f3e05a67e`'s `iscomplexobj` branch, which reads the
    DTYPE and not the value -- exactly as MATLAB's `complex(1,0)` stays complex.

    Promoting unconditionally would double the memory of every state built from
    a real amplitude, which is the shipping caller's own case.
    """

    spin_system = particle_system(['C5'], 'zeeman-hilb')

    assert coherent(spin_system, 0, 1.5).dtype == np.float64
    assert coherent(spin_system, 0, 2).dtype == np.float64
    assert coherent(spin_system, 0, 0.7 + 0.4j).dtype == np.complex128
    assert coherent(spin_system, 0, complex(1.5, 0.0)).dtype == np.complex128


# ---------------------------------------------------------------------------
# The report line
# ---------------------------------------------------------------------------


def test_the_report_line_is_the_string_the_dot_m_writes():
    """The `.m`'s report line, character for character against MATLAB R2025b.

    `DIV: 77bd88c0c932eabba62550`. The `.m` formats with `num2str(x,'%0.5g')`,
    and this package's `num2str` refuses format strings, so `coherent` passes the
    precision as an integer instead. Character-identical on both amplitudes below.
    """

    _, said = captured(particle_system(['C5'], 'zeeman-liouv'), 0, 1.5)
    assert REPORT_C5_1P5 in said

    _, said = captured(particle_system(['C3'], 'zeeman-hilb'), 0, 0.7 + 0.4j)
    assert REPORT_C3_COMPLEX in said


def test_the_lost_weight_is_measured_before_the_state_is_normalised():
    """The lost weight is computed BEFORE the amplitudes are normalised, and the order is what is reported.

    After normalisation `sum(abs(amps).^2)` is exactly 1 and the expression
    collapses to `1 - exp(-|alpha|^2)`, which for alpha=1.5 is 0.8946 -- an order
    of magnitude away from 0.078014, so the reordering is visible in the console
    text rather than hiding in the last digits.
    """

    _, said = captured(particle_system(['C5'], 'zeeman-liouv'), 0, 1.5)

    assert REPORT_C5_1P5 in said
    assert num2str(1 - np.exp(-(1.5**2)), 5) == '0.8946'
    assert '0.8946' not in said


# ---------------------------------------------------------------------------
# grumble
# ---------------------------------------------------------------------------


def test_a_system_that_has_not_been_through_basis_is_refused():
    """The `.m`'s `isfield(spin_system,'bas')`, the only field grumble checks for existence."""

    spin_system = particle_system(['C5'], 'zeeman-liouv')
    del spin_system['bas']

    assert refused(spin_system, 0, 1.5) == NO_BAS


@pytest.mark.parametrize('mode', [-1, 1, 0.5, True, 'C', None, np.array([0, 1]), 1 + 0j])
def test_a_mode_that_is_not_a_particle_index_is_refused(mode):
    """The `.m`'s mode test, six conditions in one `if`.

    `DIV: a7666456fd27c1450f4074`.
    `True` is in the list because MATLAB's `isnumeric(true)` is FALSE,
    so a logical mode is refused there -- while Python's `bool` is a subclass of
    `int` and would sail through an `isinstance` test that did not exclude it.
    """

    spin_system = particle_system(['C5'], 'zeeman-liouv')

    assert refused(spin_system, mode, 1.5) == BAD_MODE


def test_an_integral_float_is_accepted_as_a_mode_index():
    """The `.m`'s `mod(mode,1)~=0` exists so that a double 1.0 is legal.

    MATLAB has no integer type by default, so refusing floats outright would
    make that guard dead code and refuse an input MATLAB accepts:
    `coherent(ss,1.0,1.5)` returns a 5x5 there.
    """

    spin_system = particle_system(['C5'], 'zeeman-liouv')

    assert dense(coherent(spin_system, 0.0, 1.5)).ravel() == pytest.approx(CALLER_C5_LIOUV, abs=1e-15, rel=0)


@pytest.mark.parametrize('isotope', ['C3', 'V3', 'T3'])
def test_all_three_bosonic_particle_types_are_accepted(isotope):
    """The `.m`'s `ismember(types{mode},{'C','V','T'})` -- cavity, vibration
    and transmon."""

    rho = coherent(particle_system([isotope], 'zeeman-hilb'), 0, 1.0)

    assert rho.shape == (3, 3)


def test_a_particle_that_is_not_a_bosonic_mode_is_refused():
    """The `.m`'s bosonic-type test. The message names the particle, not the index."""

    spin_system = particle_system(['E'], 'zeeman-hilb')

    assert refused(spin_system, 0, 1.5) == NOT_BOSONIC


@pytest.mark.parametrize(
    'alpha',
    [[1, 2], np.array([1.0, 2.0]), complex(1, np.inf), np.inf, np.nan, True, 'x', None],
)
def test_an_amplitude_that_is_not_a_finite_complex_scalar_is_refused(alpha):
    """The `.m`'s `alpha` test: numeric, scalar and finite.

    `complex(1,Inf)` is in the list because MATLAB's `isfinite` on a complex
    number tests BOTH parts -- `isfinite(complex(1,Inf))` is 0 -- and a check
    of the real part alone would accept it.
    """

    spin_system = particle_system(['C5'], 'zeeman-liouv')

    assert refused(spin_system, 0, alpha) == BAD_ALPHA


def test_the_grumble_conditions_fire_in_the_dot_m_order():
    """The `.m`'s grumble order: bas, then mode, then type, then alpha.

    A system with a bad mode index AND a bad alpha must complain about the mode,
    because otherwise the type check three lines below would index out of range.
    """

    spin_system = particle_system(['E'], 'zeeman-hilb')

    assert refused(spin_system, 7, np.inf) == BAD_MODE
    assert refused(spin_system, 0, np.inf) == NOT_BOSONIC


# ---------------------------------------------------------------------------
# The amplitude's TYPE, which is a question only Python can ask
# ---------------------------------------------------------------------------

# coherent(spin_system,1,2) on a hand-built {'C70'}, zeeman-hilb: rho(61:70,1),
# which is amps(k)/norm(amps). The int64 powers 2**k wrap at k = 63, so this
# window brackets the wrap on both sides
C70_ALPHA2_COL1_TAIL = [
    2.314911473948673e-25,
    5.9278808489049917e-26,
    1.5056832413058619e-26,
    3.793965152126635e-27,
    9.4849128803165874e-28,
    2.3529173034236651e-28,
    5.7924819805898006e-29,
    1.4153286100251328e-29,
    3.4326760906424982e-30,
    8.264912790782408e-31,
]
C70_ALPHA2_COL1_HEAD = 0.018315638888734182

# The same mode at a NON-integral amplitude, which the int64 path never sees
C70_ALPHA2P5_00 = 0.0019304541362277095
C70_ALPHA2P5_6969 = 9.2912402308930176e-47

# MATLAB R2025b factorial(n) at the top of the range the seventy-level case
# uses. 22! is the last one a double holds exactly, so these three are where a
# different accumulation order would show first
MATLAB_FACTORIAL_23 = 2.5852016738884978e22
MATLAB_FACTORIAL_66 = 5.4434493907744307e92
MATLAB_FACTORIAL_69 = 1.711224524281413e98


def test_an_integral_amplitude_is_computed_in_double_precision():
    """`DIV: 4724043cb98b1f3e05a67e`. MATLAB has no integer literal; Python does.

    `np.power` is typed by its operands, so `np.power(2, np.arange(70))` is
    computed in `int64` and wraps at 2^63 with no warning and no exception. Left
    unpromoted, `coherent(spin_system, 0, 2)` on a seventy-level mode returns
    amplitude 63 with the WRONG SIGN and amplitudes 64 through 69 as exactly
    zero, against MATLAB's 9.48e-28 down to 8.26e-31 -- seven wrong numbers and a
    plausible-looking report line.

    The three spellings below are one call in MATLAB and must be one here.
    """

    spin_system = particle_system(['C70'], 'zeeman-hilb')

    reference = coherent(spin_system, 0, 2.0)

    for spelling in (2, np.int64(2), np.float64(2.0)):
        rho = coherent(spin_system, 0, spelling)

        # Bit-identical, not merely close: a double is a double however spelled
        assert np.array_equal(rho, reference), spelling

    column = np.real(reference[:, 0])

    assert column[0] == pytest.approx(C70_ALPHA2_COL1_HEAD, abs=0, rel=1e-15)
    assert column[60:70] == pytest.approx(C70_ALPHA2_COL1_TAIL, abs=0, rel=1e-15)

    # An int64 wraparound zeroes these, and the head of the column, where the
    # weight is, does not show it
    assert np.all(column[63:70] > 0.0)


def test_a_non_integral_amplitude_was_never_at_risk_and_still_agrees():
    """The control for the test above: `2.5` is a float in both languages.

    Same mode, same depth, same code path apart from the promotion, so a
    regression that broke the promotion itself would leave this one passing --
    which is why both are here.
    """

    rho = coherent(particle_system(['C70'], 'zeeman-hilb'), 0, 2.5)

    assert rho[0, 0] == pytest.approx(C70_ALPHA2P5_00, abs=0, rel=1e-15)
    assert rho[69, 69] == pytest.approx(C70_ALPHA2P5_6969, abs=0, rel=1e-15)


def test_the_running_product_still_matches_at_the_top_of_a_seventy_level_mode():
    """`DIV: bfd994d7e8357320d60f10`, extended past the three points above.

    MATLAB's whole `factorial(0:69)` is recorded on the seventy-level mode, and
    `np.cumprod` reproduces every one of the seventy exactly -- including the
    forty-seven past 22!, which is the last factorial a double holds exactly and
    therefore the point beyond which a different accumulation order would start
    to show. Three of them are pinned here; the rest are pinned transitively by
    the amplitude comparison above, which divides by `sqrt(facts[k])` at every
    one of the seventy indices and still agrees to `rel=1e-15`.
    """

    facts = np.cumprod(np.concatenate(([1.0], np.arange(1.0, 70.0))))

    assert facts[23] == MATLAB_FACTORIAL_23
    assert facts[66] == MATLAB_FACTORIAL_66
    assert facts[69] == MATLAB_FACTORIAL_69
