"""Tests for kernel/utilities/rlx_modes.py.

This file covers what belongs to `rlx_modes()` itself and to nothing else: the
three `grumble` refusals, the two report lines, the zero-frequency refusal, the
`nbar = 0` else branch and its consequences, and the at-cutoff trap where
`rlx_modes` and MATLAB genuinely part company.

It deliberately does NOT re-test the assembled GKSL superoperator against the
`.m` expression or against the MATLAB oracle element by element. That is
`tests/kernel/test_relaxation.py`'s job, because what that proves is that
`relaxation` routes a system THROUGH this function correctly, and it would
prove nothing extra if repeated here.

Every expectation below is read off `rlx_modes.m` and then confirmed against
MATLAB R2025b; each MATLAB figure is marked at its constant.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create, num2str, rlx_modes
from spintropy.kernel.utilities import rlx_modes as rlx_modes_module

# The mode of resonator_decay.m, the one shipping example that reaches this function
MODE_FRQ = 6.02e9
LIFETIME = 10e-9
TEMPERATURE = 0.050
PURE_T2 = 5e-6

# The occupation number, spelled as resonator_decay.m spells it
N_EQ = 1 / (np.exp(6.62607015e-34 * MODE_FRQ / (1.380649e-23 * TEMPERATURE)) - 1)

# create() subtracts the two-level coherence floor from the reciprocal
T2_TIME = 1 / (1 / PURE_T2 + (1 + 2 * N_EQ) / (2 * LIFETIME))

# The default inter_cutoff, in Hz; every use of it here is 2*pi*it, rad/s
INTER_CUTOFF = 1e-10

# MATLAB R2025b, nnz(rlx_modes(spin_system)) on the four systems below
MATLAB_NNZ_DAMPED_AND_DEPHASED = 57
MATLAB_NNZ_DEPHASED_ONLY = 6
MATLAB_NNZ_DAMPED_AT_ZERO_T = 12
MATLAB_NNZ_UNDISSIPATIVE = 0

# MATLAB R2025b at phys_frq == 2*pi*inter_cutoff exactly, on the C3 system; rlx_modes
# does not reproduce these, as the two at-cutoff tests below explain
MATLAB_AT_CUTOFF_NNZ = 81
MATLAB_AT_CUTOFF_INF = 7
MATLAB_AT_CUTOFF_NAN = 74


def mode_system(
    isotopes=('C5',),
    frqs=(MODE_FRQ,),
    lifetimes=None,
    t2_times=None,
    temperature=TEMPERATURE,
    formalism='zeeman-liouv',
):
    """A bosonic system built the only supported way, through create() and basis().

    A hand-written dict would bypass the 42 grumble conditions and the whole of
    create()'s absorption arithmetic -- the 2*pi scaling, the three equivalent
    damping spellings, the coherence-time floor -- and would then be asserting
    against a structure no user can produce.
    """

    modes = {'frqs': list(frqs)}
    if lifetimes is not None:
        modes['lifetimes'] = list(lifetimes)
    if t2_times is not None:
        modes['t2_times'] = list(t2_times)

    spin_system = create(
        {'magnet': 0.0, 'isotopes': list(isotopes), 'output': 'hush'},
        {'modes': modes, 'temperature': temperature},
    )

    return basis(spin_system, {'formalism': formalism, 'approximation': 'none'})


def resonator(formalism='zeeman-liouv'):
    """resonator_decay.m's system: damped and dephased, finite nbar."""

    return mode_system(lifetimes=[LIFETIME], t2_times=[T2_TIME], formalism=formalism)


def captured(spin_system):
    """Run rlx_modes and hand back both the superoperator and everything it said."""

    sink = io.StringIO()
    spin_system['sys']['output'] = sink
    matrix = rlx_modes(spin_system)

    return matrix, sink.getvalue()


# ---------------------------------------------------------------------------
# grumble
# ---------------------------------------------------------------------------


def test_a_system_without_modes_is_refused():
    """The first of the three grumble checks, and the only one relaxation() screens for."""

    spin_system = create({'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}, {})
    spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})

    with pytest.raises(ValueError, match='^bosonic mode information is missing from the spin_system structure\\.$'):
        rlx_modes(spin_system)


def test_hilbert_space_is_refused_here_even_though_relaxation_only_warns():
    """The Liouville-space check, and it is unreachable from relaxation() by design.

    relaxation.m downgrades exactly this case to a WARNING and clears
    boson_terms, so the call is never made. The check exists for a direct caller,
    which is what this test is, and the two behaviours must not be conflated:
    raising from relaxation() would abort runs MATLAB completes.
    """

    spin_system = resonator(formalism='zeeman-hilb')

    with pytest.raises(ValueError, match='^bosonic mode dissipators are only available in Liouville space\\.$'):
        rlx_modes(spin_system)


def test_a_missing_temperature_is_refused():
    """The temperature check. create() always writes rlx.temperature, so only a direct caller sees this.

    The field is deleted rather than withheld because there is no route through
    create() that omits it -- which is why the check belongs in grumble and is
    not left to the body's `temperature>0` comparison.
    """

    spin_system = resonator()
    del spin_system['rlx']['temperature']

    with pytest.raises(ValueError, match='^temperature information is missing from the spin_system structure\\.$'):
        rlx_modes(spin_system)


# ---------------------------------------------------------------------------
# The two report lines
# ---------------------------------------------------------------------------


def test_both_report_lines_are_the_strings_the_dot_m_writes():
    """The two report lines, character for character against MATLAB R2025b.

    Three things are pinned at once, and each is easy to get wrong:
    the mode index is ONE-based where the Python loop is zero-based; the physical
    frequency is divided by 2*pi but kappa and gamma_phi are NOT, unlike
    summary_modes which divides both; and the numbers go through num2str rather
    than an f-string.
    """

    matrix, said = captured(resonator())

    assert 'bosonic mode 1: thermal occupation from a physical frequency of 6020000000 Hz, nbar = 0.0031036' in said
    assert 'bosonic mode 1: kappa = 100000000 s^-1, gamma_phi = 200000 s^-1, nbar = 0.0031036' in said
    assert matrix.nnz == MATLAB_NNZ_DAMPED_AND_DEPHASED


def test_the_rates_are_reported_in_raw_angular_units():
    """The half of the line above that a stray 2*pi would silently corrupt.

    kappa comes from 1/lifetimes with no 2*pi and gamma_phi from 1/t2_times minus
    the coherence floor, so both are already s^-1 and printing them divided would
    be wrong by 6.28 in a message a user reads as a rate.
    """

    spin_system = resonator()

    assert spin_system['inter']['modes']['damp'][0] == pytest.approx(1 / LIFETIME, rel=1e-15)
    assert spin_system['inter']['modes']['dephase'][0] == pytest.approx(1 / PURE_T2, rel=1e-12)

    _, said = captured(spin_system)

    assert 'kappa = 100000000 s^-1' in said
    assert 'gamma_phi = 200000 s^-1' in said


def test_only_the_rate_line_is_printed_when_the_mode_is_not_damped():
    """The `nbar = 0` else branch prints nothing of its own.

    A dephased but undamped mode never needs an occupation number, so the thermal
    line must be absent -- and nbar must nevertheless appear as 0 in the rate
    line, because that line is outside the branch. MATLAB: nnz = 6.
    """

    spin_system = mode_system(isotopes=['C3'], t2_times=[PURE_T2])
    assert spin_system['inter']['modes']['damp'][0] == 0

    matrix, said = captured(spin_system)

    assert 'thermal occupation from a physical frequency' not in said
    assert 'bosonic mode 1: kappa = 0 s^-1, gamma_phi = 200000 s^-1, nbar = 0' in said
    assert matrix.nnz == MATLAB_NNZ_DEPHASED_ONLY


def test_an_undissipative_mode_is_skipped_entirely():
    """The `.m`'s `continue`: neither channel declared means not one word and not one term.

    The mode is present, create() has built its ladder and mprealloc has sized
    the superoperator, so the shape is right and the content is empty. MATLAB:
    nnz = 0 at 9x9.
    """

    spin_system = mode_system(isotopes=['C3'])

    matrix, said = captured(spin_system)

    assert matrix.shape == (9, 9)
    assert matrix.nnz == MATLAB_NNZ_UNDISSIPATIVE
    assert 'bosonic mode' not in said


# ---------------------------------------------------------------------------
# The zero-frequency refusal
# ---------------------------------------------------------------------------


def test_a_zero_frequency_damped_mode_is_refused():
    """Below 2*pi*inter_cutoff the occupation number is undefined and the run stops.

    This is the FATAL sense of a tolerance that create.py uses as an inclusion
    mask: the identical system completes create() silently with nbar = 0, and
    only rlx_modes objects. Both sites carry KEEP: dd58508d9a578847b8110c.
    """

    spin_system = mode_system(isotopes=['C3'], frqs=[1e-11], lifetimes=[1e-8], temperature=1.0)

    with pytest.raises(
        ValueError,
        match='^thermal occupation of zero-frequency mode 1 is undefined, supply the laboratory frame frequency\\.$',
    ):
        rlx_modes(spin_system)


def test_the_refusal_names_the_mode_one_based():
    """The same message from the second of two modes, which is what catches an off-by-one.

    With a single mode `num2str(k)` in MATLAB and `num2str(k + 1)` in Python
    both render '1', and a zero-based index passes by accident. Here MATLAB says
    'mode 2' and a zero-based index would say 'mode 1'.
    """

    spin_system = mode_system(isotopes=['C3', 'C3'], frqs=[MODE_FRQ, 1e-11], lifetimes=[1e-8, 1e-8], temperature=1.0)

    with pytest.raises(ValueError, match='zero-frequency mode 2 is undefined'):
        rlx_modes(spin_system)


def test_zero_temperature_short_circuits_before_the_cutoff_test_is_reached():
    """The `kappa>0 && temperature>0` guard -- and this is why spin_cavity_purcell_effect.m runs at all.

    That roster example declares `inter.modes.frqs={[] 0}` with `linewidths`, so
    its cavity is damped and sits at zero physical frequency: precisely the shape
    the test above refuses. It survives only because it also sets
    `inter.temperature=0`, which makes the `kappa>0 && temperature>0` guard false
    and skips the whole branch, cutoff test included.

    Reordering the two conjuncts, or hoisting the cutoff test out of the branch,
    breaks a shipped example. The line carries KEEP: eaf4a5a3c927e44cf85c28.
    MATLAB on the reproducer below: no error, nnz = 12.
    """

    spin_system = mode_system(isotopes=['C3'], frqs=[1e-11], lifetimes=[1e-8], temperature=0)

    matrix, said = captured(spin_system)

    assert matrix.nnz == MATLAB_NNZ_DAMPED_AT_ZERO_T
    assert 'bosonic mode 1: kappa = 100000000 s^-1, gamma_phi = 0 s^-1, nbar = 0' in said
    assert 'thermal occupation from a physical frequency' not in said


def test_the_heating_operators_are_never_built_at_zero_temperature(monkeypatch):
    """The `.m`'s `if nbar>0` around the heating term is an optimisation upstream relies on, not a zero guard.

    At T <= 0 -- the whole Purcell corpus case -- the two 'AC' superoperators are
    never constructed at all. Multiplying them by a zero prefactor would give the
    same matrix and cost two operator() builds per mode per call, so the branch
    is observable only by watching what gets asked for.
    """

    cold = mode_system(isotopes=['C3'], lifetimes=[1e-8], temperature=0)
    warm = mode_system(isotopes=['C3'], lifetimes=[1e-8], temperature=TEMPERATURE)

    requested = []
    real_operator = rlx_modes_module.operator

    def spy(spin_system, operators, spins, operator_type):
        requested.append(operators[0])
        return real_operator(spin_system, operators, spins, operator_type)

    monkeypatch.setattr(rlx_modes_module, 'operator', spy)

    rlx_modes(cold)
    assert requested == ['A', 'A', 'C', 'C', 'N', 'N']

    requested.clear()
    rlx_modes(warm)
    assert requested == ['A', 'A', 'C', 'C', 'N', 'N', 'AC', 'AC']


# ---------------------------------------------------------------------------
# The at-cutoff trap, where rlx_modes and MATLAB genuinely differ
# ---------------------------------------------------------------------------


def test_at_the_cutoff_the_occupation_is_infinite_and_nothing_is_raised():
    """The zero-frequency refusal's strict `<` is false at exactly 2*pi*inter_cutoff, so it does not fire.

    The Bose factor is then 4.7992430733662211e-21, exp(beta)-1 cancels to
    exactly 0.0 in double precision, and nbar is Inf. Both sides agree to the last
    bit on every quantity up to and including that: measured in MATLAB R2025b,
    phys_frq and 2*pi*inter_cutoff are both 6.2831853071795868e-10,
    `phys_frq < cutoff` is 0, and nbar is Inf.

    num2str rather than an f-string is what makes the report line match: MATLAB
    prints 'Inf' and f'{np.inf}' prints 'inf'.
    """

    spin_system = mode_system(isotopes=['C3'], frqs=[INTER_CUTOFF], lifetimes=[1e-8], temperature=1.0)

    phys_frq = abs(spin_system['inter']['modes']['frqs'][0])
    cutoff = 2 * np.pi * spin_system['tols']['inter_cutoff']
    assert phys_frq == cutoff, 'the fixture no longer sits exactly on the cutoff, so this proves nothing'

    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        _, said = captured(spin_system)

    assert 'thermal occupation from a physical frequency of 1e-10 Hz, nbar = Inf' in said
    assert 'kappa = 100000000 s^-1, gamma_phi = 0 s^-1, nbar = Inf' in said


def test_at_the_cutoff_the_superoperator_diverges_from_matlab_and_is_expected_to():
    """DIVERGENCE, deliberate and unfixable: `Inf * <sparse>` does not mean the same thing.

    MATLAB propagates the scalar into every element of a sparse matrix, so Inf*0
    becomes NaN and the result densifies -- measured, 9x9 with nnz = 81, 7 Inf,
    74 NaN and no finite non-zero. scipy scales the stored data only and leaves
    the 64 structural zeros alone, so `rlx_modes` returns 17 stored entries. numpy's
    DENSE multiply agrees with MATLAB exactly; only the sparse one does not.

    Reproducing MATLAB would mean densifying every mode dissipator on every run
    -- a full dense allocation on every correct simulation, to reproduce a
    garbage matrix in an incorrect one. That trade is refused, so this test
    asserts the PYTHON behaviour on purpose.
    """

    spin_system = mode_system(isotopes=['C3'], frqs=[INTER_CUTOFF], lifetimes=[1e-8], temperature=1.0)

    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        matrix = rlx_modes(spin_system)

    assert sps.issparse(matrix)
    assert matrix.shape == (9, 9)

    dense = np.asarray(matrix.todense())

    # What rlx_modes does
    assert matrix.nnz == 17
    assert int(np.count_nonzero(dense == 0)) == 64
    assert int(np.count_nonzero(np.isfinite(dense) & (dense != 0))) == 0
    assert int(np.count_nonzero(np.isinf(dense.real))) == 16
    assert int(np.count_nonzero(np.isnan(dense.imag))) == 17

    # What MATLAB does, recorded so the gap stays a measured number
    assert MATLAB_AT_CUTOFF_NNZ == dense.size
    assert MATLAB_AT_CUTOFF_INF + MATLAB_AT_CUTOFF_NAN == dense.size
    assert matrix.nnz < MATLAB_AT_CUTOFF_NNZ


def test_one_ulp_below_the_cutoff_the_refusal_fires_again():
    """The two tests above sit on either side of a strict `<`, and this pins which side is which.

    One ULP below the cutoff must raise; exactly on it must not. Without this the
    pair would still pass if the comparison were `<=`, which would take the
    Purcell example's mode from a silent Inf into a hard error.
    """

    spin_system = mode_system(
        isotopes=['C3'], frqs=[np.nextafter(INTER_CUTOFF, 0.0)], lifetimes=[1e-8], temperature=1.0
    )
    assert abs(spin_system['inter']['modes']['frqs'][0]) < 2 * np.pi * spin_system['tols']['inter_cutoff']

    with pytest.raises(ValueError, match='zero-frequency mode 1 is undefined'):
        rlx_modes(spin_system)


# ---------------------------------------------------------------------------
# The physical frequency and the Bose factor
# ---------------------------------------------------------------------------


def test_the_occupation_is_bose_einstein_at_the_physical_frequency():
    """The Bose factor, checked against the closed form rather than against `rlx_modes`.

    nbar reaches the answer only through the cooling and heating prefactors, so it
    is read back out of the report line -- which is also what a user sees -- and
    compared with 1/(exp(hbar*w/(k*T))-1) built from the tolerances the .m reads.
    """

    spin_system = resonator()
    tols = spin_system['tols']
    phys_frq = abs(spin_system['inter']['modes']['frqs'][0])
    expected = 1 / (np.exp(tols['hbar'] * phys_frq / (tols['kbol'] * TEMPERATURE)) - 1)

    _, said = captured(spin_system)

    assert expected == pytest.approx(N_EQ, rel=1e-14)
    assert 'nbar = ' + num2str(expected) in said


def test_the_reported_frequency_is_the_declared_one_in_hertz():
    """`abs(frqs)` with no carrier, printed back divided by 2*pi.

    create() multiplies the user's Hz into rad/s on the way in, so a body that
    forgot the division would print 3.78e10 where MATLAB prints 6020000000, and
    one that took the rad/s value as physical would compute an nbar 2*pi too
    small.
    """

    _, said = captured(resonator())

    assert 'physical frequency of 6020000000 Hz' in said


def test_a_second_mode_is_reported_and_dissipated_on_its_own_terms():
    """The loop over modes runs once per mode, and each carries its own kappa, gphi and nbar.

    The two modes here differ in frequency and in damping rate, so a body that
    hoisted either out of the loop would collapse them onto one value.
    """

    spin_system = mode_system(
        isotopes=['C3', 'C3'],
        frqs=[MODE_FRQ, 2 * MODE_FRQ],
        lifetimes=[LIFETIME, 2 * LIFETIME],
        temperature=TEMPERATURE,
    )

    matrix, said = captured(spin_system)

    assert 'bosonic mode 1: kappa = 100000000 s^-1' in said
    assert 'bosonic mode 2: kappa = 50000000 s^-1' in said
    assert 'physical frequency of 6020000000 Hz' in said
    assert 'physical frequency of 12040000000 Hz' in said
    assert matrix.nnz > 0
