"""Tests for the bosonic mode edits to kernel/relaxation.py.

Four parts of `relaxation.m`, only one of them about dissipators, are what
makes a system whose only relaxation is a leaky cavity work at all:

- it detects a dissipative mode, and its early return requires that there be
  none, so an empty `rlx.theories` does not mean "return zero";
- it makes mode dissipation outside Liouville space a WARNING rather than a
  refusal of the run;
- it adds `rlx_modes()` AFTER the `keep` switch, the `dfs` cast and
  `thermalize()`, which is what makes the mode dissipators immune to all three;
- it gives `rlx.keep` a default, without which a modes-only system reaches the
  `keep` switch with the field absent and raises.

The failure mode this file is written against is silence. A modes-only system
that took the early return would get an all-zero `R` of exactly the right
shape: the simulation runs, the resonator simply never decays, and nothing
anywhere says so. So the tests assert that `R` is non-zero and that its
elements are the GKSL expression `rlx_modes.m` writes, never that
`relaxation()` returned.

The MATLAB oracle is `resonator_decay.m` -- the one shipping example that
exercises this path -- run in R2025b through `relaxation()` and dumped element
by element.

Coverage: the four parts above, and the assembled `R` for a damped and dephased
mode. Later sections add the Nakajima-Zwanzig block, the release of the
integral's inputs, the SRSK block (a scalar source, an absent coupling, the
spin numbers its two reports print), the
Nottingham block's accumulation and the sparse unit-state projector of the
`diagonal` and `damp` branches, and the two grumble refusals in zeeman-liouv
(SRSK, and `rlx.keep='diagonal'`) with their positions in the check order and
the formalisms and keep values they cover, the SRSK recursion's once-only
thermalisation and once-only mode dissipators, and the `secular` branch on an
all-zero `R`. NOT covered here: `rlx_modes()`'s own
report strings, its zero-frequency refusal and its at-cutoff Inf trap, which
belong to `tests/kernel/utilities/test_rlx_modes.py`; and the t1_t2, Redfield,
Lindblad, Weizmann and SRFK blocks, the `kite` and `secular` branches beyond
their zeeman-liouv refusal and that all-zero case, and the equilibrium
branches, which are exercised here only as inputs to the blocks above.
"""

from __future__ import annotations

import copy
import gc
import importlib
import io
import re
import weakref

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import (
    assume,
    basis,
    create,
    equilibrium,
    hamiltonian,
    num2str,
    operator,
    relaxation,
    rlx_modes,
    thermalize,
)

# resonator_decay.m's parameters, verbatim
MODE_FRQ = 6.02e9
LIFETIME = 10e-9
TEMPERATURE = 0.050
PURE_T2 = 5e-6

# resonator_decay.m spells the occupation out with the CODATA-exact
# defining constants rather than reading tols, and so does this
N_EQ = 1 / (np.exp(6.62607015e-34 * MODE_FRQ / (1.380649e-23 * TEMPERATURE)) - 1)

# resonator_decay.m's t2_times; create() subtracts the two-level coherence floor
# from its reciprocal to get inter.modes.dephase
T2_TIME = 1 / (1 / PURE_T2 + (1 + 2 * N_EQ) / (2 * LIFETIME))

# Measured in MATLAB R2025b on the system above
MATLAB_N_EQ = 0.0031036083571313838
MATLAB_DAMP = 100000000.0
MATLAB_DEPHASE = 200000.0
MATLAB_SHAPE = (25, 25)
MATLAB_NNZ = 57
MATLAB_FROBENIUS = 1509409525.3905678
MATLAB_MAX_IMAG = 0.0

# full(diag(R)), 1-based order, all 25 of them
MATLAB_DIAGONAL = (
    -310360.83571309381,
    -50820721.671426281,
    -101731082.50713941,
    -153041443.34285253,
    -203975902.08928284,
    -50820721.671426281,
    -100931082.50713947,
    -151441443.34285259,
    -202351804.17856571,
    -252886262.92499599,
    -101731082.50713941,
    -151441443.34285259,
    -201551804.17856571,
    -252062165.01427886,
    -302196623.76070917,
    -153041443.34285253,
    -202351804.17856571,
    -252062165.01427886,
    -302172525.84999192,
    -351906984.59642231,
    -203975902.08928284,
    -252886262.92499599,
    -302196623.76070917,
    -351906984.59642231,
    -401241443.34285265,
)

# Five off-diagonal elements, as (row, col) 1-based and value. These are the ones
# that carry the left/right superoperator stacking: a transposed convention moves
# them and leaves the diagonal alone.
MATLAB_OFF_DIAGONAL = (
    (7, 1, 310360.8357131388),
    (1, 7, 100310360.83571325),
    (10, 4, 620721.67142627737),
    (25, 19, 1241443.3428525547),
    (19, 25, 401241443.34285301),
)


def resonator(formalism='zeeman-liouv', damped=True, dephased=True, sink=None):
    """resonator_decay.m's spin system, with the two dissipation channels switchable.

    A mode with neither channel is what makes `relaxation.m`'s
    `any([damp dephase]>0)` conjunct observable: the field is present, the rates
    are zero, and the run must take the early return as a system without modes does.
    """

    modes = {'frqs': [MODE_FRQ]}
    if damped:
        modes['lifetimes'] = [LIFETIME]
    if dephased and damped:
        modes['t2_times'] = [T2_TIME]
    elif dephased:
        modes['t2_times'] = [PURE_T2]

    spin_system = create(
        {'magnet': 0.0, 'isotopes': ['C5'], 'output': 'hush'},
        {'modes': modes, 'temperature': TEMPERATURE},
    )
    spin_system = basis(spin_system, {'formalism': formalism, 'approximation': 'none'})
    if sink is not None:
        spin_system['sys']['output'] = sink

    return spin_system


def dense(matrix) -> np.ndarray:
    """A dense array from whatever relaxation() or operator() returned.

    relaxation() ends on `complex(clean_up(...))`, which it renders as a
    dense complex array in Liouville space and leaves sparse in Hilbert space,
    so neither shape can be assumed at the call site.
    """

    return np.asarray(matrix.todense()) if sps.issparse(matrix) else np.asarray(matrix)


# ---------------------------------------------------------------------------
# The early return, which a dissipative mode skips
# ---------------------------------------------------------------------------


def test_a_modes_only_system_gets_dissipators():
    """THE anti-skip test. rlx.theories is empty, and R must nevertheless be non-zero.

    Taking the early return, this system would get a silent all-zero R of
    exactly the right shape -- the resonator would never decay and nothing
    would say so. A test that only asserted relaxation() returned would pass.
    """

    spin_system = resonator()
    assert spin_system['rlx']['theories'] == [], 'the fixture declares a relaxation theory, so this proves nothing'

    built = dense(relaxation(spin_system))

    assert np.count_nonzero(built) == MATLAB_NNZ
    assert np.abs(built).max() > 0


def test_a_modes_only_system_does_not_raise_on_a_missing_keep():
    """relaxation.m's rlx.keep default. create() writes rlx.keep only when rlx.theories is non-empty.

    Without the default, a system that skips the early return reaches the keep
    switch with the field absent, and the run dies there rather than anywhere
    near the mode block that caused it.
    """

    spin_system = resonator()
    assert 'keep' not in spin_system['rlx'], 'create() now sets rlx.keep, so the default is no longer exercised'

    relaxation(spin_system)


def test_an_undamped_undephased_mode_still_takes_the_early_return():
    """boson_terms's second conjunct: the field being present is not enough.

    boson_terms is `isfield(...) && any([damp dephase]>0)`, so a mode declared
    with no rates takes the early return as a system without modes does.
    """

    sink = io.StringIO()
    spin_system = resonator(damped=False, dephased=False, sink=sink)
    assert not np.any(spin_system['inter']['modes']['damp'] > 0)
    assert not np.any(spin_system['inter']['modes']['dephase'] > 0)

    built = dense(relaxation(spin_system))

    assert np.count_nonzero(built) == 0
    assert 'relaxation superoperator set to zero.' in sink.getvalue()


def test_hilbert_space_warns_and_drops_the_dissipators():
    """Mode dissipation outside Liouville space is a WARNING and not an error: the run continues without them.

    GKSL dissipators are superoperators, so there is nothing to add in Hilbert
    space; Spinach says so and carries on, and relaxation() must not upgrade
    that to a refusal.
    """

    sink = io.StringIO()
    spin_system = resonator(formalism='zeeman-hilb', sink=sink)

    built = dense(relaxation(spin_system))

    assert 'WARNING - bosonic mode dissipation requires Liouville space, not added.' in sink.getvalue()
    assert np.count_nonzero(built) == 0


# ---------------------------------------------------------------------------
# Where the dissipators are added
# ---------------------------------------------------------------------------


def test_the_dissipators_are_immune_to_the_keep_policy():
    """relaxation.m adds the mode dissipators AFTER the keep switch, and that placement is the claim.

    'diagonal' pulls out diag(diag(R)) and would erase every off-diagonal element
    of the cooling and heating dissipators. It does not, because they have not
    been added yet -- so the two policies give a bit-identical R.

    relaxation.m refuses 'diagonal' in zeeman-liouv, so the claim is tested in
    sphten-liouv, and the zeeman-liouv call is asserted to be refused. The
    sphten-liouv R has not been measured in MATLAB, so the test asserts its
    off-diagonal content itself: without it, the equality below would hold for
    a block that erased nothing because there was nothing to erase.
    """

    labframe = dense(relaxation(resonator(formalism='sphten-liouv')))

    diagonal_system = resonator(formalism='sphten-liouv')
    diagonal_system['rlx']['keep'] = 'diagonal'
    diagonal = dense(relaxation(diagonal_system))

    assert np.count_nonzero(labframe - np.diag(np.diag(labframe))) > 0, 'no off-diagonal dissipator, so nothing tested'
    assert np.array_equal(labframe, diagonal)

    refused_system = resonator()
    assert refused_system['bas']['formalism'] == 'zeeman-liouv'
    refused_system['rlx']['keep'] = 'diagonal'
    with pytest.raises(ValueError, match=H3_MESSAGE):
        relaxation(refused_system)


def test_the_dissipators_are_announced():
    """relaxation.m's report line for the mode dissipators."""

    sink = io.StringIO()
    relaxation(resonator(sink=sink))

    assert 'adding bosonic mode dissipators...' in sink.getvalue()


# ---------------------------------------------------------------------------
# The rlx.keep default and its report
# ---------------------------------------------------------------------------


def test_the_keep_default_is_announced_only_for_a_mode_system():
    """The inner isfield of the rlx.keep default suppresses the REPORT, never the assignment.

    A spin system with no modes has rlx.keep defaulted silently; the report must
    not announce it there.
    """

    mode_sink = io.StringIO()
    relaxation(resonator(sink=mode_sink))

    spin_sink = io.StringIO()
    spin_only = create({'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}, {})
    spin_only = basis(spin_only, {'formalism': 'sphten-liouv', 'approximation': 'none'})
    spin_only['sys']['output'] = spin_sink
    relaxation(spin_only)

    message = 'retention policy not specified, complete superoperator will be returned.'
    assert message in mode_sink.getvalue()
    assert message not in spin_sink.getvalue()


def test_the_defaults_do_not_leak_back_into_the_caller():
    """relaxation.m's `defaults()` takes a copy, and _defaults reproduces that.

    MATLAB passes the structure by value, so the caller's rlx still lacks `keep`
    afterwards. In Python the dict is a reference, so this only holds because
    _defaults copies both levels explicitly -- and a caller that inspected
    rlx.keep after the call would otherwise see a field MATLAB never gives it.
    """

    spin_system = resonator()
    relaxation(spin_system)

    assert 'keep' not in spin_system['rlx']


# ---------------------------------------------------------------------------
# The assembled superoperator, against MATLAB and against the .m expression
# ---------------------------------------------------------------------------


def test_r_matches_the_matlab_oracle():
    """resonator_decay.m's R, element for element against R2025b.

    One measurement settles the column-major left/right stacking, the 'AC'
    product order, the sign of every GKSL term and the thermal weighting all at
    once, which is why it is worth a MATLAB run where the rest of this file is
    analytic.
    """

    built = dense(relaxation(resonator()))

    assert built.shape == MATLAB_SHAPE
    assert np.count_nonzero(built) == MATLAB_NNZ
    assert np.abs(built.imag).max() == MATLAB_MAX_IMAG
    assert np.linalg.norm(built) == pytest.approx(MATLAB_FROBENIUS, rel=1e-12)
    assert np.allclose(np.diag(built).real, np.asarray(MATLAB_DIAGONAL), rtol=1e-12, atol=0)

    for row, col, value in MATLAB_OFF_DIAGONAL:
        assert built[row - 1, col - 1].real == pytest.approx(value, rel=1e-12)


def test_the_gksl_assembly_is_the_expression_the_dot_m_writes():
    """rlx_modes.m's three dissipators, rebuilt here from operator() and compared.

    This is the independent half of the previous test: MATLAB says what the
    numbers are, and this says which three dissipators produce them, so an implementation
    that reproduced the right matrix by the wrong route would still be caught by
    one of the two.
    """

    spin_system = resonator()
    kappa = spin_system['inter']['modes']['damp'][0]
    gphi = spin_system['inter']['modes']['dephase'][0]
    nbar = N_EQ

    a_left = operator(spin_system, ['A'], [0], 'left')
    a_right = operator(spin_system, ['A'], [0], 'right')
    c_left = operator(spin_system, ['C'], [0], 'left')
    c_right = operator(spin_system, ['C'], [0], 'right')
    n_left = operator(spin_system, ['N'], [0], 'left')
    n_right = operator(spin_system, ['N'], [0], 'right')
    ac_left = operator(spin_system, ['AC'], [0], 'left')
    ac_right = operator(spin_system, ['AC'], [0], 'right')

    expected = (
        kappa * (1 + nbar) * (a_left @ c_right - 0.5 * (n_left + n_right))
        + kappa * nbar * (c_left @ a_right - 0.5 * (ac_left + ac_right))
        + 2 * gphi * (n_left @ n_right - 0.5 * (n_left @ n_left + n_right @ n_right))
    )

    built = dense(relaxation(spin_system))
    assert np.abs(built - dense(expected)).max() <= 1e-15 * np.abs(built).max()


def test_create_and_rlx_modes_agree_on_the_occupation_number():
    """The one quantity the two files derive independently, from the same inputs.

    rlx_modes deliberately RE-DERIVES nbar rather than reading anything
    create() stored, precisely so that the four regimes in which the two
    disagree stay visible. In the regime the corpus reaches they agree bit for
    bit, and this pins that.
    """

    spin_system = resonator()

    assert N_EQ == pytest.approx(MATLAB_N_EQ, rel=1e-15)
    assert spin_system['inter']['modes']['damp'][0] == pytest.approx(MATLAB_DAMP, rel=1e-15)
    assert spin_system['inter']['modes']['dephase'][0] == pytest.approx(MATLAB_DEPHASE, rel=1e-12)


def test_the_t2_round_trip_does_not_close():
    """create.m subtracts the TWO-LEVEL coherence floor; rlx_modes builds the full ladder.

    create() sets dephase = 1/T2 - kappa*(1+2*nbar)/2. The 0-1 coherence of the
    truncated ladder decays at

        (kappa/2)*[(1+nbar)*(n+m) + nbar*((n+1)+(m+1))] + gamma_phi*(n-m)^2

    which at n=0, m=1 is kappa*(1+4*nbar)/2 + gamma_phi. The realised rate
    therefore EXCEEDS the user's declared 1/T2 by kappa*nbar -- 310360.8 s^-1
    here, 0.61% -- and closes exactly only at nbar = 0.

    This is upstream behaviour and is reproduced, not repaired: repairing it
    would make the package disagree with MATLAB on the one shipping example that
    reaches this path. It is also the sharpest single test of the bosonic mode
    edits, because it exercises create.py's dephase and rlx_modes.py's
    dissipators against each other and fails if either half is wrong.

    The excess is `kappa*nbar`, not `2*kappa*nbar`: kappa*(1+4*nbar)/2 -
    kappa*(1+2*nbar)/2 is kappa*nbar. The .m is the oracle here and the
    assertions below follow it.
    """

    spin_system = resonator()
    kappa = spin_system['inter']['modes']['damp'][0]
    gphi = spin_system['inter']['modes']['dephase'][0]

    built = dense(relaxation(spin_system))

    # Column-major stacking puts rho(0,1) at linear index 5
    realised = -built[5, 5].real
    declared = 1 / T2_TIME

    assert realised == pytest.approx(kappa * (1 + 4 * N_EQ) / 2 + gphi, rel=1e-12)
    assert declared == pytest.approx(kappa * (1 + 2 * N_EQ) / 2 + gphi, rel=1e-12)
    assert realised - declared == pytest.approx(kappa * N_EQ, rel=1e-9)
    assert realised - declared == pytest.approx(310360.8, rel=1e-6)


def test_the_ground_state_decays_only_through_the_heating_channel():
    """The other end of the same ladder, and the check that nbar reached the dissipators.

    rho(0,0) has no cooling channel and no dephasing, so its whole self-rate is
    kappa*nbar from the heating dissipator. At nbar = 0 it would be exactly zero,
    which makes this the one element that fails if the thermal weighting is
    dropped.
    """

    spin_system = resonator()
    kappa = spin_system['inter']['modes']['damp'][0]

    built = dense(relaxation(spin_system))

    assert -built[0, 0].real == pytest.approx(kappa * N_EQ, rel=1e-12)


# ---------------------------------------------------------------------------
# Nakajima-Zwanzig theory
#
# A theory block gated on two fields nothing produces is unreachable, and every
# test written against it passes vacuously. So the assertions below are all about
# the VALUE of R, never about relaxation() returning, and each one is anchored to
# a numerical identity that upstream states in the 8e16535a commit body and in
# examples/relaxation_theory/nz_vs_redfield_1.m:
#
#   "on-shell zero-shift naka-zwan reproduces stock Redfield exactly (serial
#    and parallel paths); off-shell kernel matches Redfield exactly on the L0
#    null space; on-shell shift k matches Redfield with tau_c rescaled to
#    tau_c/(1+k*tau_c); 'chem' resolves to kS+kT exactly"
#
# An NZ block that never executed returns the zero superoperator R was
# preallocated as, so test_on_shell_at_zero_shift_reproduces_redfield_exactly
# fails on a zero norm before it ever reaches the comparison.
# ---------------------------------------------------------------------------

NZ_TAU_C = 200e-12

# nz_vs_redfield_1.m's system and basis, verbatim
NZ_SYS = {'magnet': 14.1, 'isotopes': ['1H', '13C'], 'output': 'hush'}
NZ_BAS = {'formalism': 'sphten-liouv', 'approximation': 'none'}


def nz_inter(**overrides):
    """nz_vs_redfield_1.m's shared anisotropic two-spin deck."""

    inter = {
        'zeeman': {
            'eigs': [[7, 15, -22], [11, 18, -29]],
            'euler': [[np.pi / 3, np.pi / 4, np.pi / 5], [np.pi / 6, np.pi / 7, np.pi / 8]],
        },
        'coordinates': [[0.00, 0.00, 0.00], [0.00, 0.00, 1.02]],
        'equilibrium': 'zero',
        'rlx_keep': 'labframe',
        'rlx_dfs': 'keep',
        'tau_c': [NZ_TAU_C],
    }
    inter.update(overrides)
    return inter


def nz_build(inter, sink='hush'):
    """create -> basis -> relaxation, returning the dense superoperator."""

    sys = dict(NZ_SYS)
    sys['output'] = sink
    return dense(relaxation(basis(create(sys, inter), NZ_BAS)))


def nz_rel(a, b):
    """Relative 1-norm difference, the measure nz_vs_redfield_1.m reports."""

    return np.linalg.norm(a - b, 1) / np.linalg.norm(b, 1)


@pytest.fixture(scope='module')
def redfield_reference():
    """Stock Redfield theory on the shared deck."""

    return nz_build(nz_inter(relaxation=['redfield']))


def test_on_shell_at_zero_shift_reproduces_redfield_exactly(redfield_reference):
    """THE anti-vacuous test. NZ on-shell at zero shift IS Redfield theory, as upstream states.

    If the naka-zwan block never executes, R comes back as the zero matrix
    mprealloc() handed it and the norm assertion fails before the comparison.
    """

    built = nz_build(nz_inter(relaxation=['naka-zwan'], nz_onshell=True, nz_shift=0))

    assert np.abs(built).max() > 0, 'the NZ block did not execute -- R is the preallocated zero matrix'
    assert nz_rel(built, redfield_reference) == 0.0


def test_the_off_shell_kernel_drops_the_background_liouvillian(redfield_reference):
    """redfield_integral_serial.m's kernel form switch -- the else branch drops B from D entirely.

    A gate that never selected the else branch would return the on-shell answer,
    which the test above pins at exactly Redfield theory.
    """

    built = nz_build(nz_inter(relaxation=['naka-zwan'], nz_onshell=False, nz_shift=0))

    assert np.abs(built).max() > 0, 'the NZ block did not execute -- R is the preallocated zero matrix'
    assert nz_rel(built, redfield_reference) > 0.1


def test_an_on_shell_lifetime_shift_rescales_the_correlation_time():
    """On-shell shift k matches Redfield with tau_c -> tau_c/(1+k*tau_c), as upstream states.

    This is what pins the SIGN of rlx_shift in D=B-1i*(rate-rlx_shift)*I. The
    opposite sign resolves to tau_c/(1-k*tau_c), which differs by 2.6e-1 here.
    """

    k = 1e9
    shifted = nz_build(nz_inter(relaxation=['naka-zwan'], nz_onshell=True, nz_shift=k))
    rescaled = nz_build(nz_inter(relaxation=['redfield'], tau_c=[NZ_TAU_C / (1 + k * NZ_TAU_C)]))
    unrescaled = nz_build(nz_inter(relaxation=['redfield']))
    wrong_sign = nz_build(nz_inter(relaxation=['redfield'], tau_c=[NZ_TAU_C / (1 - k * NZ_TAU_C)]))

    # The residual is the rlx_integration truncation of the upper limit, which
    # moves with tau_c and not with the shift; the two wrong answers are O(0.1)
    assert nz_rel(shifted, rescaled) < 1e-5
    assert nz_rel(shifted, unrescaled) > 1e-2
    assert nz_rel(shifted, wrong_sign) > 1e-2


def test_the_kernel_form_and_evaluation_point_are_announced(capsys):
    """relaxation.m's kernel form report -- the one line that says which kernel ran."""

    nz_build(nz_inter(relaxation=['naka-zwan'], nz_onshell=False, nz_shift=1e9), sink='console')
    out = capsys.readouterr().out

    assert 'Nakajima-Zwanzig theory (rotational diffusion).' in out
    assert 'NZ kernel form: off-shell, evaluation point (Hz): 1000000000' in out
    assert 'Nakajima-Zwanzig superoperator build time: ' in out


def test_a_nonzero_shift_recommends_keeping_the_dynamic_frequency_shift(capsys):
    """relaxation.m's dynamic frequency shift advice -- imaginary parts are physical off the real axis."""

    nz_build(nz_inter(relaxation=['naka-zwan'], nz_onshell=True, nz_shift=1e9, rlx_dfs='ignore'), sink='console')
    out = capsys.readouterr().out

    assert 'consider rlx_dfs=' in out

    nz_build(nz_inter(relaxation=['naka-zwan'], nz_onshell=True, nz_shift=0, rlx_dfs='ignore'), sink='console')
    assert 'consider rlx_dfs=' not in capsys.readouterr().out


def test_the_off_shell_kernel_reports_its_omega_tau_c_bound(capsys):
    """relaxation.m's coherence damping caveat -- reported per species, and only for the off-shell form."""

    nz_build(nz_inter(relaxation=['naka-zwan'], nz_onshell=False, nz_shift=0), sink='console')
    out = capsys.readouterr().out

    assert 'off-shell kernel, species 1, max|omega|*tau_c upper bound: ' in out

    nz_build(nz_inter(relaxation=['naka-zwan'], nz_onshell=True, nz_shift=0), sink='console')
    assert 'max|omega|*tau_c upper bound' not in capsys.readouterr().out


# ---------------------------------------------------------------------------
# The grumble gates, relaxation.m's grumble()
# ---------------------------------------------------------------------------


def nz_spin_system(**overrides):
    """A built spin_system whose rlx block can be vandalised before relaxation()."""

    inter = nz_inter(relaxation=['naka-zwan'], nz_onshell=True, nz_shift=0)
    inter.update(overrides)
    return basis(create(dict(NZ_SYS), inter), NZ_BAS)


@pytest.mark.parametrize('field', ['nz_shift', 'nz_onshell'])
def test_the_nz_branch_refuses_to_run_without_the_fields_create_produces(field):
    """relaxation.m's grumble(), the nz_shift/nz_onshell check. create.m is the sole producer of both.

    Deleting the field is the mutation test for the whole producer-consumer
    chain: if the gate were dead the run would proceed and return a number.
    """

    spin_system = nz_spin_system()
    del spin_system['rlx'][field]

    with pytest.raises(ValueError, match=r'^Nakajima-Zwanzig theory requires nz_shift and nz_onshell'):
        relaxation(spin_system)


@pytest.mark.parametrize('formalism', ['zeeman-liouv', 'zeeman-hilb'])
def test_naka_zwan_is_sphten_liouv_only(formalism):
    """relaxation.m's grumble -- the formalism corrfun() actually supports."""

    spin_system = nz_spin_system()
    spin_system['bas']['formalism'] = formalism

    with pytest.raises(
        ValueError, match=r'^Nakajima-Zwanzig relaxation theory is only available for sphten-liouv formalism\.$'
    ):
        relaxation(spin_system)


@pytest.mark.parametrize('formalism', ['zeeman-liouv', 'zeeman-hilb'])
def test_redfield_is_now_sphten_liouv_only(formalism):
    """relaxation.m admits Redfield theory in sphten-liouv only.

    A zeeman-liouv system admitted here would die inside corrfun() under this
    exact message, or return a zero superoperator when the system is isotropic.
    """

    spin_system = nz_spin_system()
    spin_system['bas']['formalism'] = formalism
    spin_system['rlx']['theories'] = ['redfield']

    with pytest.raises(
        ValueError, match=r'^Redfield relaxation theory is only available for sphten-liouv formalism\.$'
    ):
        relaxation(spin_system)


def test_redfield_and_naka_zwan_together_are_refused_here_too():
    """relaxation.m's grumble(), the redfield/naka-zwan check -- create.m refuses it first, this is the backstop."""

    spin_system = nz_spin_system()
    spin_system['rlx']['theories'] = ['redfield', 'naka-zwan']

    with pytest.raises(ValueError, match=r'^redfield and naka-zwan are alternative evaluations'):
        relaxation(spin_system)


def test_naka_zwan_is_a_recognised_theory_name():
    """relaxation.m's grumble(), the theory whitelist -- the whitelist gate fires before every other one."""

    spin_system = nz_spin_system()
    spin_system['rlx']['theories'] = ['naka-zwang']

    with pytest.raises(ValueError, match=r'^unrecognised relaxation theory specification\.$'):
        relaxation(spin_system)


# ---------------------------------------------------------------------------
# The 'chem' evaluation point
# ---------------------------------------------------------------------------


def rp_spin_system(rp_theory, k_s=1.5e7, k_t=1.5e7, sink=None):
    """singlet_yield_nz_1.m's cage_pair() in miniature -- a two-electron caged pair."""

    from spintropy import mt2hz

    eigs = [[None] * 3 for _ in range(3)]
    euler = [[None] * 3 for _ in range(3)]
    eigs[0][2] = mt2hz(np.array([0.14, 0.14, 0.59]))
    euler[0][2] = [0.0, 0.0, 0.0]
    inter = {
        'zeeman': {'scalar': [2.0032, 2.0080, 0]},
        'coupling': {'eigs': eigs, 'euler': euler},
        'chem': {'rp_theory': rp_theory, 'rp_electrons': [1, 2], 'rp_rates': [k_s, k_t]},
        'relaxation': ['naka-zwan'],
        'equilibrium': 'zero',
        'rlx_keep': 'labframe',
        'rlx_dfs': 'keep',
        'tau_c': [3.3e-9],
        'nz_shift': 'chem',
        'nz_onshell': False,
    }
    sys = {'magnet': 3e-3, 'isotopes': ['E', 'E', '1H'], 'output': 'hush'}
    spin_system = basis(create(sys, inter), NZ_BAS)
    if sink is not None:
        spin_system['sys']['output'] = sink
    return spin_system


@pytest.mark.parametrize(
    'rp_theory,expected',
    [('exponential', '30000000'), ('haberkorn', '15000000'), ('jones-hore', '15000000')],
)
def test_a_chem_evaluation_point_resolves_from_the_declared_kinetics(rp_theory, expected):
    """relaxation.m's nz_shift='chem' switch -- kS+kT for exponential, half that for the two
    state-selective theories, which a scalar shift can only approximate."""

    sink = io.StringIO()
    relaxation(rp_spin_system(rp_theory, sink=sink))
    out = sink.getvalue()

    assert 'NZ kernel form: off-shell, evaluation point (Hz): ' + expected in out
    assert ('scalar lifetime shift, state-selective recombination approximated' in out) == (rp_theory != 'exponential')


def test_an_unresolvable_chem_evaluation_point_is_refused():
    """relaxation.m's otherwise branch of the rp_theory switch."""

    spin_system = rp_spin_system('exponential')
    spin_system['chem']['rp_theory'] = ''

    with pytest.raises(ValueError, match=r"^nz_shift='chem' requires radical pair kinetics"):
        relaxation(spin_system)


# ---------------------------------------------------------------------------
# The include's clear('Q','L0',...) lands in its caller
#
# redfield_integral_serial.m ends with clear('Q','L0',...), and as a script
# include it clears relaxation.m's own Q and L0. The Python include is a
# function, so relaxation.py deletes the two names itself after each call. What
# is asserted is the EFFECT: at the build-time report that follows each
# integral, nothing the include was handed is still alive.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'theory',
    [{'relaxation': ['redfield']}, {'relaxation': ['naka-zwan'], 'nz_onshell': True, 'nz_shift': 0}],
    ids=['redfield', 'naka-zwan'],
)
def test_the_integral_inputs_are_released_before_the_build_time_report(theory, monkeypatch):
    """relaxation.py's `del Q, L0` is the caller-side half of the include's clear."""

    import spintropy.kernel.relaxation as relaxation_module

    refs: list[weakref.ref] = []
    alive_at_report: list[int] = []
    real_include = relaxation_module.redfield_integral_serial
    real_report = relaxation_module.report

    def recording_include(spin_system, Q, L0, R, *args, **kwargs):
        refs.append(weakref.ref(L0))
        refs.extend(weakref.ref(cell) for rank in Q for row in rank for cell in row)
        return real_include(spin_system, Q, L0, R, *args, **kwargs)

    def checking_report(spin_system, message):
        if 'superoperator build time' in str(message):
            gc.collect()
            alive_at_report.append(sum(ref() is not None for ref in refs))
        return real_report(spin_system, message)

    monkeypatch.setattr(relaxation_module, 'redfield_integral_serial', recording_include)
    monkeypatch.setattr(relaxation_module, 'report', checking_report)
    nz_build(nz_inter(**theory))

    assert len(refs) > 1, 'the include was never reached, so nothing was tested'
    assert alive_at_report == [0]


# ---------------------------------------------------------------------------
# Scalar relaxation of the second kind, relaxation.m's SRSK block
#
# The system is 1H-14N-1H with no coordinates, so the only coupling is the one
# scalar J the deck declares, and it sits in ONE triangle of the coupling
# matrix. create() stores every absent coupling as None, where create.m stores
# []. relaxation.m sums trace() over both triangles, and MATLAB's
# trace([]) is 0, so an absent entry adds nothing. Spin 0 is coupled to the
# 14N source through one triangle only; spin 2 is not coupled to it at all, so
# both of its entries are absent.
#
# The source relaxes by t1_t2 alone. rlx_t1_t2.m is diagonal in the spherical
# tensor basis, so relaxation.m reads T1k = 1/R1 and T2k = 1/R2 of the
# source exactly, and every SRSK rate follows from Abragam's expressions, its
# R1add and R2add, with no fitted number anywhere.
# ---------------------------------------------------------------------------

SRSK_J = 50.0
SRSK_SOURCE_RATE = 2000.0


def srsk_system(sources, j_at=(1, 0), sink='hush', formalism='sphten-liouv'):
    """1H-14N-1H with the 14N as the SRSK source and J(1H,14N) in one triangle."""

    scalar = [[None] * 3 for _ in range(3)]
    scalar[j_at[0]][j_at[1]] = SRSK_J
    inter = {
        'zeeman': {'scalar': [1.0, 0.0, 3.0]},
        'coupling': {'scalar': scalar},
        'relaxation': ['t1_t2', 'SRSK'],
        'r1_rates': [0.0, SRSK_SOURCE_RATE, 0.0],
        'r2_rates': [0.0, SRSK_SOURCE_RATE, 0.0],
        'srsk_sources': sources,
        'equilibrium': 'zero',
        'rlx_keep': 'labframe',
    }
    spin_system = create({'magnet': 11.75, 'isotopes': ['1H', '14N', '1H'], 'output': sink}, inter)
    return basis(spin_system, {'formalism': formalism, 'approximation': 'none'})


def srsk_rate(spin_system, R, oper, spin):
    """-real(<rho|R|rho>) for the normalised single-spin state, as relaxation.m's SRSK block reads T1k and T2k."""

    from spintropy import state

    rho = dense(state(spin_system, [oper], [spin])).ravel()
    rho = rho / np.linalg.norm(rho, 2)
    return -np.real(rho.conj() @ (dense(R) @ rho))


def test_srsk_counts_an_absent_coupling_as_zero_trace():
    """relaxation.m's SRSK block: trace([]) is 0, so a None coupling entry adds nothing.

    Spin 0's R2 is Abragam's expression, the .m's R2add, with A = 2*pi*J,
    Sk = 1 and T1k = T2k = 1/SRSK_SOURCE_RATE. Spin 2, uncoupled, gets nothing.
    A loop that took None for a matrix would raise on the first one it met.
    """

    spin_system = srsk_system([1])
    assert spin_system['inter']['coupling']['matrix'][0][1] is None
    assert spin_system['inter']['coupling']['matrix'][2][1] is None
    assert spin_system['inter']['coupling']['matrix'][1][2] is None

    R = relaxation(spin_system)

    A = 2 * np.pi * SRSK_J
    Tk = 1 / SRSK_SOURCE_RATE
    delta_omega = spin_system['inter']['basefrqs'][0] - spin_system['inter']['basefrqs'][1]
    r2_expected = (1 / 3) * A**2 * 1 * (1 + 1) * (Tk + Tk / (1 + delta_omega**2 * Tk**2))

    # relaxation.m's final clean_up rounds every element of R to the rlx_zero grid,
    # in MATLAB and here alike, so one grid step bounds the comparison
    grid = spin_system['tols']['rlx_zero']
    assert srsk_rate(spin_system, R, 'L+', 0) == pytest.approx(r2_expected, rel=0, abs=grid)
    assert srsk_rate(spin_system, R, 'L+', 2) == 0.0
    assert srsk_rate(spin_system, R, 'Lz', 1) == pytest.approx(SRSK_SOURCE_RATE, rel=0, abs=grid)


def test_srsk_reads_the_coupling_from_either_triangle():
    """relaxation.m's SRSK block sums {n,k} and {k,n}, so where the J was declared cannot matter."""

    below = relaxation(srsk_system([1], j_at=(1, 0)))
    above = relaxation(srsk_system([1], j_at=(0, 1)))

    assert np.abs(dense(below)).max() > 0
    assert np.array_equal(dense(below), dense(above))


@pytest.mark.parametrize('source', [1, np.int64(1)], ids=['int', 'numpy-int'])
def test_a_scalar_srsk_source_is_a_one_element_list(source):
    """relaxation.m's two loops over srsk_sources -- MATLAB's scalar is a 1x1 array.

    `for k=4` runs once and `setdiff(1:n,4)` accepts it, so upstream's
    `inter.srsk_sources=4` and `[4]` are the same input. A scalar iterated as a
    list raises TypeError: 'int' object is not iterable.

    create() deep-copies `inter`, and before NumPy 2.4.0 a deep-copied NumPy
    scalar is a new object, so what create() stored is compared with the
    caller's value by type and value, and its identity is checked across
    relaxation() alone.
    """

    spin_system = srsk_system(source)
    stored = spin_system['rlx']['srsk_sources']
    as_scalar = relaxation(spin_system)
    as_list = relaxation(srsk_system([1]))

    assert srsk_rate(spin_system, as_scalar, 'L+', 0) > 1.0
    assert np.array_equal(dense(as_scalar), dense(as_list))

    # create() stores the caller's form, as create.m does
    assert type(stored) is type(source)
    assert stored == source

    # relaxation() leaves the caller's field alone, as MATLAB's pass-by-value does
    assert spin_system['rlx']['srsk_sources'] is stored


# report() writes '[' + a 50-character call stack + ' ]  ' before every payload
REPORT_PREFIX = 55

# What relaxation.m printed for srsk_system([1]) in MATLAB R2025b, whose source is its spin 2:
#   SRSK from spin 2 (14N, T1=0.0005 s, T2=0.0005 s):
#     > onto spin 1 (1H): +3.0949e-11 Hz to R1, +32.8987 Hz to R2
# The rates are matched loosely, because the spin numbers are what is pinned here
MATLAB_SRSK_LINES = [
    r'SRSK from spin 2 \(14N, T1=\S+ s, T2=\S+ s\):',
    r'  > onto spin 1 \(1H\): \+\S+ Hz to R1, \+\S+ Hz to R2',
]


def test_the_srsk_reports_print_matlabs_spin_numbers():
    """relaxation.m prints num2str(k) and num2str(n), MATLAB's 1-based numbers of the source and destination.

    `rlx.srsk_sources` itself stays a list of 0-based indices: [1] is the 14N,
    which MATLAB numbers 2. The uncoupled 1H gains no rate, so it is not
    reported, in either language.
    """

    spin_system = srsk_system([1])
    sink = io.StringIO()
    spin_system['sys']['output'] = sink
    relaxation(spin_system)

    payloads = [line[REPORT_PREFIX:] for line in sink.getvalue().splitlines()]
    printed = [line for line in payloads if 'SRSK from spin' in line or 'onto spin' in line]

    assert len(printed) == len(MATLAB_SRSK_LINES)
    for line, pattern in zip(printed, MATLAB_SRSK_LINES):
        assert re.fullmatch(pattern, line), line


# What relaxation.m printed in MATLAB R2025b for last_source_srsk_system(), whose 14N is its spin 3:
#   SRSK from spin 3 (14N, T1=0.0005 s, T2=0.0005 s):
#     > onto spin 1 (1H): +3.0949e-11 Hz to R1, +32.8987 Hz to R2
#     > onto spin 2 (13C): +1.3269e-10 Hz to R1, +5.2638 Hz to R2
# as (kind, spin number, isotope); the rates are not what is pinned here
MATLAB_LAST_SOURCE_SRSK = [('SRSK from', 3, '14N'), ('onto', 1, '1H'), ('onto', 2, '13C')]

# The spin number and isotope that both SRSK reports print side by side
SRSK_NUMBER_AND_ISOTOPE = re.compile(r'(SRSK from|  > onto) spin (-?\d+) \((\w+)[,)]')


def last_source_srsk_system():
    """1H, 13C and 14N, the 14N the SRSK source: J=50 Hz at row 3, column 1, and 20 Hz at row 2, column 3.

    Every spin is a different isotope and the source is the last spin, so the
    number printed for each spin names one spin only, and the source's number
    is not one more than any destination's.
    """

    scalar = [[None] * 3 for _ in range(3)]
    scalar[2][0] = 50.0
    scalar[1][2] = 20.0
    inter = {
        'zeeman': {'scalar': [1.0, 2.0, 0.0]},
        'coupling': {'scalar': scalar},
        'relaxation': ['t1_t2', 'SRSK'],
        'r1_rates': [0.0, 0.0, SRSK_SOURCE_RATE],
        'r2_rates': [0.0, 0.0, SRSK_SOURCE_RATE],
        'srsk_sources': [2],
        'equilibrium': 'zero',
        'rlx_keep': 'labframe',
    }
    spin_system = create({'magnet': 11.75, 'isotopes': ['1H', '13C', '14N'], 'output': 'hush'}, inter)
    return basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})


def printed_srsk_numbers(spin_system):
    """relaxation() into a buffer, and (kind, spin number, isotope) for each SRSK report it printed."""

    sink = io.StringIO()
    spin_system['sys']['output'] = sink
    relaxation(spin_system)

    printed = []
    for line in sink.getvalue().splitlines():
        found = SRSK_NUMBER_AND_ISOTOPE.match(line[REPORT_PREFIX:])
        if found is not None:
            printed.append((found.group(1).strip().removeprefix('> '), int(found.group(2)), found.group(3)))
    return printed


def test_a_last_spin_source_prints_matlabs_numbers_for_it_and_both_destinations():
    """The 14N source is spin 3 and its destinations spins 1 and 2, as relaxation.m printed them in MATLAB.

    The bare index prints 2, 0 and 1. Printing the source's index in place of
    a destination's number prints 2 twice.
    """

    spin_system = last_source_srsk_system()

    assert printed_srsk_numbers(spin_system) == MATLAB_LAST_SOURCE_SRSK


def test_each_srsk_report_names_its_spin_by_the_number_and_the_isotope_together():
    """An identity of relaxation.m's own text: it prints num2str(k) beside isotopes{k}, both of one spin.

    So, read from 1, the number names a spin of the isotope printed beside it,
    and the source's number is its stored 0-based index plus one. The index in
    `rlx.srsk_sources` itself is not changed by printing it.
    """

    spin_system = last_source_srsk_system()
    isotopes = spin_system['comp']['isotopes']

    printed = printed_srsk_numbers(spin_system)

    assert len(printed) == 3
    for kind, number, isotope in printed:
        assert 1 <= number <= len(isotopes), (kind, number, isotope)
        assert isotopes[number - 1] == isotope, (kind, number, isotope)
    assert [number - 1 for kind, number, _ in printed if kind == 'SRSK from'] == spin_system['rlx']['srsk_sources']
    assert spin_system['rlx']['srsk_sources'] == [2]


# ---------------------------------------------------------------------------
# The Nottingham block accumulates
#
# relaxation.m's `R=R-0.25*r1e*(...)` ADDS the electron part to whatever the
# earlier theories built. The identity
# below needs no number from either code: the Nottingham-only call starts from
# the zero matrix mprealloc() returns, so the combined call must equal the sum
# of the two single-theory calls.
# ---------------------------------------------------------------------------

# cross_effect_freq_scan_1.m's Nottingham rates, and 1H-only rates for the two
# theories that run before the Nottingham block. create() refuses a theory's
# rates when the theory is not declared, so each set goes in only with its own
THEORY_RATES = {
    'nottingham': {'nott_r1e': 1e2, 'nott_r2e': 1e5, 'nott_r1n': 0.1, 'nott_r2n': 1e3},
    't1_t2': {'r1_rates': [0.0, 0.0, 1.0], 'r2_rates': [0.0, 0.0, 2.0]},
    'lindblad': {'lind_r1_rates': [0.0, 0.0, 1.0], 'lind_r2_rates': [0.0, 0.0, 2.0]},
}


def nott_build(theories):
    """cross_effect_freq_scan_1.m's E-E-1H system, relaxation only."""

    inter = {
        'zeeman': {'scalar': [2.0023193, 2.0021091, 0.0]},
        'relaxation': theories,
        'rlx_keep': 'labframe',
        'equilibrium': 'zero',
    }
    for theory in theories:
        inter.update(THEORY_RATES[theory])
    spin_system = create({'magnet': 3.4, 'isotopes': ['E', 'E', '1H'], 'output': 'hush'}, inter)
    spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})
    return dense(relaxation(spin_system))


@pytest.mark.parametrize('earlier', ['t1_t2', 'lindblad'])
def test_the_nottingham_block_adds_to_the_terms_before_it(earlier):
    """relaxation.m's `R=R-0.25*r1e*(...)`: the earlier theory is kept, not discarded."""

    combined = nott_build([earlier, 'nottingham'])
    earlier_only = nott_build([earlier])
    nottingham_only = nott_build(['nottingham'])

    assert np.abs(earlier_only).max() > 0.5, 'the earlier theory contributed nothing, so nothing was tested'
    assert np.abs(nottingham_only).max() > 0.5, 'the Nottingham block contributed nothing'
    np.testing.assert_allclose(
        combined, earlier_only + nottingham_only, rtol=0, atol=1e-12 * np.abs(nottingham_only).max()
    )


# ---------------------------------------------------------------------------
# Nottingham theory refuses anything but one substance with two electrons
#
# The condition is relaxation.m's. The block takes the first two electrons of
# the global list and checks nothing else. create() already counts the electrons
# when `inter` declares the theory, so the count here reaches only a system whose
# theories were set after create(), which is how these fixtures declare it. The
# substances are checked nowhere else: create() accepts them either way.
# ---------------------------------------------------------------------------

NOTTINGHAM_REFUSAL = 'Nottingham relaxation requires a single substance with exactly two electrons.'


def nott_system(isotopes, parts=None, formalism='sphten-liouv'):
    """A built basis, and Nottingham theory declared on the spin system afterwards."""

    inter = {'zeeman': {'scalar': [2.0] * len(isotopes)}}
    if parts is not None:
        inter['chem'] = {'parts': parts, 'concs': [1.0] * len(parts)}
    spin_system = create({'magnet': 3.4, 'isotopes': isotopes, 'output': 'hush'}, inter)
    spin_system = basis(spin_system, {'formalism': formalism, 'approximation': 'none'})
    spin_system['rlx'].update(
        theories=['nottingham'], keep='labframe', equilibrium='zero', **THEORY_RATES['nottingham']
    )
    return spin_system


@pytest.mark.parametrize(
    'isotopes, parts',
    [
        pytest.param(['1H', '1H'], None, id='no electrons'),
        pytest.param(['E', '1H'], None, id='one electron'),
        pytest.param(['E', 'E', 'E'], None, id='three electrons in one substance'),
        pytest.param(['E', 'E', 'E', 'E'], [[0, 1], [2, 3]], id='a radical pair in each of two substances'),
        pytest.param(['E', '1H', 'E', '1H'], [[0, 1], [2, 3]], id='one electron in each of two substances'),
        pytest.param(['E', 'E', '1H'], [[0, 1], [2]], id='two electrons sharing one of two substances'),
    ],
)
def test_nottingham_refuses_anything_but_one_substance_with_two_electrons(isotopes, parts):
    with pytest.raises(ValueError) as caught:
        relaxation(nott_system(isotopes, parts))
    assert str(caught.value) == NOTTINGHAM_REFUSAL


def test_create_lets_two_substances_through_to_the_nottingham_refusal():
    """The same system declared the ordinary way: only relaxation() can refuse it."""
    inter = {
        'zeeman': {'scalar': [2.0023193, 2.0021091, 0.0]},
        'relaxation': ['nottingham'],
        'rlx_keep': 'labframe',
        'equilibrium': 'zero',
        'chem': {'parts': [[0, 1], [2]], 'concs': [1.0, 1.0]},
    }
    inter.update(THEORY_RATES['nottingham'])
    spin_system = create({'magnet': 3.4, 'isotopes': ['E', 'E', '1H'], 'output': 'hush'}, inter)
    spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})
    with pytest.raises(ValueError) as caught:
        relaxation(spin_system)
    assert str(caught.value) == NOTTINGHAM_REFUSAL


def test_nottingham_runs_on_one_substance_with_two_electrons_and_a_nucleus():
    assert np.abs(dense(relaxation(nott_system(['E', 'E', '1H'])))).max() > 0.5


def test_nottingham_counts_the_electrons_as_its_block_finds_them():
    """Both read isotopes equal to 'E', so a higher-spin 'E3' is neither counted nor used."""
    assert np.abs(dense(relaxation(nott_system(['E', 'E', 'E3'])))).max() > 0.5


def test_the_nottingham_liouville_refusal_comes_first():
    """The .m checks the formalism and then the substances, so a Hilbert-space system meets the first."""
    spin_system = nott_system(['E'], formalism='zeeman-hilb')
    with pytest.raises(ValueError, match='Nottingham relaxation theory is only available in Liouville space.'):
        relaxation(spin_system)


@pytest.mark.parametrize('parts', [[[0, 1], [2, 3]], [[0, 2], [1, 3]]], ids=['in order', 'interleaved'])
def test_nottingham_refuses_upstreams_two_pair_partitions(parts):
    """The two partitions of upstream's own check, four electrons in pairs: every substance holds two."""
    with pytest.raises(ValueError) as caught:
        relaxation(nott_system(['E', 'E', 'E', 'E'], parts))
    assert str(caught.value) == NOTTINGHAM_REFUSAL


def test_nottingham_finds_its_two_electrons_wherever_the_list_puts_them():
    """The electron count is over the whole list, so no position of the nucleus matters."""
    assert np.abs(dense(relaxation(nott_system(['1H', 'E', 'E'])))).max() > 0.5


# ---------------------------------------------------------------------------
# U*U' is sparse, in relaxation.m's keep='diagonal' branch and Liouville-space damp block
#
# unit_state.m returns sparse(1,1,1,N,1) in sphten-liouv, so MATLAB's U*U' has
# ONE non-zero. A dense N x N np.outer is 8*N^2 bytes, 134 MB at N = 4096, so what
# is asserted is the peak allocation inside relaxation(), measured with tracemalloc.
# ---------------------------------------------------------------------------

DAMP_RATE = 10.0


def damp_system(keep):
    """Six uncoupled protons, full sphten-liouv basis: N = 4**6 = 4096."""

    inter = {
        'zeeman': {'scalar': [0.0] * 6},
        'relaxation': ['damp'],
        'damp_rate': DAMP_RATE,
        'equilibrium': 'zero',
        'rlx_keep': keep,
    }
    spin_system = create({'magnet': 11.75, 'isotopes': ['1H'] * 6, 'output': 'hush'}, inter)
    return basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})


@pytest.mark.parametrize('keep', ['labframe', 'diagonal'])
def test_the_unit_state_projector_is_never_dense(keep):
    """relaxation.m's keep='diagonal' branch and Liouville-space damp block -- U*U' costs O(nnz(U)), not O(N^2).

    The values are the .m's: RD = -rate*I, U'*RD*U = -rate, so R(1,1) = 0 and
    every other diagonal element is -rate, with nothing off the diagonal.
    """

    import tracemalloc

    spin_system = damp_system(keep)
    dim = spin_system['bas']['basis'].shape[0]
    assert dim == 4096

    tracemalloc.start()
    try:
        R = relaxation(spin_system)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 8 * dim**2 / 16, f'peak {peak / 1e6:.1f} MB inside relaxation() -- an N x N dense array was built'

    assert sps.issparse(R)
    diagonal = R.diagonal()
    assert diagonal[0] == 0
    assert np.all(diagonal[1:] == -DAMP_RATE)
    assert np.count_nonzero((R - sps.diags(diagonal)).data) == 0


# ---------------------------------------------------------------------------
# Two refusals in relaxation.m's grumble()
#
# SRSK is refused in zeeman-liouv, BEFORE the redfield/naka-zwan check, and
# rlx.keep='diagonal' is refused in zeeman-liouv, AFTER that check and before
# the t1_t2 gate. The .m's upstream oracles test_srsk_form.m and
# test_diagonal_guard.m test the messages. The tests below pin the positions:
# each picks a theory list for which a guard in the wrong place raises a
# different message, and each names the misplacement it rules out.
# ---------------------------------------------------------------------------

H2_MESSAGE = r'^SRSK relaxation theory is not implemented for zeeman-liouv formalism\.$'
H3_MESSAGE = r'^diagonal relaxation retention is not implemented for zeeman-liouv formalism\.$'


def formalism_system(formalism):
    """A 1H-13C system built in the given formalism, with no relaxation declared."""

    spin_system = create({'magnet': 14.1, 'isotopes': ['1H', '13C'], 'output': 'hush'}, {})
    return basis(spin_system, {'formalism': formalism, 'approximation': 'none'})


@pytest.mark.parametrize('keep', ['labframe', 'diagonal'])
def test_srsk_is_refused_in_zeeman_liouv(keep):
    """The grumble refuses zeeman-liouv SRSK, which would otherwise die in the recursive call.

    The inner call carries theories {'t1_t2'}, so the user would be told that
    extended T1,T2 theory needs sphten-liouv, about a theory they never asked
    for. The system declares t1_t2 itself too, so the refusal must also come
    before the t1_t2 gate -- a guard appended next to the 'only available in
    Liouville space' gate would lose to it. keep='diagonal' puts the SRSK refusal ahead of
    the diagonal-retention refusal as well.
    """

    spin_system = srsk_system([1], formalism='zeeman-liouv')
    spin_system['rlx']['keep'] = keep

    with pytest.raises(ValueError, match=H2_MESSAGE):
        relaxation(spin_system)


def test_the_srsk_refusal_precedes_the_redfield_naka_zwan_check():
    """The grumble puts the SRSK refusal directly after the theory whitelist."""

    spin_system = srsk_system([1], formalism='zeeman-liouv')
    spin_system['rlx']['theories'] = ['redfield', 'naka-zwan', 'SRSK']

    with pytest.raises(ValueError, match=H2_MESSAGE):
        relaxation(spin_system)


def test_the_theory_whitelist_precedes_the_srsk_refusal():
    """An unknown theory name is still the first thing reported."""

    spin_system = srsk_system([1], formalism='zeeman-liouv')
    spin_system['rlx']['theories'] = ['bogus', 'SRSK']

    with pytest.raises(ValueError, match=r'^unrecognised relaxation theory specification\.$'):
        relaxation(spin_system)


def test_srsk_in_hilbert_space_keeps_the_liouville_space_message():
    """The refusal is for zeeman-liouv only; the Liouville-space gate answers for zeeman-hilb.

    A refusal written as `formalism != 'sphten-liouv'` would send zeeman-hilb to
    the zeeman-liouv message.
    """

    spin_system = formalism_system('zeeman-hilb')
    spin_system['rlx']['theories'] = ['SRSK']

    with pytest.raises(ValueError, match=r'^SRSK relaxation theory is only available in Liouville space\.$'):
        relaxation(spin_system)


@pytest.mark.parametrize(
    'theories',
    [[], ['t1_t2'], ['redfield'], ['naka-zwan']],
    ids=['no-theory', 't1_t2', 'redfield', 'naka-zwan'],
)
def test_diagonal_retention_is_refused_in_zeeman_liouv(theories):
    """The refusal comes after the redfield/naka-zwan check and before every formalism gate.

    Each theory list catches one misplacement: after the t1_t2 gate, after the
    Redfield gate, after the Nakajima-Zwanzig gate, or inside the keep switch,
    which a system with no theories never reaches because of the early return.
    The refusal does not depend on the theories, and grumble() runs before that
    early return, so the empty list is refused too.
    """

    spin_system = nz_spin_system()
    spin_system['bas']['formalism'] = 'zeeman-liouv'
    spin_system['rlx']['theories'] = theories
    spin_system['rlx']['keep'] = 'diagonal'

    with pytest.raises(ValueError, match=H3_MESSAGE):
        relaxation(spin_system)


def test_the_diagonal_refusal_follows_the_redfield_naka_zwan_check():
    """The grumble puts the refusal after the redfield/naka-zwan check, not before it."""

    spin_system = nz_spin_system()
    spin_system['bas']['formalism'] = 'zeeman-liouv'
    spin_system['rlx']['theories'] = ['redfield', 'naka-zwan']
    spin_system['rlx']['keep'] = 'diagonal'

    with pytest.raises(ValueError, match=r'^redfield and naka-zwan are alternative evaluations'):
        relaxation(spin_system)


@pytest.mark.parametrize('formalism', ['zeeman-hilb', 'sphten-liouv'])
def test_diagonal_retention_is_not_refused_outside_zeeman_liouv(formalism):
    """Only zeeman-liouv is refused. With no theory the call returns zero, as before.

    A refusal written as `formalism != 'sphten-liouv'` would refuse zeeman-hilb.
    """

    spin_system = formalism_system(formalism)
    spin_system['rlx']['keep'] = 'diagonal'
    assert spin_system['rlx']['theories'] == []

    built = dense(relaxation(spin_system))

    assert np.count_nonzero(built) == 0


@pytest.mark.parametrize('keep', ['labframe', 'kite', 'secular'])
def test_diagonal_is_the_only_retention_refused_in_zeeman_liouv(keep):
    """The refusal compares rlx.keep with 'diagonal' and nothing else.

    With no theory the other three policies still take the early return and give
    zero in zeeman-liouv. A refusal written as `keep != 'labframe'` would refuse
    kite and secular here.
    """

    spin_system = formalism_system('zeeman-liouv')
    spin_system['rlx']['keep'] = keep
    assert spin_system['rlx']['theories'] == []

    built = dense(relaxation(spin_system))

    assert np.count_nonzero(built) == 0


@pytest.mark.parametrize('keep', ['kite', 'secular'])
def test_kite_and_secular_keep_their_own_zeeman_liouv_refusal(keep):
    """The keep switch's own refusal still answers for kite and secular in zeeman-liouv.

    damp is added after the keep switch, so the branch's formalism check is the
    first thing that stops the call. A diagonal refusal widened to every policy
    but 'labframe' would replace that message with its own.
    """

    spin_system = formalism_system('zeeman-liouv')
    spin_system['rlx']['theories'] = ['damp']
    spin_system['rlx']['damp_rate'] = 5.0
    spin_system['rlx']['keep'] = keep

    with pytest.raises(ValueError, match=rf'^{keep} option is only available for sphten-liouv formalism\.$'):
        relaxation(spin_system)


# ---------------------------------------------------------------------------
# The SRSK recursion
#
# The recursive call runs with rlx.equilibrium='zero' and with the mode damping and
# dephasing rates zeroed, so the OUTER call thermalises the sum once and adds the mode
# dissipators once. The zeroing is done on a deep copy of the spin system, because
# relaxation()'s own _defaults copies only the top level and rlx; the first test
# below checks that it never reaches the caller.
#
# The decks are built on upstream test_srsk_thermal.m's: 1 mT and 1 K, a 14N
# source relaxing at 1e5 s^-1, J(1H,14N) = 100 Hz, and a C3 cavity at 1 GHz.
# The two-spin deck leaves out Part 1's 14N quadrupole. The three-spin deck is
# Part 2's, which clears inter.coupling.matrix itself.
# ---------------------------------------------------------------------------


def srsk_deck(isotopes, equilibrium):
    """test_srsk_thermal.m's 1H-14N deck, plus whatever trailing mode `isotopes` names."""

    nspins = len(isotopes)
    scalar = [[None] * nspins for _ in range(nspins)]
    scalar[0][1] = 100.0
    inter = {
        'zeeman': {'scalar': [0.0, 0.0] + [None] * (nspins - 2)},
        'coupling': {'scalar': scalar},
        'relaxation': ['t1_t2', 'SRSK'],
        'srsk_sources': 1,
        'r1_rates': [1.0, 1e5] + [0.0] * (nspins - 2),
        'r2_rates': [1.0, 1e5] + [0.0] * (nspins - 2),
        'equilibrium': equilibrium,
        'temperature': 1.0,
        'rlx_keep': 'labframe',
        'rlx_dfs': 'keep',
    }
    if nspins > 2:
        inter['modes'] = {'frqs': [None, None, 1e9], 'lifetimes': [None, None, 0.5]}
    spin_system = create({'magnet': 1e-3, 'isotopes': isotopes, 'output': 'hush'}, inter)
    return basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})


def within_oracle_tolerance(observed, expected):
    """test_close with the oracle's 1e-8 absolute and 1e-12 relative tolerances."""

    error = np.linalg.norm(dense(observed) - dense(expected))
    return error <= 1e-8 + 1e-12 * max(1.0, np.linalg.norm(dense(expected)))


@pytest.mark.parametrize('method', ['zero', 'IME', 'dibari'])
def test_the_srsk_recursion_leaves_the_caller_untouched_and_adds_the_modes_once(method):
    """The .m's `if boson_terms, damp(:)=0; dephase(:)=0; end` on the recursive call's copy.

    Two failures are ruled out. Without the zeroing, the mode dissipator is added
    once by the inner call and again by the outer one. With 'IME' or 'dibari' the
    outer thermalize() then refuses the non-unital sum outright. If the zeroing
    reached the caller's arrays, through a shallow copy or an alias, the caller
    would come back with its cavity switched off. The outer rlx_modes() would
    read the same zeros, and R would have no dissipator at all.
    """

    spin_system = srsk_deck(['1H', '14N', 'C3'], method)
    damp = spin_system['inter']['modes']['damp']
    dephase = spin_system['inter']['modes']['dephase']
    damp[2] = 2.0
    dephase[2] = 3.0
    damp_before = damp.copy()
    dephase_before = dephase.copy()

    mode_diss = rlx_modes(spin_system)
    assert np.linalg.norm(dense(mode_diss)) > 1, 'the dissipator is negligible, so counting it twice would pass'

    built = relaxation(spin_system)

    assert spin_system['inter']['modes']['damp'] is damp
    assert spin_system['inter']['modes']['dephase'] is dephase
    assert np.array_equal(damp, damp_before)
    assert np.array_equal(dephase, dephase_before)

    reference = copy.deepcopy(spin_system)
    reference['inter']['modes']['damp'][:] = 0
    reference['inter']['modes']['dephase'][:] = 0
    expected = dense(relaxation(reference)) + dense(mode_diss)

    assert within_oracle_tolerance(built, expected)


@pytest.mark.parametrize('method', ['IME', 'dibari'])
def test_srsk_is_thermalised_once(method):
    """The recursive call's `spin_system_local.rlx.equilibrium='zero'`.

    The outer call thermalises the total, the SRSK increment included, exactly
    once. Without the line, under this deck's 'labframe' retention, the inner
    call thermalises the increment, the sum no longer annihilates the unit
    state, and the outer thermalize() raises
    'R appears to be thermalized already.' at its 1e-10 threshold. The guard
    below measures that margin rather than trusting it: the increment's action
    on the thermal equilibrium state must be well above 1e-10.
    """

    spin_system = srsk_deck(['1H', '14N'], 'zero')
    H, _ = hamiltonian(assume(spin_system, 'labframe'), 'left')
    rho_eq = equilibrium(spin_system, H)
    unthermalised = relaxation(spin_system)

    no_srsk = copy.deepcopy(spin_system)
    no_srsk['rlx']['theories'] = ['t1_t2']
    increment = dense(unthermalised) - dense(relaxation(no_srsk))
    assert np.linalg.norm(increment @ dense(rho_eq)) >= 1e-8, 'the increment barely moves rho_eq, so nothing tested'

    spin_system['rlx']['equilibrium'] = method
    if method == 'IME':
        expected = thermalize(spin_system, unthermalised, None, None, rho_eq, 'IME')
    else:
        expected = thermalize(spin_system, unthermalised, H, spin_system['rlx']['temperature'], None, 'dibari')

    assert within_oracle_tolerance(relaxation(spin_system), expected)


# ---------------------------------------------------------------------------
# rlx.keep='secular' on an all-zero R
#
# The secular branch builds its keep mask from a comprehension over R's
# non-zeros. MATLAB's keep_mask|(ismember(rows,g)&ismember(cols,g)) on empty
# vectors is an empty logical, and the branch returns an all-zero sparse R
# without a word. Upstream test_srsk_thermal.m reaches the case through the SRSK
# recursion at J = 0. The test below reaches it in the smallest system.
# ---------------------------------------------------------------------------


def test_secular_retention_accepts_an_all_zero_r():
    """damp is added after the keep switch, so the R the secular branch indexes has no non-zeros.

    The call must return what the other three policies return for the same
    system: every state but the unit state damped at the declared rate. An
    empty comprehension is float64, and |= refuses to merge it into a boolean
    mask with a TypeError.
    """

    spin_system = create({'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}, {})
    spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})
    spin_system['rlx']['theories'] = ['damp']
    spin_system['rlx']['damp_rate'] = 5.0

    built = {}
    for keep in ['labframe', 'diagonal', 'kite', 'secular']:
        policy = copy.deepcopy(spin_system)
        policy['rlx']['keep'] = keep
        built[keep] = dense(relaxation(policy))

    assert np.array_equal(built['labframe'], np.diag([0.0, -5.0, -5.0, -5.0]))
    for keep in ['diagonal', 'kite', 'secular']:
        assert np.array_equal(built[keep], built['labframe']), keep


# ---------------------------------------------------------------------------
# keep='diagonal' in zeeman-hilb. The unit state is the unit matrix there, so
# U'*R*U and U*U' are matrix products, and U must not be flattened.
# ---------------------------------------------------------------------------


def _damp_system(formalism, keep):
    """One proton, damped at 10 Hz with the given keep policy."""

    spin_system = create(
        {'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'},
        {
            'zeeman': {'scalar': [1.0]},
            'relaxation': ['damp'],
            'damp_rate': 10.0,
            'rlx_keep': keep,
            'equilibrium': 'zero',
        },
    )
    return basis(spin_system, {'formalism': formalism, 'approximation': 'none'})


def test_the_diagonal_policy_runs_in_hilbert_space_as_the_dot_m_does():
    """relaxation.m on this input returns -5*eye(2), MATLAB R2025b."""

    built = dense(relaxation(_damp_system('zeeman-hilb', 'diagonal')))

    assert np.array_equal(built, np.diag([-5.0, -5.0]))


def test_the_diagonal_policy_in_hilbert_space_matches_the_labframe_policy():
    """R is zero at the keep switch in this system, so no policy can change what the damping adds."""

    built_diagonal = dense(relaxation(_damp_system('zeeman-hilb', 'diagonal')))
    built_labframe = dense(relaxation(_damp_system('zeeman-hilb', 'labframe')))

    assert np.array_equal(built_diagonal, built_labframe)


def test_the_diagonal_policy_in_liouville_space_still_gives_what_it_gave():
    """An input that has always worked: the unit state stays undamped, through the column branch."""

    built_diagonal = dense(relaxation(_damp_system('sphten-liouv', 'diagonal')))

    assert np.array_equal(built_diagonal, np.diag([0.0, -10.0, -10.0, -10.0]))


def test_the_diagonal_policy_is_still_refused_in_zeeman_liouv():
    """The grumble refuses it in zeeman-liouv; the zeeman-hilb arm of the keep switch is the one that takes it."""

    with pytest.raises(ValueError, match='diagonal relaxation retention is not implemented'):
        relaxation(_damp_system('zeeman-liouv', 'diagonal'))


def test_a_sparse_footprint_is_the_bytes_whos_reports(monkeypatch):
    """A complex sparse matrix is 16 bytes and a 64-bit row index per element, and a 64-bit pointer per column and one.

    A MATLAB R2025b whos on a complex sparse 1000 x 1000 matrix with 1000 non-zeros reports
    1000*16 + 1000*8 + 1001*8 = 32008 bytes.
    """

    relaxation_module = importlib.import_module('spintropy.kernel.relaxation')
    real_clean_up = relaxation_module.clean_up
    monkeypatch.setattr(
        relaxation_module,
        'clean_up',
        lambda spin_system, matrix, tolerance: sps.csc_matrix(real_clean_up(spin_system, matrix, tolerance)),
    )
    sink = io.StringIO()
    result = relaxation(resonator(sink=sink))

    assert sps.issparse(result)
    expected_bytes = 24 * result.nnz + 8 * (result.shape[1] + 1)
    line = [line for line in sink.getvalue().splitlines() if 'memory footprint' in line][0]
    assert line.endswith(num2str(expected_bytes / (1024**3)) + ' GB')


def test_an_all_zero_sparse_footprint_counts_the_one_element_whos_counts(monkeypatch):
    """A MATLAB R2025b whos on complex(sparse(2000,2000)), whose nzmax is 1, reports 16032 bytes: 24 + 2001*8."""

    relaxation_module = importlib.import_module('spintropy.kernel.relaxation')
    monkeypatch.setattr(
        relaxation_module,
        'clean_up',
        lambda spin_system, matrix, tolerance: sps.csc_matrix(matrix.shape, dtype=complex),
    )
    sink = io.StringIO()
    result = relaxation(resonator(sink=sink))

    assert sps.issparse(result) and result.nnz == 0
    assert 24 * 1 + 8 * (2000 + 1) == 16032
    expected_bytes = 24 * 1 + 8 * (result.shape[1] + 1)
    line = [line for line in sink.getvalue().splitlines() if 'memory footprint' in line][0]
    assert line.endswith(num2str(expected_bytes / (1024**3)) + ' GB')


def test_a_dense_footprint_is_unchanged():
    """A dense complex matrix is 16 bytes per element in both implementations."""

    sink = io.StringIO()
    result = relaxation(resonator(sink=sink))
    line = [line for line in sink.getvalue().splitlines() if 'memory footprint' in line][0]
    assert line.endswith(num2str(16 * result.size / (1024**3)) + ' GB')
