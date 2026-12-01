"""Tests for kernel/pulses/chirp_pulse.py, and for its two `nargout` guards.

`chirp_pulse.m` carries two `nargout` gates:

**`if nargout>6, error('saltire pulse is not monochromatic.'); end`.**
On the saltire path `frqs` is never assigned in the `.m` — that guard is what
makes the saltire branch's `return` legal. `chirp_pulse` returns `None` for
`frqs` there, with the arity still fixed at seven.

**`[Cx,Cy,durs,ints]=chirp_pulse(...)`, the saltire branch's recursive call.**
Four outputs, so inside the recursion `nargout` is 4 and the sampling check's
`&&(nargout<7)` is satisfied: an under-sampled saltire is an error upstream,
never a warning. The inner call passes `cartesian_only=True`, as a literal.

See `DIV: 294262dda3d235c862fe04`, `DIV: d8c5e5ac7367cb3fbe4416` and
`DIV: e94e1f31247a2b1af0e141`.

Six things need proving and they are separate questions:

**The arity is fixed.** Every legal `pulse_type` returns seven values. The
declined seventh is `None`, never a shorter tuple.

**`frqs` is None exactly on the saltire paths**, and is the honest sweep
elsewhere — checked against `bwidth*time_grid` recomputed here rather than
against a stored number.

**The other six outputs are MATLAB's.** Two independent witnesses. A small
saltire case is pinned entry for entry against MATLAB R2026a's own output, and
the same six are reconstructed from a separate `'smoothed'` call following
the `.m`'s saltire branch statement by statement, so the pin is not the only
thing standing behind them.

**The recursion really is strict.** The module global is monkeypatched with a
recorder, so `cartesian_only=True` on the inner call is asserted rather than
inferred, and an under-sampled saltire is shown to raise where the same grid
under `'smoothed'` with `cartesian_only=False` only warns.

**The default is the `.m`'s usual request.** Eight of the `.m`'s ten callers ask
for fewer than seven outputs, so its sampling adequacy check errors at them, and
the default has to as well: it raises on a phase jump above pi, and passes
everything else, including a jump of exactly pi, which the check's strict `>`
lets through.

**The saltire phase carries the pi flips.** The saltire branch sets
`phis=pi*(Cx<0)`. The SMALL case below cannot see that: its inner chirp phase
tops out at `pi/4`, so `Cx` is non-negative and the phase is zero throughout.
A PSYCHE-parameter case is carried alongside it for that reason.

The call-site invariants -- every caller unpacks seven names, and no caller that
could ask for a saltire binds the seventh output -- span every `.py` under
`src/spintropy/`, so they live in `tests/crosscutting/test_chirp_pulse_call_sites.py`
rather than here.

**Three MATLAB-measured checks** come after the arity tests:

- **`linspace(a,b,1)` is `b` in MATLAB and `a` in NumPy.** The `.m` builds the
  smoothed fade with `linspace(0,pi/2,np_do_smooth)`, and `np_do_smooth` is 1
  at the arguments the three `ufdosy*` examples pass. MATLAB's fade is then
  `sin(pi/2) = 1` and the envelope is flat; NumPy's would be `sin(0) = 0`,
  which switches off the first and last slice. The same trap flips the sign of
  `frqs` at `npts == 1`. Every `linspace` of the `.m` is `mlinspace`, which
  also puts the uniform time grid on MATLAB's bits.
- **The WURST envelope `sin(pi*time_grid).^smp` is complex in MATLAB** for a
  negative base and a non-integer power, and `abs()` makes it `|sin|^smp`.
  NumPy's real power returns NaN there, which `polar2cartesian`'s grumble refuses.
- **The arity tests' goldens are MATLAB's.**

The MATLAB values in this file were measured on R2026a by a probe
that puts only MATLAB Spinach's `kernel/pulses` on the path and never calls
`create()`, except the two refusal tables, which name their own release.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from spintropy.kernel.pulses import chirp_pulse as chirp_pulse_module
from spintropy.kernel.pulses.chirp_pulse import chirp_pulse

ALL_TYPES = ('wurst', 'wurst-adaptive', 'smoothed', 'smoothed-adaptive', 'saltire', 'saltire-adaptive')
SALTIRE_TYPES = ('saltire', 'saltire-adaptive')

# A small, adequately sampled case: npts=8, dur=1 ms, bwidth=1 kHz, smp=20.
# max|phi_jumps| is 0.4488 against a threshold of pi, so no diagnostic fires
# on any of the six types and the goldens below are warning-free.
SMALL = dict(npts=8, dur=1e-3, bwidth=1000.0, smp=20)

# The six defined saltire outputs at SMALL, as MATLAB R2026a returns them from
# [Cx,Cy,durs,ints,amps,phis]=chirp_pulse(8,1e-3,1000,20,'saltire'). The
# seventh is refused by the nargout>6 guard, and chirp_pulse returns None for it.
# fmt: off
SALTIRE_CX_MATLAB = np.array([0.0, 5785.4500195380815, 6217.9219780571175, 6282.378205637068,
                              6282.378205637068, 6217.9219780571175, 5785.4500195380815, 0.0])
SALTIRE_CY_MATLAB = np.zeros(8)
SALTIRE_DURS_MATLAB = np.full(8, 0.000125)
SALTIRE_INTS_MATLAB = np.array([0.0001428571428571429, 0.00014285714285714281, 0.00014285714285714284,
                                0.00014285714285714284, 0.00014285714285714284, 0.00014285714285714281,
                                0.0001428571428571429])
SALTIRE_AMPS_MATLAB = SALTIRE_CX_MATLAB.copy()
# Zeros under the saltire branch's phis=pi*(Cx<0): SALTIRE_CX_MATLAB is non-negative
# throughout, because SMALL's inner chirp phase never passes pi/2
SALTIRE_PHIS_MATLAB = np.zeros(8)
# fmt: on


def _matlab_symmetric_linspace(half_width, npts):
    """A grid of `npts` points symmetric about zero, in place of MATLAB's `linspace(-half_width,half_width,npts)`.

    It needs `npts >= 2`, since it divides by `npts - 1`. Written out here rather
    than imported, so the tests do not lean on the helper `chirp_pulse` calls.
    """

    n1 = npts - 1
    grid = np.arange(-n1, n1 + 1, 2, dtype=float) * (half_width / n1)
    grid[0], grid[-1] = -half_width, half_width
    if n1 % 2 == 0:
        grid[n1 // 2] = 0.0
    return grid


def _time_grid(npts, adaptive):
    """The .m's own normalised time grid, recomputed independently of `chirp_pulse`."""

    if adaptive:
        grid = _matlab_symmetric_linspace(1.0, npts)
        return np.sign(grid) * np.abs(grid) ** 0.75 / 2.0
    return _matlab_symmetric_linspace(0.5, npts)


# --------------------------------------------------------------------------
# The arity is fixed at seven, on every path
# --------------------------------------------------------------------------


@pytest.mark.parametrize('pulse_type', ALL_TYPES)
def test_arity_is_seven_on_every_path(pulse_type):
    """Every legal pulse type returns exactly seven values."""

    out = chirp_pulse(SMALL['npts'], SMALL['dur'], SMALL['bwidth'], SMALL['smp'], pulse_type)
    assert isinstance(out, tuple)
    assert len(out) == 7


@pytest.mark.parametrize('pulse_type', ALL_TYPES)
def test_first_six_outputs_are_arrays_of_the_documented_lengths(pulse_type):
    """Cx, Cy, amps, phis and durs are npts long; ints is npts-1 long, on every path."""

    npts = SMALL['npts']
    Cx, Cy, durs, ints, amps, phis, _ = chirp_pulse(npts, SMALL['dur'], SMALL['bwidth'], SMALL['smp'], pulse_type)
    for name, value in (('Cx', Cx), ('Cy', Cy), ('durs', durs), ('amps', amps), ('phis', phis)):
        assert isinstance(value, np.ndarray), name
        assert value.shape == (npts,), name
    assert isinstance(ints, np.ndarray)
    assert ints.shape == (npts - 1,)


def test_return_annotation_declares_the_optional_seventh_slot():
    """The declared shape is a fixed 7-tuple whose last slot may be None.

    `X | tuple[X, Y]` is what fixed arity forbids; this pins the 7-tuple, so a
    later edit cannot narrow its last slot and leave `frqs = None` undeclared.
    """

    annotation = chirp_pulse.__annotations__['return']
    assert annotation.startswith('tuple[')
    slots = [slot.strip() for slot in annotation[len('tuple[') : -1].split(',')]
    assert len(slots) == 7
    assert slots[:6] == ['np.ndarray'] * 6
    assert slots[6] == 'np.ndarray | None'


# --------------------------------------------------------------------------
# The nargout>6 guard
# --------------------------------------------------------------------------


@pytest.mark.parametrize('pulse_type', SALTIRE_TYPES)
def test_frqs_is_none_for_saltire(pulse_type):
    """The `.m`'s `nargout>6` guard refuses the seventh output for a saltire; `chirp_pulse` returns None."""

    frqs = chirp_pulse(SMALL['npts'], SMALL['dur'], SMALL['bwidth'], SMALL['smp'], pulse_type)[6]
    assert frqs is None


@pytest.mark.parametrize('pulse_type', ('wurst', 'wurst-adaptive', 'smoothed', 'smoothed-adaptive'))
def test_frqs_is_the_sweep_for_every_other_type(pulse_type):
    """The `.m`'s `frqs=bwidth*time_grid`, recomputed here rather than stored."""

    npts, bwidth = SMALL['npts'], SMALL['bwidth']
    frqs = chirp_pulse(npts, SMALL['dur'], bwidth, SMALL['smp'], pulse_type)[6]
    assert frqs is not None
    assert isinstance(frqs, np.ndarray)
    expected = bwidth * _time_grid(npts, '-adaptive' in pulse_type)
    assert np.array_equal(frqs, expected)


def test_saltire_no_longer_leaks_the_sub_chirps_sweep():
    """A saltire returns no sweep, where the smoothed call at the same arguments returns one.

    Without the guard, `frqs` here would be the inner smoothed call's sweep,
    `[-5000, -4959.84, -4919.68, ...]`, which is what the smoothed call returns.
    """

    saltire_frqs = chirp_pulse(250, 0.015, 10000, 20, 'saltire')[6]
    smoothed_frqs = chirp_pulse(250, 0.015, 10000, 20, 'smoothed')[6]
    assert saltire_frqs is None
    assert smoothed_frqs is not None
    assert smoothed_frqs[0] == pytest.approx(-5000.0)


# --------------------------------------------------------------------------
# The six defined outputs are MATLAB's
# --------------------------------------------------------------------------


def test_saltire_six_outputs_match_matlab():
    """Entry for entry against MATLAB R2026a.

    `durs`, `ints`, `Cy` and `phis` are MATLAB's to the last bit. `Cx` and
    `amps` pass through `cos` and MATLAB's `wrapToPi`, which round differently
    from NumPy's; measured, they differ in 2 of 8 entries by at most 1.4e-16
    relative.
    """

    Cx, Cy, durs, ints, amps, phis, frqs = chirp_pulse(
        SMALL['npts'], SMALL['dur'], SMALL['bwidth'], SMALL['smp'], 'saltire'
    )
    assert np.allclose(Cx, SALTIRE_CX_MATLAB, rtol=1e-15, atol=0.0)
    assert np.array_equal(Cy, SALTIRE_CY_MATLAB)
    assert np.array_equal(durs, SALTIRE_DURS_MATLAB)
    assert np.array_equal(ints, SALTIRE_INTS_MATLAB)
    assert np.allclose(amps, SALTIRE_AMPS_MATLAB, rtol=1e-15, atol=0.0)
    assert np.array_equal(phis, SALTIRE_PHIS_MATLAB)
    assert frqs is None


@pytest.mark.parametrize('pulse_type', SALTIRE_TYPES)
def test_saltire_six_outputs_reconstruct_from_the_smoothed_call(pulse_type):
    """The `.m`'s saltire branch, statement by statement, against an independent smoothed call.

    This is the second witness for the six outputs: the goldens above
    could in principle have been regenerated wrong, but this derivation cannot,
    because it re-does what the `.m` says the saltire branch is.
    """

    npts, dur, bwidth, smp = SMALL['npts'], SMALL['dur'], SMALL['bwidth'], SMALL['smp']
    smooth_type = pulse_type.replace('saltire', 'smoothed')
    inner_Cx, inner_Cy, inner_durs, inner_ints, _, _, _ = chirp_pulse(npts, dur, bwidth, smp, smooth_type)

    expected_Cy = np.zeros_like(inner_Cy)
    expected_amps = np.abs(inner_Cx)
    expected_phis = np.pi * (inner_Cx < 0)

    Cx, Cy, durs, ints, amps, phis, frqs = chirp_pulse(npts, dur, bwidth, smp, pulse_type)
    assert np.array_equal(Cx, inner_Cx)
    assert np.array_equal(Cy, expected_Cy)
    assert np.array_equal(durs, inner_durs)
    assert np.array_equal(ints, inner_ints)
    assert np.array_equal(amps, expected_amps)
    assert np.array_equal(phis, expected_phis)
    assert frqs is None


@pytest.mark.parametrize('pulse_type', SALTIRE_TYPES)
def test_saltire_phis_is_zero_at_small_because_cx_never_goes_negative(pulse_type):
    """The saltire branch sets `phis=pi*(Cx<0)`, so zeros here is a property of SMALL, not of the rule.

    At SMALL the inner chirp phase `pi*dur*bwidth*t^2` tops out at `pi/4`, so
    `Cx = amps*cos(phis)` is non-negative throughout and the pi flips never
    fire. The second assertion is what stops this reading as "phis is always
    zero" -- the rule is exercised at a realistic sweep two tests below.
    """

    Cx, _, _, _, _, phis, _ = chirp_pulse(SMALL['npts'], SMALL['dur'], SMALL['bwidth'], SMALL['smp'], pulse_type)
    assert not np.any(Cx < 0)
    assert np.array_equal(phis, np.zeros(SMALL['npts']))


# --------------------------------------------------------------------------
# The saltire phase carries the pi phase flips
# --------------------------------------------------------------------------

# A realistic PSYCHE saltire: the parameters of the three shipped psycosy_* examples, which reach
# chirp_pulse through experiments/spen/psycosy.py, the only call site that hard-codes 'saltire'.
# The inner chirp phase reaches pi*dur*bwidth/4 = 117.8 rad, so Cx changes sign many times.
PSYCHE = dict(npts=250, dur=0.015, bwidth=10000.0, smp=20)


@pytest.mark.parametrize('pulse_type', SALTIRE_TYPES)
def test_saltire_phis_is_pi_exactly_where_cx_is_negative(pulse_type):
    """The saltire branch of `chirp_pulse.m`: `Cy=zeros(size(Cy)); amps=abs(Cx); phis=pi*(Cx<0);`

    The phase is pi wherever `Cx` is negative. That is the sign information
    `amps=abs(Cx)` throws away, recovered as a phase.
    """

    Cx, _, _, _, _, phis, _ = chirp_pulse(PSYCHE['npts'], PSYCHE['dur'], PSYCHE['bwidth'], PSYCHE['smp'], pulse_type)
    assert np.any(Cx < 0)
    assert np.array_equal(phis, np.pi * (Cx < 0))
    assert set(np.unique(phis)) == {0.0, np.pi}


@pytest.mark.parametrize('pulse_type', SALTIRE_TYPES)
def test_the_saltire_polar_pair_reconstructs_its_own_cartesian_pair(pulse_type):
    """The consequence, stated as physics rather than as a formula.

    `(amps, phis)` and `(Cx, Cy)` are two representations of one waveform, so
    `amps*cos(phis)` must be `Cx`. A phase of zero throughout would give
    `amps*cos(0) = |Cx|`, a fully rectified waveform.
    """

    Cx, Cy, _, _, amps, phis, _ = chirp_pulse(
        PSYCHE['npts'], PSYCHE['dur'], PSYCHE['bwidth'], PSYCHE['smp'], pulse_type
    )
    assert np.array_equal(amps * np.cos(phis), Cx)
    assert np.allclose(amps * np.sin(phis), Cy, rtol=0.0, atol=1e-12)


# --------------------------------------------------------------------------
# The recursion carries nargout=4, so it is strict
# --------------------------------------------------------------------------


def test_recursive_call_passes_cartesian_only_true(monkeypatch):
    """Asserted, not inferred: the inner invocation's keyword is recorded.

    The module global is what the recursion resolves, so replacing it with a
    recorder that delegates to the captured original intercepts exactly the
    inner call and nothing else.
    """

    original = chirp_pulse_module.chirp_pulse
    seen: list[dict] = []

    def recorder(*args, **kwargs):
        seen.append(dict(kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(chirp_pulse_module, 'chirp_pulse', recorder)

    original(SMALL['npts'], SMALL['dur'], SMALL['bwidth'], SMALL['smp'], 'saltire')

    assert len(seen) == 1
    assert seen[0] == {'cartesian_only': True}


def test_undersampled_saltire_raises_where_smoothed_only_warns():
    """The sampling check fires as an error inside the recursion, because there nargout==4."""

    with pytest.raises(ValueError, match='insufficient number of points to sample the pulse.'):
        chirp_pulse(20, 0.015, 10000, 20, 'saltire')

    with pytest.warns(UserWarning, match='insufficient number of points'):
        chirp_pulse(20, 0.015, 10000, 20, 'smoothed', cartesian_only=False)


def test_outer_cartesian_only_false_does_not_soften_the_recursion():
    """The `.m`'s recursive call hard-codes four outputs and never consults the outer nargout."""

    with pytest.raises(ValueError, match='insufficient number of points to sample the pulse.'):
        chirp_pulse(20, 0.015, 10000, 20, 'saltire', cartesian_only=False)


def test_cartesian_only_selects_severity_and_changes_no_output():
    """The flag gates no computation: all seven outputs are identical either way.

    This is why the `compute_` prefix, which names a flag for the work it gates,
    does not apply to it.
    """

    args = (20, 0.015, 10000, 20, 'wurst')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        lenient = chirp_pulse(*args, cartesian_only=False)
    with pytest.raises(ValueError):
        chirp_pulse(*args, cartesian_only=True)

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        strict = chirp_pulse(500, 0.1, 2000, 20, 'wurst-adaptive', cartesian_only=True)
        relaxed = chirp_pulse(500, 0.1, 2000, 20, 'wurst-adaptive', cartesian_only=False)
    for a, b in zip(strict, relaxed):
        assert np.array_equal(a, b)
    assert lenient[6] is not None


def test_adequately_sampled_call_is_silent():
    """No warning and no raise when the sampling is adequate, either way round."""

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        for pulse_type in ALL_TYPES:
            chirp_pulse(SMALL['npts'], SMALL['dur'], SMALL['bwidth'], SMALL['smp'], pulse_type)
            chirp_pulse(SMALL['npts'], SMALL['dur'], SMALL['bwidth'], SMALL['smp'], pulse_type, cartesian_only=False)


# --------------------------------------------------------------------------
# The sampling adequacy check -- the default is the .m's nargout<7
# --------------------------------------------------------------------------

# Under-sampled on every non-saltire grid: the arguments of the one shipped call
# that is, whose largest phase jump on the uniform grid is 6.3467 rad.
UNDERSAMPLED = dict(npts=100, dur=0.1, bwidth=2000, smp=16)

# The shipped calls whose .m asks for fewer than seven outputs, as (npts, dur,
# bwidth, smp, pulse_type), at the arguments the examples pass.
# fmt: off
SHIPPED_STRICT_CALLS = (
    (1000, 0.015, 10000, 20, 'smoothed'),
    (250, 0.015, 10000, 20, 'saltire'),
    (1000, 0.015, 10000.0, 40, 'wurst'),
    (1000, 0.0015, 110000, 0.1, 'smoothed'),
    (500, 0.015, 15000, 40, 'wurst'),
    (500, 0.1, 2000, 20, 'wurst-adaptive'),
    (720, 360e-9, 50e6, 0, 'smoothed'),
)
# fmt: on


@pytest.mark.parametrize('pulse_type', ('wurst', 'wurst-adaptive', 'smoothed', 'smoothed-adaptive'))
def test_the_default_raises_on_a_phase_jump_above_pi(pulse_type):
    """The `.m`'s check errors when fewer than seven outputs are asked for, and most callers ask for fewer.

    MATLAB raised this message for `chirp_pulse(100,0.1,2000,16,'wurst')` with
    five outputs requested, and returned silently with seven.
    """

    args = (UNDERSAMPLED['npts'], UNDERSAMPLED['dur'], UNDERSAMPLED['bwidth'], UNDERSAMPLED['smp'], pulse_type)
    with pytest.raises(ValueError, match='insufficient number of points to sample the pulse.'):
        chirp_pulse(*args)


@pytest.mark.parametrize('args', SHIPPED_STRICT_CALLS)
def test_the_default_passes_every_shipped_call_without_such_a_jump(args):
    """No error and no warning at the shipped strict calls, whose jumps are all below pi."""

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        outputs = chirp_pulse(*args)
    assert len(outputs) == 7


def test_a_jump_of_exactly_pi_is_not_above_pi():
    """The `.m`'s check compares with a strict `>`, and this call's largest jump is `2*pi*2*0.25`, bit for bit `pi`."""

    largest_jump = np.max(2.0 * np.pi * np.abs(_matlab_symmetric_linspace(2.0, 4)) * np.diff(_time_grid(5, False)))
    assert largest_jump == np.pi
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        chirp_pulse(5, 1, 4, 2, 'wurst')


def test_false_warns_where_the_m_stays_silent_for_seven_outputs():
    """`cartesian_only=False` is `nargout=7`: the waveform comes back, the sweep intact, behind a warning."""

    args = (UNDERSAMPLED['npts'], UNDERSAMPLED['dur'], UNDERSAMPLED['bwidth'], UNDERSAMPLED['smp'], 'wurst')
    with pytest.warns(UserWarning, match='insufficient number of points'):
        _, _, _, _, amps, _, frqs = chirp_pulse(*args, cartesian_only=False)
    assert amps.shape == (UNDERSAMPLED['npts'],)
    assert np.array_equal(frqs, UNDERSAMPLED['bwidth'] * _time_grid(UNDERSAMPLED['npts'], adaptive=False))


# Where chirp_pulse.m refuses, as MATLAB R2025b answers: at bwidth=8, dur=1
# and smp=20, for npts from 3 to 40, [Cx,Cy]=chirp_pulse(...) refused below this npts and
# passed from it on. With seven outputs no npts was refused on the four types that have them.
MATLAB_FIRST_ACCEPTED_NPTS = {
    'wurst': 9,
    'wurst-adaptive': 8,
    'smoothed': 9,
    'smoothed-adaptive': 8,
    'saltire': 9,
    'saltire-adaptive': 8,
}

# The same measurement at single calls, as (arguments, refused with two outputs). Five outputs
# gave the same answer at every one, and seven outputs were accepted at every non-saltire one.
# fmt: off
MATLAB_REFUSALS = (
    ((100, 0.1, 2000, 16, 'wurst'), True),
    ((5, 1, 4, 2, 'wurst'), False),
    ((4, 1, 4, 2, 'wurst'), True),
    ((1000, 0.015, 10000, 20, 'smoothed'), False),
    ((250, 0.015, 10000, 20, 'saltire'), False),
    ((1000, 0.015, 10000, 40, 'wurst'), False),
    ((1000, 0.0015, 110000, 0.1, 'smoothed'), False),
    ((500, 0.015, 15000, 40, 'wurst'), False),
    ((500, 0.1, 2000, 20, 'wurst-adaptive'), False),
    ((720, 360e-9, 50e6, 0, 'smoothed'), False),
    ((20, 0.015, 10e3, 40, 'wurst'), True),
    ((20, 0.015, 1e3, 40, 'wurst'), False),
    ((20, 0.0015, 110000, 0.1, 'smoothed'), True),
    ((20, 0.0015, 10000, 0.1, 'smoothed'), False),
)
# fmt: on


@pytest.mark.parametrize('pulse_type', tuple(MATLAB_FIRST_ACCEPTED_NPTS))
def test_the_default_refuses_exactly_where_matlab_refuses_two_outputs(pulse_type):
    """Over the whole `npts` sweep, the default raises at the `npts` MATLAB refused, and only there."""

    refused = [npts for npts in range(3, 41) if _default_refuses(npts, 1, 8, 20, pulse_type)]
    assert refused == list(range(3, MATLAB_FIRST_ACCEPTED_NPTS[pulse_type]))


@pytest.mark.parametrize('pulse_type', ('wurst', 'wurst-adaptive', 'smoothed', 'smoothed-adaptive'))
def test_false_never_refuses_where_matlab_accepts_seven_outputs(pulse_type):
    """MATLAB refused no `npts` of the sweep with seven outputs, so `False` raises at none of them."""

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for npts in range(3, 41):
            chirp_pulse(npts, 1, 8, 20, pulse_type, cartesian_only=False)


@pytest.mark.parametrize(('args', 'matlab_refused'), MATLAB_REFUSALS)
def test_the_default_answers_each_call_as_matlab_answers_two_outputs(args, matlab_refused):
    """The shipped calls, the under-sampled ones, and the boundary of the check, against MATLAB's own answer."""

    assert _default_refuses(*args) is matlab_refused


@pytest.mark.parametrize('npts', (3, 4, 5, 8, 9, 16, 17, 33))
@pytest.mark.parametrize('pulse_type', ('wurst', 'smoothed', 'saltire'))
def test_the_uniform_grid_refuses_when_the_time_bandwidth_product_exceeds_the_intervals(npts, pulse_type):
    """On a uniform grid the largest jump is `2*pi*(bwidth/2)*dur/(npts-1)`, above pi when `bwidth*dur>npts-1`."""

    dur, bwidth = 1, 16
    assert _default_refuses(npts, dur, bwidth, 20, pulse_type) is (bwidth * dur > npts - 1)


def _default_refuses(npts, dur, bwidth, smp, pulse_type):
    """Whether `chirp_pulse` at its default raises the sampling error; any other outcome fails the test."""

    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            chirp_pulse(npts, dur, bwidth, smp, pulse_type)
    except ValueError as error:
        assert str(error) == 'insufficient number of points to sample the pulse.'
        return True
    return False


# --------------------------------------------------------------------------
# The smoothed fade -- linspace(0,pi/2,1) is pi/2 in MATLAB
# --------------------------------------------------------------------------

# The arguments experiments/spen/spendosy.py and spendosycosy.py pass for the
# three shipped ufdosy* examples: pulsenpoints=1000, smfactor=0.1, 'smoothed'.
UFDOSY = dict(npts=1000, dur=0.0015, bwidth=110000.0, smp=0.1)


def test_the_ufdosy_arguments_fade_exactly_one_point_each_side():
    """`np_do_smooth=nnz(time_grid>(50-smp)/100)`: only `t = 0.5` exceeds `(50-0.1)/100`, so it is 1."""

    time_grid = _time_grid(UFDOSY['npts'], adaptive=False)
    assert int(np.sum(time_grid > (50.0 - UFDOSY['smp']) / 100.0)) == 1


def test_a_single_fade_point_leaves_the_envelope_flat_as_in_matlab():
    """MATLAB: `amps` is `53805.984403715527` at every one of the 1000 points.

    `linspace(0,pi/2,1)` is `pi/2` in MATLAB, so `fade_in = sin(pi/2) = 1`.
    NumPy's `linspace(0,pi/2,1)` is `0`, which would zero the first and last
    slice of the encoding chirp.
    """

    _, _, _, _, amps, _, _ = chirp_pulse(UFDOSY['npts'], UFDOSY['dur'], UFDOSY['bwidth'], UFDOSY['smp'], 'smoothed')
    assert amps.shape == (1000,)
    assert np.all(amps == 53805.984403715527)


def test_the_edge_slices_of_the_ufdosy_chirp_match_matlab():
    """MATLAB: `Cx(1) = Cx(end) = -38046.576440284691`, `Cy(1) = Cy(end) = -38046.576440285033`.

    The phase there is `pi*dur*bwidth/4 = 129.6 rad`, so one ulp of phase is
    about 3e-14 of the amplitude; the tolerance is sized to that.
    """

    Cx, Cy, _, _, _, _, _ = chirp_pulse(UFDOSY['npts'], UFDOSY['dur'], UFDOSY['bwidth'], UFDOSY['smp'], 'smoothed')
    assert np.allclose(Cx[[0, -1]], -38046.576440284691, rtol=1e-12, atol=0.0)
    assert np.allclose(Cy[[0, -1]], -38046.576440285033, rtol=1e-12, atol=0.0)


def test_a_fade_of_two_or_more_points_still_starts_from_zero():
    """`sin(linspace(0,pi/2,n))` starts at `sin(0) = 0` for any n > 1, on both sides.

    At SMALL `np_do_smooth` is 2, so the fade is `[0 1]` and the envelope is
    `[0 1 1 1 1 1 1 0]` times the calibration `2*pi*sqrt(bwidth/dur)`.
    """

    _, _, _, _, amps, _, _ = chirp_pulse(SMALL['npts'], SMALL['dur'], SMALL['bwidth'], SMALL['smp'], 'smoothed')
    expected = 2.0 * np.pi * np.sqrt(SMALL['bwidth'] / SMALL['dur']) * np.array([0, 1, 1, 1, 1, 1, 1, 0.0])
    assert np.array_equal(amps, expected)


@pytest.mark.parametrize('pulse_type', ('wurst', 'wurst-adaptive'))
def test_a_single_point_pulse_samples_the_end_of_the_sweep_as_in_matlab(pulse_type):
    """MATLAB: `chirp_pulse(1,1e-3,1000,2,type)` gives `frqs = 500`, not `-500`.

    `linspace(-0.5,0.5,1)` and `linspace(-1,1,1)` are the END points in MATLAB,
    so the one-point grid is `t = 0.5` on both time grids. Measured outputs:
    `frqs = 500`, `amps = 0`, `phis = 0.78539816339744828`, `durs = 0.001`,
    and an empty `ints`.
    """

    Cx, Cy, durs, ints, amps, phis, frqs = chirp_pulse(1, 1e-3, 1000.0, 2, pulse_type)
    assert np.array_equal(frqs, np.array([500.0]))
    assert np.array_equal(amps, np.array([0.0]))
    assert np.array_equal(phis, np.array([0.78539816339744828]))
    assert np.array_equal(durs, np.array([0.001]))
    assert ints.shape == (0,)


# fmt: off
SMALL_FRQS_MATLAB = {
    'wurst': np.array([-500.0, -357.1428571428571, -214.28571428571428, -71.42857142857143,
                       71.42857142857143, 214.28571428571428, 357.1428571428571, 500.0]),
    'wurst-adaptive': np.array([-500.0, -388.48475212045605, -264.8423393619529, -116.1840401212704,
                                116.1840401212704, 264.8423393619529, 388.48475212045605, 500.0]),
}
SMALL_INTS_MATLAB = {
    'wurst': SALTIRE_INTS_MATLAB,
    'wurst-adaptive': np.array([0.00011151524787954392, 0.0001236424127585032, 0.0001486582992406825,
                                0.0002323680802425408, 0.0001486582992406825, 0.0001236424127585032,
                                0.00011151524787954392]),
}
# fmt: on


@pytest.mark.parametrize('pulse_type', ('wurst', 'wurst-adaptive'))
def test_the_time_grid_is_matlabs_to_the_last_bit(pulse_type):
    """`frqs = bwidth*time_grid` and `ints = dur*diff(time_grid)` equal MATLAB's exactly.

    NumPy's `linspace` computes `start + i*step`, and a grid built by it differs
    from MATLAB's in 5 of these 8 `frqs` and 4 of these 7 `ints`, each by an ulp.
    """

    _, _, _, ints, _, _, frqs = chirp_pulse(SMALL['npts'], SMALL['dur'], SMALL['bwidth'], SMALL['smp'], pulse_type)
    assert np.array_equal(frqs, SMALL_FRQS_MATLAB[pulse_type])
    assert np.array_equal(ints, SMALL_INTS_MATLAB[pulse_type])


# --------------------------------------------------------------------------
# The WURST envelope -- a negative base to a non-integer power
# --------------------------------------------------------------------------

# An adequately sampled WURST with a non-integer power: max phi_jump is
# 2*pi*1000*0.1/499 = 1.26, below pi, so no sampling diagnostic fires.
WURST_NONINTEGER = dict(npts=500, dur=0.1, bwidth=2000.0, smp=2.5)

# MATLAB amps at 0-based indices 0, 1, 100, 249, 250, 499
# fmt: off
WURST_NONINTEGER_AMPS_MATLAB = {
    'wurst': np.array([0.0, 0.044024622791275551, 366.66805416931595,
                       888.57609361523339, 888.57609361523339, 0.0]),
    'wurst-adaptive': np.array([0.0, 0.024788908333780654, 248.37575746713424,
                                888.55259841981206, 888.55259841981206, 0.0]),
}
# fmt: on


@pytest.mark.parametrize('pulse_type', ('wurst', 'wurst-adaptive'))
def test_a_non_integer_wurst_power_is_finite_and_matches_matlab(pulse_type):
    """MATLAB returns a real, finite waveform; `isreal(amps)` and `all(isfinite(...))` were both 1.

    In MATLAB `sin(pi*t).^2.5` is complex for `t < 0` and `abs()` of it is
    `|sin(pi*t)|^2.5`. NumPy's real power there is NaN over the whole first
    half, which `polar2cartesian`'s grumble refuses.
    """

    npts, dur, bwidth, smp = (WURST_NONINTEGER[k] for k in ('npts', 'dur', 'bwidth', 'smp'))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        Cx, Cy, _, _, amps, _, _ = chirp_pulse(npts, dur, bwidth, smp, pulse_type)
    assert np.all(np.isfinite(Cx)) and np.all(np.isfinite(Cy)) and np.all(np.isfinite(amps))
    time_grid = _time_grid(npts, '-adaptive' in pulse_type)
    expected = 2.0 * np.pi * np.sqrt(bwidth / dur) * (1.0 - np.abs(np.sin(np.pi * time_grid)) ** smp)
    assert np.allclose(amps, expected, rtol=0.0, atol=1e-12)
    peak = np.max(amps)
    got = amps[[0, 1, 100, 249, 250, 499]]
    assert np.allclose(got, WURST_NONINTEGER_AMPS_MATLAB[pulse_type], rtol=0.0, atol=1e-14 * peak)


def test_the_literal_real_power_is_nan_on_the_negative_half():
    """Negative control: NumPy's real power on the `.m`'s operand order."""

    time_grid = _time_grid(WURST_NONINTEGER['npts'], adaptive=False)
    with np.errstate(invalid='ignore'):
        literal = 1.0 - np.abs(np.sin(np.pi * time_grid) ** WURST_NONINTEGER['smp'])
    assert np.all(np.isnan(literal[time_grid < 0]))
    assert not np.any(np.isnan(literal[time_grid > 0]))


# --------------------------------------------------------------------------
# A whole-number float point count, and cartesian_only's validation
# --------------------------------------------------------------------------


@pytest.mark.parametrize('pulse_type', ALL_TYPES)
@pytest.mark.parametrize('as_float', (float, np.float64, np.float32))
def test_a_whole_number_float_point_count_equals_the_integer_call(pulse_type, as_float):
    """`mod(npts,1)~=0` admits 250.0 in MATLAB, and every one of the seven outputs is the integer call's, exactly."""

    expected = chirp_pulse(250, 0.015, 10000, 20, pulse_type)
    actual = chirp_pulse(as_float(250), 0.015, 10000, 20, pulse_type)
    for actual_output, expected_output in zip(actual, expected, strict=True):
        if expected_output is None:
            assert actual_output is None
        else:
            np.testing.assert_array_equal(actual_output, expected_output)


def test_the_failing_call_returns_a_chirp_of_that_length():
    """chirp_pulse(250.0, 0.015, 10000, 20, 'smoothed') returns a chirp of 250 points."""

    Cx, _, durs, ints, _, _, _ = chirp_pulse(250.0, 0.015, 10000, 20, 'smoothed')
    assert Cx.shape == (250,)
    assert durs.shape == (250,)
    assert ints.shape == (249,)


def test_a_numpy_integer_point_count_still_works():
    expected = chirp_pulse(250, 0.015, 10000, 20, 'wurst')
    actual = chirp_pulse(np.int64(250), 0.015, 10000, 20, 'wurst')
    for actual_output, expected_output in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(actual_output, expected_output)


def test_a_fractional_point_count_is_still_refused():
    with pytest.raises(ValueError, match='npts must be a finite positive real integer'):
        chirp_pulse(250.5, 0.015, 10000, 20, 'smoothed')


@pytest.mark.parametrize('cartesian_only', (None, 0, 1, 'no', 'yes', 0.0, 1.0, [True], np.array(True)))
def test_a_cartesian_only_that_is_not_a_boolean_is_refused(cartesian_only):
    """A non-boolean is refused, rather than selecting the severity by its truthiness."""

    with pytest.raises(ValueError, match='cartesian_only must be True or False'):
        chirp_pulse(100, 0.1, 2000, 16, 'wurst', cartesian_only=cartesian_only)


@pytest.mark.parametrize('cartesian_only', (True, False, np.True_, np.False_))
def test_a_boolean_cartesian_only_is_accepted(cartesian_only):
    """Python and NumPy booleans pass; the call is adequately sampled, so the severity is not reached."""

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        outputs = chirp_pulse(250, 0.015, 10000, 20, 'wurst', cartesian_only=cartesian_only)
    assert len(outputs) == 7
