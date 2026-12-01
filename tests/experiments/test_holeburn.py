"""Tests for experiments/holeburn.py.

Target: src/spintropy/experiments/holeburn.py

holeburn projects its pulse operators into the spatial space, as Spinach does:

```matlab
Ep=operator(spin_system,'L+',parameters.spins{1});
Ep=kron(speye(parameters.spc_dim),Ep);
Ex=(Ep+Ep')/2; Ey=(Ep-Ep')/2i;
```

`L` already carries the spatial factor when the context has one, and so does
`parameters.rho0`; without the kron `Ex` and `Ey` would not, and
`shaped_pulse_af` would reject the call before building a single propagator.
The kron is a no-op under every context this repo ships an example for --
`powder`, `liquid`, `crystal` and `device` all set `spc_dim = 1` -- so what the
line adds is capability, not a number.

Both facts are checked here, and the **order** of the kron with them: the
spatial factor is outer and the spin factor inner, which would be silently
wrong if reversed. Nothing else about the function moves, so the surrounding
calls are stood in for rather than run: a real hole-burning simulation is an
ESR powder average and belongs to the example corpus.

Nothing here has been compared against MATLAB.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy.experiments import holeburn as holeburn_module
from spintropy.experiments.holeburn import holeburn

# A small, deliberately non-Hermitian raising operator, so that Ex and Ey are
# distinguishable and a transposed kron cannot pass by symmetry
EP = sps.csc_matrix(np.array([[0.0, 2.0, 0.0], [0.0, 0.0, 3.0], [0.0, 0.0, 0.0]], dtype=complex))

SPIN_SYSTEM = {'bas': {'formalism': 'sphten-liouv'}}

FID = np.array([1.0 + 2.0j, 3.0 - 1.0j])


def _parameters(spc_dim):
    """Everything `holeburn.m`'s grumble insists on, plus spc_dim."""

    return {
        'spc_dim': spc_dim,
        'spins': ['1H'],
        'pulse_frq': np.array([1000.0]),
        'pulse_pwr': np.array([5.0e4]),
        'pulse_dur': np.array([1.0e-3]),
        'pulse_phi': 0.0,
        'pulse_rnk': 2,
        'offset': 100.0,
        'rho0': np.ones(3 * spc_dim, dtype=complex),
        'coil': np.ones(3 * spc_dim, dtype=complex),
        'method': 'expm',
        'sweep': 1.0e4,
        'npoints': 2,
    }


@pytest.fixture
def recorded(monkeypatch):
    """Stand in for the four functions holeburn calls, and record their arguments."""

    seen: dict = {}

    def fake_operator(_spin_system, opspec, spins):
        seen['operator'] = (opspec, spins)
        return EP

    def fake_shaped_pulse_af(_spin_system, L, Ex, Ey, rho, frq, *_rest):
        seen['L'] = L
        seen['Ex'] = Ex
        seen['Ey'] = Ey
        seen['rho'] = rho
        seen['frq'] = frq
        return rho, None, None

    def fake_step(_spin_system, operator_matrix, rho, angle):
        seen['step'] = (operator_matrix, angle)
        return rho

    def fake_acquire(_spin_system, parameters, *_rest):
        seen['acquire_rho0'] = parameters['rho0']
        return FID

    monkeypatch.setattr(holeburn_module, 'operator', fake_operator)
    monkeypatch.setattr(holeburn_module, 'shaped_pulse_af', fake_shaped_pulse_af)
    monkeypatch.setattr(holeburn_module, 'step', fake_step)
    monkeypatch.setattr(holeburn_module, 'acquire', fake_acquire)
    return seen


def _dense(matrix):
    return matrix.toarray() if hasattr(matrix, 'toarray') else np.asarray(matrix)


def _run(spc_dim):
    zeros = sps.csc_matrix((3 * spc_dim, 3 * spc_dim), dtype=complex)
    return holeburn(SPIN_SYSTEM, _parameters(spc_dim), zeros, zeros, zeros)


# --------------------------------------------------------------------------
# The spatial projection
# --------------------------------------------------------------------------


def test_a_unit_spatial_dimension_leaves_the_operators_exactly_as_they_were(recorded):
    """`kron(speye(1), Ep) == Ep`, so no shipped example sees the kron.

    The `powder`, `liquid`, `crystal` and `device` contexts all set
    `parameters['spc_dim'] = 1`, and both shipped holeburn examples route
    through `powder`.
    """

    _run(1)

    Ep = _dense(EP)
    assert np.array_equal(_dense(recorded['Ex']), (Ep + Ep.conj().T) / 2)
    assert np.array_equal(_dense(recorded['Ey']), (Ep - Ep.conj().T) / 2j)


def test_a_spatial_context_gets_operators_of_the_fokker_planck_size(recorded):
    """The capability the kron adds: `Ex` and `Ey` match `L` and `rho0`.

    Without the kron these stay 3x3 while `rho0` is 12 long, and
    `shaped_pulse_af._grumble` raises 'L0, Lx, Ly must be square matrices of
    the same size.' before any propagator is built.
    """

    _run(4)

    assert recorded['Ex'].shape == (12, 12)
    assert recorded['Ey'].shape == (12, 12)


def test_the_spatial_factor_is_outer_and_the_spin_factor_inner(recorded):
    """`kron(speye(spc_dim), Ep)`, in that order -- the half no shape check sees.

    Reversing the arguments gives a matrix of the same shape with the same
    entries in different places, which no shape check can catch.
    """

    _run(3)

    Ep = _dense(EP)
    eye = np.eye(3)
    want_x = np.kron(eye, (Ep + Ep.conj().T) / 2)
    swapped_x = np.kron((Ep + Ep.conj().T) / 2, eye)

    assert np.array_equal(_dense(recorded['Ex']), want_x)
    assert not np.array_equal(want_x, swapped_x)
    assert np.array_equal(_dense(recorded['Ey']), np.kron(eye, (Ep - Ep.conj().T) / 2j))


def test_the_projected_operators_stay_sparse(recorded):
    """`kron(speye(...),...)` is sparse in MATLAB too, and `operator` returns csc."""

    _run(3)

    assert sps.issparse(recorded['Ex'])
    assert sps.issparse(recorded['Ey'])


# --------------------------------------------------------------------------
# The rest of the sequence
# --------------------------------------------------------------------------


def test_the_soft_pulse_frequency_is_offset_corrected(recorded):
    """`parameters.pulse_frq=parameters.pulse_frq-parameters.offset`."""

    _run(1)
    assert np.array_equal(recorded['frq'], np.array([1000.0 - 100.0]))


def test_the_hard_pulse_is_a_pi_over_two_about_ey(recorded):
    """`parameters.rho0=step(spin_system,Ey,rho,pi/2)`."""

    _run(1)
    operator_matrix, angle = recorded['step']
    assert angle == pytest.approx(np.pi / 2)
    assert np.array_equal(_dense(operator_matrix), _dense(recorded['Ey']))


def test_the_raising_operator_is_requested_for_the_irradiated_spins(recorded):
    """`operator(spin_system,'L+',parameters.spins{1})`."""

    _run(1)
    assert recorded['operator'] == ('L+', '1H')


def test_the_fid_is_whatever_acquire_returned(recorded):
    """`fid=acquire(spin_system,parameters,H,R,K)`."""

    assert np.array_equal(_run(1), FID)


# --------------------------------------------------------------------------
# The grumble
# --------------------------------------------------------------------------


def test_a_zeeman_hilb_system_is_converted_rather_than_refused(recorded):
    """The formalism clause stands, but `sim2liouv` runs ahead of it.

    The FIRST statement of `holeburn.m` is
    `[spin_system,parameters,H,R,K]=sim2liouv(...)`, so a zeeman-hilb system
    has become zeeman-liouv by the time `grumble` reads the formalism, and the
    clause is unreachable for it. The clause still catches the formalisms
    `sim2liouv` does not convert.

    `sim2liouv` projects the unit state out of a non-empty R, and `unit_state`
    reads `comp.mults`, so the stand-in system carries it.
    """

    hdim = 2
    zbas = np.array([[1], [2]])
    system = {
        'bas': {'formalism': 'zeeman-hilb', 'basis': sps.csc_matrix(zbas)},
        'comp': {'mults': np.array([hdim])},
        'sys': {'output': 'hush'},
    }
    zeros = sps.csc_matrix((hdim, hdim), dtype=complex)

    parameters = _parameters(1)
    parameters['rho0'] = np.eye(hdim, dtype=complex)
    parameters['coil'] = np.eye(hdim, dtype=complex)
    holeburn(system, parameters, zeros, zeros, zeros)

    # The caller's structure is untouched, and the conversion happened inside
    assert system['bas']['formalism'] == 'zeeman-hilb'


def test_a_wavefunction_formalism_is_still_refused(recorded):
    """`sim2liouv` passes zeeman-wavef through, so the clause still fires."""

    system = {'bas': {'formalism': 'zeeman-wavef'}, 'sys': {'output': 'hush'}}
    zeros = sps.csc_matrix((3, 3), dtype=complex)
    with pytest.raises(ValueError, match='only available in Liouville space'):
        holeburn(system, _parameters(1), zeros, zeros, zeros)


def test_a_missing_pulse_rank_is_refused(recorded):
    zeros = sps.csc_matrix((3, 3), dtype=complex)
    parameters = _parameters(1)
    del parameters['pulse_rnk']
    with pytest.raises(ValueError, match='pulse_rnk'):
        holeburn(SPIN_SYSTEM, parameters, zeros, zeros, zeros)


def test_the_caller_keeps_the_state_it_passed(recorded, monkeypatch):
    """holeburn.m writes parameters.rho0 on its own copy; acquire() still reads the pulsed state."""

    pulsed = np.array([5.0, 6.0, 7.0], dtype=complex)
    monkeypatch.setattr(holeburn_module, 'step', lambda *_args: pulsed)
    zeros = sps.csc_matrix((3, 3), dtype=complex)
    parameters = _parameters(1)
    before = dict(parameters)
    holeburn(SPIN_SYSTEM, parameters, zeros, zeros, zeros)
    assert parameters.keys() == before.keys()
    assert parameters['rho0'] is before['rho0']
    assert recorded['acquire_rho0'] is pulsed
