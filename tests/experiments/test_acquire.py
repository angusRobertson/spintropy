"""Contract tests for acquire().

The first subject here is MATLAB's pass-by-value semantics for `parameters`.
`acquire.m` writes into that structure three times -- the decoupled `rho0`, the
Fokker-Planck-projected `homodec_oper`, and the dead-time-advanced `rho0` --
and MATLAB discards all three on return. acquire() has to reproduce that, which
means the writes must be visible for the rest of the call and invisible outside
it. Both halves are load-bearing and both are tested here: dropping the second
leaks state into the caller, dropping the first breaks the FID.

The second subject is the H, R, K type check. Spinach's grumbler asks
`isnumeric` and `ismatrix`, and the polyadic class overloads both to true, so a
polyadic Liouvillian passes and `evolution` forwards it to `krylov`. That is
how `gridfree` hands over its operators when `sys.enable` contains 'polyadic'.
The oracle is an identity: a polyadic and its inflated matrix are the same
operator, so the two FIDs must agree.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Polyadic, acquire, assume, basis, create, hamiltonian, kinetics, relaxation, state


@pytest.fixture(scope='module')
def two_spin_system():
    """A two-proton scalar-coupled system, the cheapest thing acquire() will run on."""
    sys_spec = {'magnet': 14.1, 'isotopes': ['1H', '1H'], 'output': 'hush'}
    inter_spec = {'zeeman': {'scalar': [1.0, 5.0]}, 'coupling': {'scalar': [[0, 7.0], [0, 0]]}}
    bas_spec = {
        'formalism': 'sphten-liouv',
        'approximation': 'IK-2',
        'connectivity': 'scalar_couplings',
        'prox_level': 1,
    }
    spin_system = assume(basis(create(sys_spec, inter_spec), bas_spec), 'nmr')
    H, _ = hamiltonian(spin_system)
    return spin_system, H, relaxation(spin_system), kinetics(spin_system)


def make_parameters(spin_system, **extra):
    """A minimal, valid parameter set for acquire()."""
    parameters: dict = {
        'sweep': 5000.0,
        'npoints': 16,
        'rho0': state(spin_system, 'L+', '1H'),
        'coil': state(spin_system, 'L+', '1H'),
        'decouple': [],
    }
    parameters.update(extra)
    return parameters


def test_acquire_returns_a_finite_fid_of_the_requested_length(two_spin_system):
    """The basic contract, so a failure below is not just a broken fixture."""
    spin_system, H, R, K = two_spin_system
    parameters = make_parameters(spin_system)

    fid = acquire(spin_system, parameters, H, R, K)

    assert fid.shape == (parameters['npoints'],)
    assert np.isfinite(fid).all()


def test_acquire_leaves_the_callers_rho0_untouched(two_spin_system):
    """`parameters.rho0` is advanced on MATLAB's by-value copy, not the caller's."""
    spin_system, H, R, K = two_spin_system
    rho0 = state(spin_system, 'L+', '1H')
    parameters = make_parameters(spin_system, rho0=rho0, dead_time=1e-3)

    acquire(spin_system, parameters, H, R, K)

    # Identity, not equality: the caller's object must not have been replaced
    assert parameters['rho0'] is rho0


def test_acquire_adds_no_keys_to_the_callers_parameters(two_spin_system):
    """Nothing acquire() computes internally may appear in the caller's dict."""
    spin_system, H, R, K = two_spin_system
    parameters = make_parameters(spin_system, dead_time=1e-3)
    before = set(parameters)

    acquire(spin_system, parameters, H, R, K)

    assert set(parameters) == before


def test_acquire_is_repeatable_on_one_parameters_dict(two_spin_system):
    """Two calls on the same dict must give the same FID, as they do in MATLAB.

    This is the test that fails loudly on a pass-by-reference defect: if the
    dead time advanced `rho0` in place, the second call would start from the
    already-evolved state and return a completely different spectrum, silently.
    """
    spin_system, H, R, K = two_spin_system
    parameters = make_parameters(spin_system, dead_time=1e-3)

    first = acquire(spin_system, parameters, H, R, K)
    second = acquire(spin_system, parameters, H, R, K)

    assert np.array_equal(first, second)


def test_acquire_does_not_reproject_a_homodecoupling_operator(two_spin_system):
    """`homodec_oper` is kron'd into Fokker-Planck space, which must happen once.

    A leaked projection makes the second call kron the *already projected*
    operator, so its dimension is wrong by a factor of `spc_dim` and the
    Liouvillian sum raises. Loud rather than silent, but the same defect.
    """
    spin_system, H, R, K = two_spin_system
    homodec_oper = sps.eye(H.shape[0], format='csc')
    parameters = make_parameters(
        spin_system,
        spc_dim=1,
        homodec_oper=homodec_oper,
        homodec_pwr=0.0,
    )

    acquire(spin_system, parameters, H, R, K)
    acquire(spin_system, parameters, H, R, K)

    assert parameters['homodec_oper'] is homodec_oper


def test_acquire_still_uses_the_advanced_state_within_the_call(two_spin_system):
    """The localisation must not sever the writes from their own call.

    `rho0` is advanced through the dead time and then handed to `evolution()`.
    If the copy were taken per-write rather than at entry, the dead time would
    be computed and discarded, and a non-zero dead time would stop changing
    the answer -- which is how a "fix" for the leak could break the physics.
    """
    spin_system, H, R, K = two_spin_system

    without_dead_time = acquire(spin_system, make_parameters(spin_system), H, R, K)
    with_dead_time = acquire(spin_system, make_parameters(spin_system, dead_time=1e-3), H, R, K)

    assert not np.array_equal(without_dead_time, with_dead_time)


def _gridfree_style_generators(spin_system, H, K):
    """H, R, K as unopened polyadics, in the shape gridfree() builds them.

    Three lab-space points; a rotation-like diagonal generator on the lab space
    and a non-trivial relaxation diagonal on the spin space, so that every one
    of the three operands carries something the FID can see.
    """
    spc_dim = 3
    spn_dim = H.shape[0]
    lab_eye = sps.eye(spc_dim, format='csc')
    rotation = 2 * np.pi * 200 * sps.diags([-1.0, 0.0, 1.0], format='csc')
    damping = sps.diags(-30.0 * np.arange(spn_dim), format='csc')

    H_poly = Polyadic([[lab_eye, H]]) + Polyadic([[rotation, sps.eye(spn_dim, format='csc')]])
    R_poly = Polyadic([[lab_eye, damping]])
    K_poly = Polyadic([[lab_eye, K]])

    projector = sps.csc_matrix(([1.0], ([0], [0])), shape=(spc_dim, 1))
    rho = sps.kron(projector, sps.csc_matrix(state(spin_system, 'L+', '1H')), format='csc')
    return H_poly, R_poly, K_poly, rho


def test_acquire_accepts_polyadic_generators(two_spin_system):
    """Polyadic H, R, K pass the grumble, as @polyadic's isnumeric/ismatrix make them."""
    spin_system, H, _, K = two_spin_system
    H_poly, R_poly, K_poly, rho = _gridfree_style_generators(spin_system, H, K)
    parameters = make_parameters(spin_system, rho0=rho, coil=rho)

    assert isinstance(H_poly, Polyadic)
    assert isinstance(R_poly, Polyadic)
    assert isinstance(K_poly, Polyadic)

    fid_polyadic = acquire(spin_system, parameters, H_poly, R_poly, K_poly)
    fid_inflated = acquire(spin_system, parameters, H_poly.inflate(), R_poly.inflate(), K_poly.inflate())

    assert fid_polyadic.shape == (parameters['npoints'],)
    np.testing.assert_allclose(fid_polyadic, fid_inflated, rtol=0, atol=1e-10)


def test_acquire_rejects_a_logical_matrix(two_spin_system):
    """MATLAB's `isnumeric(true(n))` is false, so a logical H is not a matrix to acquire.m."""
    spin_system, H, R, K = two_spin_system
    parameters = make_parameters(spin_system)

    with pytest.raises(ValueError, match='H, R and K arguments must be matrices.'):
        acquire(spin_system, parameters, H.astype(bool), R, K)
