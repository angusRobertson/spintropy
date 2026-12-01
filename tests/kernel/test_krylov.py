"""Contract tests for src/spintropy/kernel/krylov.py.

`krylov.m`'s formalism gate admits the three state-vector formalisms:

    if ~ismember(spin_system.bas.formalism,{'sphten-liouv','zeeman-liouv',...
                                            'zeeman-wavef'})
        error('this function requires a state vector based formalism.');

`evolution.py` admits `zeeman-wavef` and forwards to `krylov()` from six
sites, so a wavefunction system taking any of those routes reaches this gate.
On a one-spin system built by `create()` + `basis()`:

    zeeman-wavef -> ran
    zeeman-hilb  -> ValueError: this function requires a state vector based formalism.

Every output arm calls `step()`, and `step.py` selects the
exponential-times-vector route for all three state-vector formalisms, as
`step.m`'s `expm_times_vec` test does; in `zeeman-wavef` the same code means
different objects, which is what the `.m`'s header note says. So the tests below
check the propagation against `propagator()` powers rather than against a
Liouville-space reference: `trajectory` agrees to 1.1e-16 and the wavefunction
norm is preserved exactly.

**Stacked states in `'multichannel'`.**
`krylov.m` preallocates `zeros([size(coil,2) (nsteps+1) size(rho,2)])` and
assigns `answer(:,n,:)=gather(coil'*rho)`, so a stack of k initial states gives a
channels-by-time-by-states array and a single state keeps the channels-by-time
matrix, because MATLAB drops a trailing singleton. `krylov()` spells that drop as
an explicit `answer[:, :, 0]`, never `np.squeeze`. The four multichannel tests
of this file (five cases) pin the stack layout, the collapse when
`nchan == nsteps + 1`, a one-channel stack keeping its channel axis, and a
one-channel or zero-step single state keeping both of its axes.

**'refocus' on a real stack, and on the caller's array.**
The `.m`'s refocus loop assigns ``rho(:,n:end)=step(...)`` into MATLAB's
by-value ``rho``. MATLAB promotes a real stack to complex there, stores an
array whose imaginary part is all zero as real again, and never touches the
caller's array. Slice-assigning ``step()``'s ``complex128`` output into the
caller's own ndarray would drop every imaginary part of a ``float64`` stack,
with only a ``ComplexWarning``, and overwrite any stack in place. The arm
evolves a copy. It promotes the copy when ``step()`` returns complex, and
after each assignment it narrows a stack with no imaginary part back to real,
so the answer is complex exactly when MATLAB's is. The five refocus tests of
this file (13 cases) use MATLAB R2026a classes and values for the same
hand-built input. Four of the cases need the narrowing: two real stacks whose
steps are all zero or in the null space of ``L``, and two ``complex()`` stacks
that MATLAB narrows, come back ``complex128`` without it where MATLAB's answer
is real.

**A float step count.** ``krylov.m``'s step count is a double. MATLAB R2025b
gives the same answer for 3, 3.0 and single(3), refuses 3.5 with 'Size inputs must
be integers.' wherever the count sizes an array, and in ``'final'``, which only
multiplies by it, keeps 3.5 and keeps the single class of the product. The tests
at the end of this file pin the whole-valued floats, the refusal of a fraction,
and a ``'final'`` that keeps the fraction.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.linalg
import scipy.sparse

from spintropy import basis, create, krylov, operator, propagator, state

# A one-spin propagation is exact to machine precision, so these are floors
RTOL = 1e-12
ATOL = 1e-12

# The three formalisms the live grumble admits, and the one it refuses
STATE_VECTOR_FORMALISMS = ('sphten-liouv', 'zeeman-liouv', 'zeeman-wavef')


def _dense(x):
    """Densify a sparse or dense operator."""
    return x.toarray() if hasattr(x, 'toarray') else np.asarray(x)


def _system(formalism):
    """A hushed one-proton system in the requested formalism."""
    spin_system = create({'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}, {'zeeman': {'scalar': [0.0]}})
    return basis(spin_system, {'formalism': formalism, 'approximation': 'none'})


@pytest.fixture(scope='module')
def wavefunction_system():
    """The wavefunction formalism, which the gate admits."""
    return _system('zeeman-wavef')


@pytest.fixture(scope='module')
def liouville_system():
    """A Liouville-space formalism, as the control."""
    return _system('sphten-liouv')


@pytest.mark.parametrize('formalism', STATE_VECTOR_FORMALISMS)
def test_every_state_vector_formalism_is_admitted(formalism):
    """The gate is the .m's three-element list."""

    # A single step must be reached rather than refused at the grumble
    spin_system = _system(formalism)
    generator = operator(spin_system, 'Lz', '1H')
    dimension = _dense(generator).shape[0]
    rho = np.zeros((dimension, 1), dtype=complex)
    rho[0, 0] = 1.0
    assert krylov(spin_system, generator, None, rho, 1e-4, 2, 'final').shape == (dimension, 1)


def test_a_hilbert_density_matrix_formalism_is_still_refused():
    """zeeman-hilb, a density-matrix formalism, is refused by the .m's state-vector gate."""

    # The message is the .m's, word for word
    spin_system = _system('zeeman-hilb')
    generator = np.diag([1.0, -1.0]).astype(complex)
    rho = np.array([[1.0], [0.0]], dtype=complex)
    with pytest.raises(ValueError, match=r'^this function requires a state vector based formalism\.$'):
        krylov(spin_system, generator, None, rho, 1e-4, 2, 'final')


def test_the_wavefunction_trajectory_is_the_propagator_powers(wavefunction_system):
    """In zeeman-wavef, L is a Hamiltonian and rho is a wavefunction."""

    # Propagate a basis ket for three steps under Lz
    hamiltonian = _dense(operator(wavefunction_system, 'Lz', '1H'))
    psi = np.array([[1.0], [0.0]], dtype=complex)
    time_step, nsteps = 1e-4, 3
    trajectory = krylov(wavefunction_system, hamiltonian, None, psi, time_step, nsteps, 'trajectory')

    # And compare against repeated application of the propagator itself
    step_operator = _dense(propagator(wavefunction_system, hamiltonian, time_step))
    reference = np.hstack([np.linalg.matrix_power(step_operator, n) @ psi for n in range(nsteps + 1)])
    np.testing.assert_allclose(trajectory, reference, rtol=RTOL, atol=ATOL)


def test_the_wavefunction_norm_is_preserved(wavefunction_system):
    """Unitary evolution of a wavefunction, which is what makes 'total' meaningless."""

    # Every column of the trajectory must stay a unit vector
    hamiltonian = _dense(operator(wavefunction_system, 'Lz', '1H'))
    psi = np.array([[0.6], [0.8]], dtype=complex)
    trajectory = krylov(wavefunction_system, hamiltonian, None, psi, 1e-4, 5, 'trajectory')
    np.testing.assert_allclose(np.linalg.norm(trajectory, axis=0), np.ones(6), rtol=1e-14, atol=1e-14)


def test_the_wavefunction_observable_is_an_overlap_trajectory(wavefunction_system):
    """coil'*rho is an overlap here, not a trace, and the arm does not care."""

    # Detect the second basis ket along the same trajectory
    hamiltonian = _dense(operator(wavefunction_system, 'Lz', '1H'))
    psi = np.array([[1.0], [1.0]], dtype=complex) / np.sqrt(2.0)
    coil = np.array([[0.0], [1.0]], dtype=complex)
    time_step, nsteps = 1e-4, 4
    observable = krylov(wavefunction_system, hamiltonian, coil, psi, time_step, nsteps, 'observable')

    # The reference is the same overlap taken against the propagated states
    step_operator = _dense(propagator(wavefunction_system, hamiltonian, time_step))
    reference = np.array(
        [[(coil.conj().T @ np.linalg.matrix_power(step_operator, n) @ psi)[0, 0]] for n in range(nsteps + 1)]
    )
    np.testing.assert_allclose(observable, reference, rtol=RTOL, atol=ATOL)


def test_the_liouville_path_did_not_move(liouville_system):
    """The widening must be invisible to every system that already worked."""

    # The same trajectory check in the formalism the corpus actually runs
    generator = operator(liouville_system, 'Lz', '1H')
    rho = _dense(state(liouville_system, 'Lx', '1H'))
    time_step, nsteps = 2.5e-4, 3
    trajectory = krylov(liouville_system, generator, None, rho, time_step, nsteps, 'trajectory')
    step_operator = _dense(propagator(liouville_system, generator, time_step))
    reference = np.hstack([np.linalg.matrix_power(step_operator, n) @ rho for n in range(nsteps + 1)])
    np.testing.assert_allclose(trajectory, reference, rtol=RTOL, atol=ATOL)


def test_an_unknown_output_option_is_refused(liouville_system):
    """grumble's list and the switch's arms are not the same set."""

    # 'nonsense' fails the grumble
    generator = operator(liouville_system, 'Lz', '1H')
    rho = _dense(state(liouville_system, 'Lx', '1H'))
    with pytest.raises(ValueError, match=r'^observable argument must be a valid character string\.$'):
        krylov(liouville_system, generator, None, rho, 1e-4, 2, 'nonsense')


def test_total_passes_the_grumble_and_falls_through_the_switch(liouville_system):
    """`case 'total'` is absent from krylov.m's switch but present in its grumble."""

    # So the accepted option reaches the otherwise arm, on both sides
    generator = operator(liouville_system, 'Lz', '1H')
    rho = _dense(state(liouville_system, 'Lx', '1H'))
    with pytest.raises(ValueError, match=r'^unknown output option\.$'):
        krylov(liouville_system, generator, None, rho, 1e-4, 2, 'total')


# --------------------------------------------------------------------------
# 'multichannel' on a stack of initial states
# --------------------------------------------------------------------------


def _multichannel_reference(generator_system, coil, rho, time_step, nsteps):
    """coil^H P^n rho for every step, as a channels x time x states array."""

    generator = operator(generator_system, 'Lz', '1H')
    step_operator = _dense(propagator(generator_system, generator, time_step))
    coil = _dense(coil)
    return np.stack([coil.conj().T @ np.linalg.matrix_power(step_operator, n) @ rho for n in range(nsteps + 1)], axis=1)


def test_a_multichannel_stack_gives_channels_by_time_by_states(liouville_system):
    """answer(:,n,:)=gather(coil'*rho): element (c, n, j) is coil_c^H P^n rho_j."""

    # Two channels, three initial states, three steps under Lz
    generator = operator(liouville_system, 'Lz', '1H')
    lx = _dense(state(liouville_system, 'Lx', '1H'))
    ly = _dense(state(liouville_system, 'Ly', '1H'))
    coil = np.hstack([lx, ly])
    rho = np.hstack([lx + 0.25 * ly, ly, 2.0 * lx - ly])
    time_step, nsteps = 2.5e-4, 3
    answer = krylov(liouville_system, generator, coil, rho, time_step, nsteps, 'multichannel')

    # Shape first, then every element against the propagator powers
    assert answer.shape == (2, nsteps + 1, 3)
    reference = _multichannel_reference(liouville_system, coil, rho, time_step, nsteps)
    np.testing.assert_allclose(answer, reference, rtol=RTOL, atol=ATOL)

    # Each state slab is what a single-state call returns
    for j in range(3):
        single = krylov(liouville_system, generator, coil, rho[:, [j]], time_step, nsteps, 'multichannel')
        np.testing.assert_allclose(answer[:, :, j], single, rtol=RTOL, atol=ATOL)


def test_a_single_state_keeps_the_channels_by_time_matrix(liouville_system):
    """MATLAB drops the trailing singleton; nchan == nsteps+1 catches a missing drop."""

    # Two channels and one step: a (2, 2, 1) answer would broadcast silently downstream
    generator = operator(liouville_system, 'Lz', '1H')
    lx = _dense(state(liouville_system, 'Lx', '1H'))
    ly = _dense(state(liouville_system, 'Ly', '1H'))
    coil = np.hstack([lx, ly])
    rho = lx + 0.25 * ly
    answer = krylov(liouville_system, generator, coil, rho, 2.5e-4, 1, 'multichannel')

    assert answer.ndim == 2
    assert answer.shape == (2, 2)
    reference = _multichannel_reference(liouville_system, coil, rho, 2.5e-4, 1)[:, :, 0]
    np.testing.assert_allclose(answer, reference, rtol=RTOL, atol=ATOL)


def test_a_single_channel_stack_keeps_its_channel_axis(liouville_system):
    """Only axis 2 is dropped: np.squeeze would also drop the single channel."""

    # One channel, two initial states
    generator = operator(liouville_system, 'Lz', '1H')
    lx = _dense(state(liouville_system, 'Lx', '1H'))
    ly = _dense(state(liouville_system, 'Ly', '1H'))
    rho = np.hstack([lx, ly])
    time_step, nsteps = 2.5e-4, 3
    answer = krylov(liouville_system, generator, lx, rho, time_step, nsteps, 'multichannel')

    assert answer.shape == (1, nsteps + 1, 2)
    reference = _multichannel_reference(liouville_system, lx, rho, time_step, nsteps)
    np.testing.assert_allclose(answer, reference, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize('channels, nsteps', [(1, 3), (2, 0)])
def test_only_the_trailing_singleton_is_dropped(liouville_system, channels, nsteps):
    """zeros([1 T 1]) is 1 x T and zeros([a 1 1]) is a x 1: squeeze would drop both."""

    # One state with one channel, or one state with no steps
    generator = operator(liouville_system, 'Lz', '1H')
    lx = _dense(state(liouville_system, 'Lx', '1H'))
    ly = _dense(state(liouville_system, 'Ly', '1H'))
    coil = np.hstack([lx, ly])[:, :channels]
    rho = lx + 0.25 * ly
    answer = krylov(liouville_system, generator, coil, rho, 2.5e-4, nsteps, 'multichannel')

    assert answer.shape == (channels, nsteps + 1)
    reference = _multichannel_reference(liouville_system, coil, rho, 2.5e-4, nsteps)[:, :, 0]
    np.testing.assert_allclose(answer, reference, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------
# 'refocus' on a real stack, and on the caller's own array
# --------------------------------------------------------------------------

# One spin-1/2 in zeeman-liouv: L = [Lx, .] and a two-column stack of vec(Lz)
REFOCUS_LX = np.array([[0.0, 0.5], [0.5, 0.0]])
REFOCUS_L = np.kron(np.eye(2), REFOCUS_LX) - np.kron(REFOCUS_LX.T, np.eye(2))
REFOCUS_RHO = np.array([[0.5, 0.5], [0.0, 0.0], [0.0, 0.0], [-0.5, -0.5]])

# MATLAB R2026a, on the same hand-built
# object and arrays: krylov(spin_system,L,[],rho,pi/2,[],'refocus') gives
#   isreal(answer)=0
#   (1,2) =  2.2965246648405005e-17 +0i        (2,2) = 0 -0.50000000000000011i
#   (3,2) =  0 +0.50000000000000011i           (4,2) = -2.2965246648405005e-17 +0i
# and the caller's rho is still [0.5 0.5;0 0;0 0;-0.5 -0.5] afterwards
MATLAB_REFOCUS_COLUMN_2 = np.array(
    [2.2965246648405005e-17, -0.50000000000000011j, 0.50000000000000011j, -2.2965246648405005e-17]
)


def _refocus_system():
    """The hand-built object of the MATLAB run: no create(), no basis()."""
    return {'bas': {'formalism': 'zeeman-liouv'}, 'sys': {'output': 'hush', 'enable': [], 'disable': []}}


def test_refocus_keeps_the_imaginary_part_of_a_real_stack():
    """rho(:,n:end)=step(...) promotes a real rho to complex; nothing is discarded."""

    # A ComplexWarning here is the imaginary part being thrown away
    with warnings.catch_warnings():
        warnings.simplefilter('error', np.exceptions.ComplexWarning)
        answer = krylov(_refocus_system(), REFOCUS_L, None, REFOCUS_RHO.copy(), np.pi / 2, None, 'refocus')

    # The first column is not evolved, the second is -vec(Ly), purely imaginary
    assert np.iscomplexobj(answer)
    np.testing.assert_allclose(answer[:, 0], REFOCUS_RHO[:, 0], rtol=0.0, atol=ATOL)
    np.testing.assert_allclose(answer[:, 1], MATLAB_REFOCUS_COLUMN_2, rtol=0.0, atol=1e-15)

    # And the same column is the exact propagator applied once
    reference = scipy.linalg.expm(-1j * REFOCUS_L * (np.pi / 2)) @ REFOCUS_RHO[:, 1]
    np.testing.assert_allclose(answer[:, 1], reference, rtol=0.0, atol=1e-15)


@pytest.mark.parametrize('dtype', [float, complex], ids=['real', 'complex'])
def test_refocus_does_not_write_into_the_callers_stack(dtype):
    """MATLAB passes rho by value: the caller's stack is unchanged after the call."""

    # Evolve a three-column stack so that two slice assignments happen
    rho = np.column_stack([REFOCUS_RHO, REFOCUS_RHO[:, 0]]).astype(dtype)
    before = rho.copy()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', np.exceptions.ComplexWarning)
        answer = krylov(_refocus_system(), REFOCUS_L, None, rho, np.pi / 2, None, 'refocus')

    # Untouched, and not aliased by the answer
    np.testing.assert_array_equal(rho, before)
    assert rho.dtype == before.dtype
    assert not np.shares_memory(answer, rho)

    # Two quarter-turns about x take Lz to -Lz in the third column
    np.testing.assert_allclose(answer[:, 2], -REFOCUS_RHO[:, 0], rtol=0.0, atol=1e-15)


# --------------------------------------------------------------------------
# The stack is complex only while an imaginary part is non-zero
# --------------------------------------------------------------------------

# The two one-spin states of the class probes, vec(Lz) and vec(Lx)
REFOCUS_VEC_LZ = np.array([0.5, 0.0, 0.0, -0.5])
REFOCUS_VEC_LX = np.array([0.0, 0.5, 0.5, 0.0])

# MATLAB R2026a, on the same hand-built
# object and L. MATLAB stores an array whose imaginary part is all zero as real,
# after arithmetic and after an indexed assignment alike, so a real stack stays
# real wherever no step() has a non-zero imaginary part; one column runs no
# assignment at all
#   krylov(spin_system,L,[],[vLz vLz],0,[],'refocus')            isreal=1  [0.5 0.5;0 0;0 0;-0.5 -0.5]
#   krylov(spin_system,L,[],vLz,pi/2,[],'refocus')               isreal=1  [0.5;0;0;-0.5]
#   krylov(spin_system,L,[],[vLz vLz vLz],0,[],'refocus')        isreal=1  the input, which is unchanged
#   krylov(spin_system,L,[],[vLz zeros(4,1)],pi/2,[],'refocus')  isreal=1  [0.5 0;0 0;0 0;-0.5 0]
#   krylov(spin_system,L,[],[vLx vLx],pi/2,[],'refocus')         isreal=1  [0 0;0.5 0.5;0.5 0.5;0 0]
MATLAB_REAL_REFOCUS_CASES = {
    'zero-step-two-columns': (np.column_stack([REFOCUS_VEC_LZ] * 2), 0.0),
    'one-column': (np.column_stack([REFOCUS_VEC_LZ]), np.pi / 2),
    'zero-step-three-columns': (np.column_stack([REFOCUS_VEC_LZ] * 3), 0.0),
    'zero-trailing-column': (np.column_stack([REFOCUS_VEC_LZ, np.zeros(4)]), np.pi / 2),
    'null-space-of-L': (np.column_stack([REFOCUS_VEC_LX] * 2), np.pi / 2),
}


@pytest.mark.parametrize(
    ('stack', 'timestep'), list(MATLAB_REAL_REFOCUS_CASES.values()), ids=list(MATLAB_REAL_REFOCUS_CASES)
)
def test_refocus_keeps_a_real_stack_real_where_matlab_does(stack, timestep):
    """No step() has a non-zero imaginary part, so the answer is real, as MATLAB's is."""

    # A real stack; a ComplexWarning here would be a lossy cast, not a narrowing
    rho = stack.copy()
    with warnings.catch_warnings():
        warnings.simplefilter('error', np.exceptions.ComplexWarning)
        answer = krylov(_refocus_system(), REFOCUS_L, None, rho, timestep, None, 'refocus')

    # MATLAB: isreal(answer)=1, and every one of these leaves the stack where it is
    assert answer.dtype == np.float64
    np.testing.assert_array_equal(answer, stack)

    # A copy: the caller's stack is unchanged and not aliased
    np.testing.assert_array_equal(rho, stack)
    assert not np.shares_memory(answer, rho)


# MATLAB, on the same object: a complex() stack whose imaginary part is all zero is
# narrowed by its first assignment, and keeps its class when none runs
#   krylov(spin_system,L,[],complex([vLx vLx]),pi/2,[],'refocus')  isreal=1  [0 0;0.5 0.5;0.5 0.5;0 0]
#   krylov(spin_system,L,[],complex([vLz vLz]),0,[],'refocus')     isreal=1  [0.5 0.5;0 0;0 0;-0.5 -0.5]
#   krylov(spin_system,L,[],complex(vLz),pi/2,[],'refocus')        isreal=0  [0.5;0;0;-0.5]
#   krylov(spin_system,L,[],[1i*vLx vLx],pi/2,[],'refocus')        isreal=0  [0 0;0+0.5i 0.5;0+0.5i 0.5;0 0]
MATLAB_COMPLEX_REFOCUS_CASES = {
    'null-space-of-L': (np.column_stack([REFOCUS_VEC_LX] * 2).astype(complex), np.pi / 2, np.float64),
    'zero-step-two-columns': (np.column_stack([REFOCUS_VEC_LZ] * 2).astype(complex), 0.0, np.float64),
    'one-column': (np.column_stack([REFOCUS_VEC_LZ]).astype(complex), np.pi / 2, np.complex128),
    'imaginary-first-column': (np.column_stack([1j * REFOCUS_VEC_LX, REFOCUS_VEC_LX]), np.pi / 2, np.complex128),
}


@pytest.mark.parametrize(
    ('stack', 'timestep', 'dtype'),
    list(MATLAB_COMPLEX_REFOCUS_CASES.values()),
    ids=list(MATLAB_COMPLEX_REFOCUS_CASES),
)
def test_refocus_gives_a_complex_stack_matlabs_class(stack, timestep, dtype):
    """After each assignment the stack is complex only if some imaginary part is non-zero."""

    # A complex stack, every column of which this L leaves where it is
    rho = stack.copy()
    answer = krylov(_refocus_system(), REFOCUS_L, None, rho, timestep, None, 'refocus')

    # MATLAB's class, and MATLAB's values
    assert answer.dtype == dtype
    np.testing.assert_array_equal(answer, stack)

    # A copy: the caller's stack is unchanged, still complex, and not aliased
    np.testing.assert_array_equal(rho, stack)
    assert rho.dtype == np.complex128
    assert not np.shares_memory(answer, rho)


# MATLAB, on the same object: the first step() is complex only in the LAST column,
# which a later step() takes back to -vec(Lz) up to an imaginary residue
#   krylov(spin_system,L,[],[vLx vLx vLz],pi/2,[],'refocus')  isreal=0, and column 3 is
#   [-0.50000000000000022; 0-1.0717072049765723e-17i; 0+1.0717072049765723e-17i; 0.50000000000000022]
MATLAB_LATER_COLUMN_3 = np.array(
    [-0.50000000000000022, -1.0717072049765723e-17j, 1.0717072049765723e-17j, 0.50000000000000022]
)


def test_refocus_keeps_an_imaginary_part_carried_by_a_later_column():
    """The first step's imaginary part lives in a column that is stepped again."""

    # vec(Lx) twice, then vec(Lz), which the first step turns into -vec(Ly)
    rho = np.column_stack([REFOCUS_VEC_LX, REFOCUS_VEC_LX, REFOCUS_VEC_LZ])
    with warnings.catch_warnings():
        warnings.simplefilter('error', np.exceptions.ComplexWarning)
        answer = krylov(_refocus_system(), REFOCUS_L, None, rho.copy(), np.pi / 2, None, 'refocus')

    # MATLAB: complex, the null-space columns unmoved, the third column MATLAB's
    assert answer.dtype == np.complex128
    np.testing.assert_array_equal(answer[:, :2], rho[:, :2])
    np.testing.assert_allclose(answer[:, 2], MATLAB_LATER_COLUMN_3, rtol=0.0, atol=1e-15)


# --------------------------------------------------------------------------
# A float step count, which krylov.m takes as the double it always is
# --------------------------------------------------------------------------


FLOAT_STEP_COUNTS = [3.0, np.float64(3.0), np.float32(3.0)]
FLOAT_STEP_COUNT_IDS = ['python-float', 'float64', 'float32']
COUNTING_OUTPUTS = ['trajectory', 'observable', 'multichannel']

# MATLAB R2025b, one proton, L=operator(ss,'Lz','1H'), rho=state(ss,'Lx','1H'), coil=state(ss,'L+','1H') at step 1e-4:
# krylov(ss,L,coil,rho,1e-4,N,'observable') gave these for N=3, 3.0 and single(3) alike
MATLAB_OBSERVABLE_TIME_STEP = 1e-4
MATLAB_OBSERVABLE = np.array([0.25, 0.25 - 2.5e-05j, 0.25 - 5e-05j, 0.24999999 - 7.4999999e-05j])


def _counting_operands(spin_system, output):
    """Lz generator, the coil an output detects with (None for a trajectory), and Lx as the initial state."""

    generator = operator(spin_system, 'Lz', '1H')
    rho = state(spin_system, 'Lx', '1H')
    if output == 'trajectory':
        return generator, None, rho
    coil = state(spin_system, 'L+', '1H')
    if output == 'multichannel':
        coil = scipy.sparse.hstack([coil, state(spin_system, 'Lz', '1H')]).tocsc()
    return generator, coil, rho


@pytest.mark.parametrize('count', FLOAT_STEP_COUNTS, ids=FLOAT_STEP_COUNT_IDS)
@pytest.mark.parametrize('output', COUNTING_OUTPUTS)
def test_a_whole_float_step_count_is_the_integer_it_equals(liouville_system, output, count):
    """F(3.0) is F(3), bit for bit: a float once raised TypeError where np.zeros and range() size the answer."""

    # The same call, with the step count as an integer and as a float
    generator, coil, rho = _counting_operands(liouville_system, output)
    answer_int = krylov(liouville_system, generator, coil, rho, 2.5e-4, 3, output)
    answer_float = krylov(liouville_system, generator, coil, rho, 2.5e-4, count, output)

    # Same shape, same class, same bits
    assert answer_float.shape == answer_int.shape
    assert answer_float.dtype == answer_int.dtype
    np.testing.assert_array_equal(answer_float, answer_int)


@pytest.mark.parametrize('count', [3, *FLOAT_STEP_COUNTS], ids=['int', *FLOAT_STEP_COUNT_IDS])
def test_the_observable_of_a_step_count_is_matlabs(liouville_system, count):
    """MATLAB's 'observable' for one proton, the same for an integer and for a float step count."""

    generator, coil, rho = _counting_operands(liouville_system, 'observable')
    answer = krylov(liouville_system, generator, coil, rho, MATLAB_OBSERVABLE_TIME_STEP, count, 'observable')

    # MATLAB's 4-by-1 column, printed to eight significant digits
    assert answer.shape == (4, 1)
    np.testing.assert_allclose(answer[:, 0], MATLAB_OBSERVABLE, rtol=5e-8, atol=0.0)


@pytest.mark.parametrize('output', COUNTING_OUTPUTS)
def test_a_step_count_with_a_fraction_is_still_refused(liouville_system, output):
    """MATLAB raises 'Size inputs must be integers.' at 3.5, so a fraction must never be truncated to count steps."""

    generator, coil, rho = _counting_operands(liouville_system, output)
    with pytest.raises(TypeError, match='cannot be interpreted as an integer'):
        krylov(liouville_system, generator, coil, rho, 2.5e-4, 3.5, output)


@pytest.mark.parametrize('count', [3.0, 3.5, np.float32(3.0)], ids=['whole', 'fraction', 'float32'])
def test_final_multiplies_by_the_step_count_it_was_given(liouville_system, count):
    """'final' never counted: it steps once by timestep*nsteps, which keeps a fraction and a float32 product."""

    # One step of the product is the same step as nsteps of the factor
    generator, _, rho = _counting_operands(liouville_system, 'trajectory')
    answer = krylov(liouville_system, generator, None, rho, 2.5e-4, count, 'final')
    reference = krylov(liouville_system, generator, None, rho, 2.5e-4 * count, 1, 'final')
    np.testing.assert_array_equal(answer, reference)


def test_the_signature_admits_what_the_grumble_admits(liouville_system):
    """A float step count and the refocus arm's None pass the annotations, as the runtime type tier checks them."""

    # beartype checks every argument and the answer against the annotations
    beartype = pytest.importorskip('beartype', reason='beartype, a development dependency, checks annotations').beartype
    checked_krylov = beartype(krylov)

    # Both reach the arm they name
    generator, coil, rho = _counting_operands(liouville_system, 'observable')
    assert checked_krylov(liouville_system, generator, coil, rho, 2.5e-4, 3.0, 'observable').shape == (4, 1)
    assert checked_krylov(liouville_system, generator, None, rho, 2.5e-4, None, 'refocus').shape == (4, 1)
