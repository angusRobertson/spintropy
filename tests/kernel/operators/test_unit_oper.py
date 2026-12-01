"""Tests for kernel/operators/unit_oper.py.

Target: src/spintropy/kernel/operators/unit_oper.py

The Hilbert-space case is `case {'zeeman-hilb','zeeman-wavef'}`: a
`zeeman-wavef` spin_system gets the same identity as a `zeeman-hilb` one,
rather than falling through to the terminal arm's
`unknown formalism specification.`.

Most of `unit_oper`'s internal callers sit behind a formalism check that
excludes `zeeman-wavef`, so the arm is exercised here the way a user reaches
it, by calling the public export directly.

Nothing here has been compared against MATLAB.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy.kernel.operators.unit_oper import unit_oper

MULTS = [2, 3, 2]


def _spin_system(formalism, basis_rows=7):
    """The smallest spin_system unit_oper reads."""

    return {
        'bas': {'formalism': formalism, 'basis': sps.csc_matrix(np.ones((basis_rows, 3), dtype=int))},
        'comp': {'mults': list(MULTS)},
    }


def _is_identity(a, dim):
    """A sparse identity of the stated dimension, and nothing else."""

    return sps.issparse(a) and a.shape == (dim, dim) and (a != sps.eye(dim, format='csc')).nnz == 0


# --------------------------------------------------------------------------
# The dimension switch, one arm at a time
# --------------------------------------------------------------------------


def test_sphten_liouv_takes_the_basis_size():
    """The `sphten-liouv` arm: speye(size(spin_system.bas.basis,1))."""

    a = unit_oper(_spin_system('sphten-liouv', basis_rows=7))
    assert _is_identity(a, 7)


def test_zeeman_liouv_takes_the_square_of_the_multiplicity_product():
    """The `zeeman-liouv` arm: speye(prod(mults.^2))."""

    a = unit_oper(_spin_system('zeeman-liouv'))
    assert _is_identity(a, int(np.prod(np.array(MULTS) ** 2)))


@pytest.mark.parametrize('formalism', ['zeeman-hilb', 'zeeman-wavef'])
def test_both_hilbert_formalisms_take_the_multiplicity_product(formalism):
    """The Hilbert-space arm, which covers both formalisms: speye(prod(mults))."""

    a = unit_oper(_spin_system(formalism))
    assert _is_identity(a, int(np.prod(MULTS)))


def test_the_wavefunction_formalism_is_no_longer_refused():
    """`zeeman-wavef` gets the `zeeman-hilb` identity, not ValueError('unknown formalism specification.')."""

    hilb = unit_oper(_spin_system('zeeman-hilb'))
    wavef = unit_oper(_spin_system('zeeman-wavef'))
    assert (hilb != wavef).nnz == 0


def test_an_unrecognised_formalism_is_still_refused():
    """The `otherwise` arm still refuses a formalism it does not know."""

    with pytest.raises(ValueError, match=r'^unknown formalism specification\.$'):
        unit_oper(_spin_system('no-such-formalism'))


# --------------------------------------------------------------------------
# The grumble
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    'spin_system',
    [
        {},
        {'bas': {}},
        {'comp': {'mults': [2]}},
    ],
)
def test_a_spin_system_without_a_formalism_is_refused(spin_system):
    """The grumble refuses a spin_system with no `bas.formalism`."""

    with pytest.raises(ValueError, match=r'^the spin_system object does not contain the required information\.$'):
        unit_oper(spin_system)
