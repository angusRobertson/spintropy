"""Tests for the picklable R1n rate adapter (examples/dnp_solids/steady_state).

The adapter exists for one reason: the lambda it replaces could not cross a
process boundary, and 54 examples put it inside a `parfor` broadcast. So the
two claims worth guarding are that it computes exactly what the lambda did,
and that it survives the trip the lambda could not make.

The equality is asserted as *bit-identical*, not approximate. The adapter adds
no arithmetic -- it reorders arguments and drops two of them -- so anything
short of an exact match would mean a real change of behaviour.

Coverage: FULL for r1n_dnp_rate.py.
"""

from __future__ import annotations

import inspect
import pickle
from functools import partial

import numpy as np
import pytest

from spintropy import r1n_dnp
from spintropy.examples.dnp_sol.steady_state.r1n_dnp_rate import r1n_dnp_rate
from spintropy.kernel.utilities import parallel

# The values the 54 examples actually use: X-band and W-band magnets, 80 K,
# the trityl g-factor, and the two T1n_bulk settings that appear in the family
FIXED_X = (0.34, 80, 2.00230, 1e-3, 26, 3.5)
FIXED_W = (3.35, 80, 2.00230, 1e-3, 52, 3.5)

ANGLES = [
    (0.0, 0.0, 0.0),
    (0.3, 0.7, 1.1),
    (np.pi / 4, np.pi / 2, np.pi),
    (2 * np.pi, np.pi, 2 * np.pi),
]


@pytest.mark.parametrize('fixed', [FIXED_X, FIXED_W], ids=['x_band', 'w_band'])
@pytest.mark.parametrize('angles', ANGLES)
def test_the_adapter_reproduces_r1n_dnp_exactly(fixed: tuple[float, float, float, float, float, float], angles):
    """Only bet reaches r1n_dnp, and it reaches it unchanged."""
    alp, bet, gam = angles

    assert r1n_dnp_rate(*fixed, alp, bet, gam) == r1n_dnp(*fixed, bet)


@pytest.mark.parametrize('fixed', [FIXED_X, FIXED_W], ids=['x_band', 'w_band'])
def test_alpha_and_gamma_do_not_enter_the_rate(fixed: tuple[float, float, float, float, float, float]):
    """The rate is a function of beta alone, as the underlying formula is."""
    reference = r1n_dnp_rate(*fixed, 0.0, 0.7, 0.0)

    for alp in np.linspace(0, 2 * np.pi, 5):
        for gam in np.linspace(0, 2 * np.pi, 5):
            assert r1n_dnp_rate(*fixed, alp, 0.7, gam) == reference


def test_binding_six_arguments_leaves_the_three_grid_angles():
    """partial(...) must present exactly the signature rlx_t1_t2 calls with."""
    rate = partial(r1n_dnp_rate, *FIXED_X)

    assert list(inspect.signature(rate).parameters) == ['alp', 'bet', 'gam']


def test_the_bound_rate_survives_a_pickle_round_trip():
    """The failure this whole adapter exists to prevent."""
    rate = partial(r1n_dnp_rate, *FIXED_W)
    revived = pickle.loads(pickle.dumps(rate))

    for alp, bet, gam in ANGLES:
        assert revived(alp, bet, gam) == rate(alp, bet, gam)


def test_the_lambda_it_replaces_still_cannot_be_pickled():
    """A guard on the premise: if this ever passes, the adapter is redundant.

    Written as an executable claim rather than a comment because the premise is
    exactly the kind that quietly stops being true -- a future Python, or a
    switch to cloudpickle, would make the whole migration unnecessary, and this
    is where that would show up first. The first is asked of the interpreter's
    own pickler, the second of the check `parfor()` makes of every broadcast,
    which is the boundary the lambda could not cross.

    CPython 3.14 refuses a local object with `PicklingError`, and 3.10 to 3.13
    refuse it with `AttributeError`; either one is the refusal.
    """
    sys_ = {'magnet': 0.34}
    original = lambda alp, bet, gam: r1n_dnp(sys_['magnet'], 80, 2.00230, 1e-3, 26, 3.5, bet)  # noqa: E731

    # The interpreter's own pickler refuses the lambda
    with pytest.raises((pickle.PicklingError, AttributeError)):
        pickle.dumps(original)

    # parfor() carries the bound adapter in the slot the examples use, and refuses the lambda there
    assert parallel._refuse_unpicklable(r1n_dnp_rate, ({'r1_rates': [1e3, partial(r1n_dnp_rate, *FIXED_X)]},))
    with pytest.raises(parallel.ParforLambdaError, match=r"broadcast\[0\]\['r1_rates'\]\[1\]"):
        parallel._refuse_unpicklable(r1n_dnp_rate, ({'r1_rates': [1e3, original]},))
