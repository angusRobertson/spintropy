"""
Computes trajectory similarity scores. Returns a function
representing "similarity" of the two state space trajectories at
different points in time. See
http://dx.doi.org/10.1016/j.jmr.2013.02.012 for further
information. Syntax:

    score = trajsimil(spin_system, trajectory_1, trajectory_2, scorefcn)

Parameters:

    trajectory_1, 2 - spin system trajectories, supplied as
                      nstates x nsteps arrays.

    scorefcn        - similarity scoring method; possibilities are:

                      'RSP'  - running scalar product. Computes scalar
                               products between the corresponding
                               vectors of the trajectories.

                      'RDN'  - running difference norm. The two
                               trajectories are subtracted and
                               difference 2-norms returned.

                      'SG-'  - prefix that turns on state grouping.
                               T(l,m) and T(l,-m) states of each spin
                               will be considered equivalent.

                      'BSG-' - prefix that turns on broad state
                               grouping. All states of a given spin
                               will be considered equivalent.

                     The possible combinations are: 'RSP', 'RDN',
                     'SG-RSP', 'SG-RDN', 'BSG-RSP', 'BSG-RDN'.

State grouping consists in summing the absolute squares of the
coefficients to be grouped and taking the square root.

Output:

    score - the similarity score vector, one element per time slice

Note: SG and BSG options require sphten-liouv formalism.

Translated from trajsimil.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    kpervushin@ntu.edu.sg

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=trajsimil.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, report, lin2lm, lm2lin, num2str


@add_citation('Kuprov2013', 'Trajectory analysis under optimal control')
def trajsimil(
    spin_system: dict,
    trajectory_1: np.ndarray | sps.spmatrix,
    trajectory_2: np.ndarray | sps.spmatrix,
    scorefcn: str,
) -> np.ndarray:
    """Computes trajectory similarity scores."""

    # Check consistency
    _grumble(spin_system, trajectory_1, trajectory_2, scorefcn)

    # Densify sparse trajectories
    # DIV: dba2e2f8a815665c572718
    if sps.issparse(trajectory_1):
        trajectory_1 = trajectory_1.toarray()
    if sps.issparse(trajectory_2):
        trajectory_2 = trajectory_2.toarray()

    # Run state grouping
    if scorefcn[:3] == 'SG-' or scorefcn[:3] == 'BSG':
        # Grab the description of the current basis
        # DIV: 527dbe9d4e8ea8431b38cf
        state_list = spin_system['bas']['basis']
        state_list = state_list.toarray() if sps.issparse(state_list) else state_list.copy()

        # Tell the user we're started
        report(spin_system, 'collapsing equivalent subspaces...')

        # Decide how to proceed
        if scorefcn[:3] == 'SG-':
            # Rename all T(l,-m) states into T(l,m) states
            L, M = lin2lm(state_list)
            state_list = lm2lin(L, np.abs(M))

            # Update the method variable
            scorefcn = scorefcn[3:]

        elif scorefcn[:3] == 'BSG':
            # Rename all non-identity states into Lz
            state_list[state_list != 0] = 2

            # Update the method variable
            scorefcn = scorefcn[4:]

        # Index all unique and repeated states on the modified state list
        grouped_state_list, index_forward, index_backward = np.unique(
            state_list, axis=0, return_index=True, return_inverse=True
        )

        # Preallocate state-grouped trajectories
        grouped_trajectory_1 = np.zeros((len(index_forward), trajectory_1.shape[1]))
        grouped_trajectory_2 = np.zeros((len(index_forward), trajectory_2.shape[1]))

        # Group trajectory tracks corresponding to the states that are
        # flagged as identical in the indices (root-sum-square)
        for n in range(len(index_forward)):
            grouped_trajectory_1[n, :] = np.sqrt(np.sum(np.abs(trajectory_1[index_backward == n, :]) ** 2, axis=0))
            grouped_trajectory_2[n, :] = np.sqrt(np.sum(np.abs(trajectory_2[index_backward == n, :]) ** 2, axis=0))

        # Update the variables
        trajectory_1 = grouped_trajectory_1
        trajectory_2 = grouped_trajectory_2

        # Tell the user we're done
        report(
            spin_system,
            num2str(state_list.shape[0])
            + ' states collected into '
            + num2str(grouped_state_list.shape[0])
            + ' groups.',
        )

    # Preallocate the result array
    trajectory_length = trajectory_1.shape[1]
    score = np.zeros(trajectory_length)

    # Compute the score function
    if scorefcn == 'RSP':
        # Widen the score array to hold a complex scalar product
        # DIV: 6adddd8fd060adc5fe1df5
        score = score.astype(np.result_type(trajectory_1, trajectory_2))

        # Compute running scalar product scores
        for n in range(trajectory_length):
            score[n] = np.dot(trajectory_1[:, n].conj(), trajectory_2[:, n])

    elif scorefcn == 'RDN':
        # Compute running difference norm scores
        for n in range(trajectory_length):
            score[n] = 1 - np.linalg.norm(trajectory_1[:, n] - trajectory_2[:, n], 2) / 2

    else:
        # Complain and bomb out
        raise ValueError('unknown similarity score function.')

    return score


def _grumble(
    spin_system: dict,
    trajectory_1: np.ndarray | sps.spmatrix,
    trajectory_2: np.ndarray | sps.spmatrix,
    scorefcn: str,
) -> None:
    """Consistency enforcement for trajsimil."""

    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('this function is only available for Liouville space formalisms.')

    if not isinstance(scorefcn, str):
        raise ValueError('scorefcn argument must be a character string.')

    if scorefcn[:3] == 'SG-' or scorefcn[:3] == 'BSG':
        if spin_system['bas']['formalism'] != 'sphten-liouv':
            raise ValueError('state grouping is only available for sphten-liouv formalism.')

    if trajectory_1.shape != trajectory_2.shape:
        raise ValueError('matrix dimensions of the two trajectories should match.')

    if (
        trajectory_1.shape[0] != spin_system['bas']['basis'].shape[0]
        or trajectory_2.shape[0] != spin_system['bas']['basis'].shape[0]
    ):
        raise ValueError('trajectory dimension should be equal to the basis set dimension.')

    if not (isinstance(trajectory_1, np.ndarray) or sps.issparse(trajectory_1)) or not (
        isinstance(trajectory_2, np.ndarray) or sps.issparse(trajectory_2)
    ):
        raise ValueError('both trajectories should be arrays of doubles.')

    if scorefcn not in ('RSP', 'RDN', 'SG-RSP', 'SG-RDN', 'BSG-RSP', 'BSG-RDN'):
        raise ValueError('available score functions are RSP, RDN, SG-RSP, SG-RDN, BSG-RSP, and BSG-RDN.')


# How would we look for a new law? In general we look for a new law by the
# following process. First, we guess it. Then we... don't laugh. That's the
# damned truth. Then we compute the consequences of the guess... to see if
# this is right, to see if this law we guessed is right, to see what it
# would imply. And then we compare those computation results to nature. Or
# we say to compare it to experiment, or to experience. Compare it directly
# with observations to see if it works. If it disagrees with experiment,
# it's wrong. In that simple statement is the key to science. It doesn't
# make a difference how beautiful your guess is. It doesn't make a diffe-
# rence how smart you are, who made the guess or what his name is... If it
# disagrees with experiment, it's wrong. That's all there is to it.
#
# Richard Feynman
