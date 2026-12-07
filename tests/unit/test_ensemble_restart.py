"""Segmented chains and restarting stuck ensembles."""

from __future__ import annotations

import numpy as np
import pytest

from nuclear_spin_recovery import (
    RWMH,
    DiscreteLatticeWalk,
    EnsembleRunner,
    NeighborIndex,
    ParameterBlock,
    Schedule,
    State,
    Step,
    Trace,
    choose_donors,
    stuck_ensembles,
)

# A line of 12 sites; the walk moves one step at a time.  The target has a deep
# well at site 11 and a shallow trap at site 0, separated by a high ridge, so a
# chain started at 0 stays there while one started near 11 finds the well.
POS = np.array([[float(i), 0.0, 0.0] for i in range(12)])
LOGP = np.array([5.0, -20, -20, -20, -20, -20, -20, -20, -20, 0.0, 10.0, 40.0])


class Wells:
    def log_prob(self, state, beta=1.0):
        return beta * LOGP[state.site_idx[:, 0]]


def _state(site):
    return State.from_sites((site,), n_sites=12, n_exp=1, lam=np.array([[3e-3]]),
                            n_stretch=np.ones((1, 1)), sigma=np.full((1, 1), 0.1), k_max=2)


def _runner(n_steps=400, n_burn=200, n_ensembles=4):
    walk = RWMH(ParameterBlock("sites"), DiscreteLatticeWalk(NeighborIndex(POS, 1.0)))
    starts = [0, 10, 0, 9]
    return EnsembleRunner(Schedule([Step(walk, 4)]), n_ensembles=n_ensembles, n_steps=n_steps,
                          n_burn=n_burn, init=lambda rng, i: _state(starts[i % 4]))


def test_stuck_means_far_below_the_best():
    assert stuck_ensembles([40.0, 39.0, 5.0, 25.0], threshold=10).tolist() == \
        [False, False, True, True]


def test_nobody_is_stuck_when_all_agree():
    assert not stuck_ensembles([3.0, 2.5, 2.9], threshold=1).any()


def test_donors_come_from_healthy_ensembles_only():
    stuck = np.array([False, True, False, True, True])
    donors = choose_donors(stuck, np.random.default_rng(0))
    assert (donors[~stuck] == -1).all()
    assert set(donors[stuck].tolist()) <= {0, 2}


def test_no_donor_when_everything_is_stuck():
    with pytest.raises(ValueError, match="donor"):
        choose_donors(np.array([True, True]), np.random.default_rng(0))


def test_two_segments_on_a_cycle_boundary_equal_one_run():
    runner = _runner()
    whole = runner.run_one(1, Wells(), root_seed=3)
    state, rng = runner.start(1, root_seed=3)
    trace = Trace(n_sites=12, k_max=2, n_exp=1)
    state = runner.advance(state, Wells(), rng, 100, trace)
    runner.advance(state, Wells(), rng, 300, trace)
    assert np.array_equal(trace.site_idx, whole.site_idx)


def test_stuck_chains_are_restarted_from_healthy_ones():
    runner = _runner()
    plain = runner.run(Wells(), root_seed=4)
    fixed, history = runner.run_with_restarts(Wells(), root_seed=4, checkpoints=[100],
                                              threshold=10.0)
    stuck_plain = [int(np.asarray(t.site_idx)[:, 0].max()) < 9 for t in plain.traces]
    assert any(stuck_plain)                         # the trap really traps
    assert (history[0][[0, 2]] >= 0).all()          # the two chains started in it restart
    for t in fixed.traces:
        assert np.max(t.log_prob) == 40.0           # and every chain ends in the well


def test_checkpoints_must_lie_in_burn_in():
    with pytest.raises(ValueError, match="burn-in"):
        _runner().run_with_restarts(Wells(), root_seed=0, checkpoints=[250], threshold=10)
