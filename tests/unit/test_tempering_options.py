"""Swap schemes and the persistent ladder of ParallelTempering."""

from __future__ import annotations

import numpy as np
import pytest

from nuclear_spin_recovery import (
    RWMH,
    DiscreteLatticeWalk,
    NeighborIndex,
    ParallelTempering,
    ParameterBlock,
    Schedule,
    State,
    Step,
)

POS = np.array([[float(i), 0.0, 0.0] for i in range(8)])


class Ramp:
    def log_prob(self, state, beta=1.0):
        return beta * np.array([0.4 * float(np.sum(state.site_idx[r, :state.k[r]]))
                                for r in range(state.n_replicas)])


def _state(sites=(0, 3)):
    return State.from_sites(sites, n_sites=8, n_exp=1, lam=np.array([[3e-3]]),
                            n_stretch=np.ones((1, 1)), sigma=np.full((1, 1), 0.1), k_max=4)


def _pt(**kw):
    walk = RWMH(ParameterBlock("sites"), DiscreteLatticeWalk(NeighborIndex(POS, 1.5)))
    return ParallelTempering(Schedule([Step(walk, 1)]), n_replicas=5, **kw)


def test_unknown_swap_is_rejected():
    with pytest.raises(ValueError, match="swap"):
        _pt(swap="sideways")


def test_adjacent_proposes_neighbours_only():
    pt = _pt(swap="adjacent")
    pt.run(_state(), Ramp(), np.random.default_rng(0), n_steps=200)
    pairs = {k for k in pt.stats if k.endswith("_proposed")}
    assert pairs <= {f"swap_{a}_{a + 1}_proposed" for a in range(4)}
    assert sum(pt.stats[k] for k in pairs) == 200


def test_even_odd_alternates_parity_and_covers_every_pair():
    pt = _pt(swap="even_odd")
    pt.run(_state(), Ramp(), np.random.default_rng(1), n_steps=10)
    # 5 rungs: even step tries (0,1),(2,3); odd step tries (1,2),(3,4)
    for a in range(4):
        assert pt.stats[f"swap_{a}_{a + 1}_proposed"] == 5


def test_without_persistence_each_call_restarts_the_hot_rungs():
    pt = _pt(swap="even_odd", persistent=False)
    pt.run(_state(), Ramp(), np.random.default_rng(2), n_steps=30)
    assert pt._ladder is None


def test_persistent_ladder_keeps_hot_rungs_and_takes_the_new_cold_state():
    pt = _pt(swap="even_odd", persistent=True)
    rng = np.random.default_rng(3)
    pt.run(_state(), Ramp(), rng, n_steps=50)
    hot_before = pt._ladder.site_idx[1:].copy()
    new_cold = _state((5, 6))
    start = pt._start_ladder(new_cold)
    assert np.array_equal(start.site_idx[0], new_cold.site_idx[0])
    assert np.array_equal(start.site_idx[1:], hot_before)
    start.check_invariants()


def test_reset_forgets_the_ladder():
    pt = _pt(persistent=True)
    pt.run(_state(), Ramp(), np.random.default_rng(4), n_steps=5)
    assert pt._ladder is not None
    pt.reset()
    assert pt._ladder is None and pt.stats == {}


def test_a_ladder_of_another_shape_is_not_reused():
    pt = _pt(persistent=True)
    pt.run(_state(), Ramp(), np.random.default_rng(5), n_steps=5)
    other = State.from_sites((1,), n_sites=8, n_exp=2, lam=np.full((1, 2), 3e-3),
                             n_stretch=np.ones((1, 2)), sigma=np.full((1, 2), 0.1), k_max=4)
    start = pt._start_ladder(other)
    assert all(np.array_equal(start.site_idx[j], other.site_idx[0]) for j in range(5))
