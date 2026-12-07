"""Acceptance counters: what each algorithm reports, and that reading them is free."""

from __future__ import annotations

import numpy as np

from nuclear_spin_recovery import (
    RJMCMC,
    RWMH,
    BirthDeathKernel,
    DiscreteLatticeWalk,
    EnsembleRunner,
    NeighborIndex,
    ParallelTempering,
    ParameterBlock,
    Schedule,
    State,
    Step,
    reset_schedule,
    schedule_stats,
)

POSITIONS = np.array([[float(i), 0.0, 0.0] for i in range(8)])


class Ramp:
    """log pi = 2 * (mean occupied site index) * k; anything that is not flat."""

    def log_prob(self, state, beta=1.0):
        out = np.zeros(state.n_replicas)
        for r in range(state.n_replicas):
            k = int(state.k[r])
            out[r] = 0.3 * float(np.sum(state.site_idx[r, :k])) - 0.5 * k
        return beta * out


def _state(sites=(0, 3)):
    return State.from_sites(sites, n_sites=8, n_exp=1, lam=np.array([[3e-3]]),
                            n_stretch=np.ones((1, 1)), sigma=np.full((1, 1), 0.1),
                            k_max=5)


def _walk():
    return RWMH(ParameterBlock("sites"), DiscreteLatticeWalk(NeighborIndex(POSITIONS, 1.5)))


def _schedule():
    rj = RJMCMC(ParameterBlock("sites"), BirthDeathKernel(k_max=5))
    pt = ParallelTempering(Schedule([Step(_walk(), 1)]), n_replicas=3)
    return Schedule([Step(rj, 5), Step(_walk(), 3), Step(pt, 2)])


def test_walk_counts_every_proposal():
    mover = _walk()
    mover.run(_state(), Ramp(), np.random.default_rng(0), n_steps=50)
    assert mover.stats["proposed"] == 50
    assert 0 < mover.stats["accepted"] <= 50


def test_rjmcmc_counts_births_and_deaths_apart():
    mover = RJMCMC(ParameterBlock("sites"), BirthDeathKernel(k_max=5))
    mover.run(_state(), Ramp(), np.random.default_rng(1), n_steps=200)
    st = mover.stats
    assert st["birth_proposed"] + st["death_proposed"] == 200
    assert st["birth_accepted"] <= st["birth_proposed"]
    assert st["death_accepted"] <= st["death_proposed"]


def test_tempering_counts_swaps_by_pair_and_inner_moves():
    pt = ParallelTempering(Schedule([Step(_walk(), 1)]), n_replicas=3)
    pt.run(_state(), Ramp(), np.random.default_rng(2), n_steps=60)
    swaps = {k: v for k, v in pt.stats.items() if k.endswith("_proposed")}
    assert sum(swaps.values()) == 60
    assert set(swaps) <= {"swap_0_1_proposed", "swap_0_2_proposed", "swap_1_2_proposed"}
    # one inner step per rung per tempering step
    assert pt.inner_stats["rwmh:sites.proposed"] == 60 * 3


def test_reset_clears_counters_inner_ones_too():
    sched = _schedule()
    from nuclear_spin_recovery import HybridDriver
    HybridDriver(sched).run(_state(), Ramp(), np.random.default_rng(3), n_total=40)
    assert schedule_stats(sched)
    reset_schedule(sched)
    assert schedule_stats(sched) == {}


def test_schedule_stats_keeps_blocks_apart():
    from nuclear_spin_recovery import HybridDriver
    sched = _schedule()
    HybridDriver(sched).run(_state(), Ramp(), np.random.default_rng(4), n_total=100)
    keys = schedule_stats(sched)
    assert any(k.startswith("0:rjmcmc:sites.birth") for k in keys)
    assert keys["1:rwmh:sites.proposed"] == 30
    assert any(k.startswith("2:pt:rwmh:sites.") for k in keys)


def test_each_ensemble_reports_its_own_chain_only():
    """The runner resets before every chain, so counts never leak across ensembles."""
    sched = _schedule()
    runner = EnsembleRunner(sched, n_ensembles=2, n_steps=100, n_burn=10,
                            init=lambda rng, i: _state())
    runner.run_one(0, Ramp(), root_seed=5)
    first = dict(runner.last_stats)
    runner.run_one(1, Ramp(), root_seed=5)
    second = runner.last_stats
    assert sum(v for k, v in first.items() if k.endswith("proposed")) == \
        sum(v for k, v in second.items() if k.endswith("proposed"))


def test_counting_does_not_change_the_chain():
    """Two runs of the same seed agree draw for draw, whether or not stats are read."""
    out = []
    for read in (False, True):
        sched = _schedule()
        runner = EnsembleRunner(sched, n_ensembles=1, n_steps=120, n_burn=10,
                                init=lambda rng, i: _state())
        trace = runner.run_one(0, Ramp(), root_seed=6)
        if read:
            schedule_stats(sched)
        out.append((np.asarray(trace.k), np.asarray(trace.site_idx)))
    assert np.array_equal(out[0][0], out[1][0])
    assert np.array_equal(out[0][1], out[1][1])
