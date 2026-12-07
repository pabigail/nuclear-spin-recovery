"""The toy exact-posterior check, on the moves that already exist.

Guards tests/theory/exact_toy.py itself: if the shipped birth/death and lattice
walk do not reproduce its enumerated law, the toy (not a new move) is wrong.
"""

from __future__ import annotations

import numpy as np
import pytest

from nuclear_spin_recovery import (
    RJMCMC,
    RWMH,
    BirthDeathKernel,
    DiscreteLatticeWalk,
    HybridDriver,
    NeighborIndex,
    ParallelTempering,
    ParameterBlock,
    Schedule,
    Step,
    Trace,
)

from .exact_toy import K_MAX, N_SITES, P_MIN, POSITIONS, Toy, chi_square_p, exact, state

pytestmark = pytest.mark.slow


def _walk():
    return RWMH(ParameterBlock("sites"), DiscreteLatticeWalk(NeighborIndex(POSITIONS, 1.2)))


def _rj():
    return RJMCMC(ParameterBlock("sites"), BirthDeathKernel(k_max=K_MAX))


def _run(schedule, n, seed):
    trace = Trace(n_sites=N_SITES, k_max=K_MAX, n_exp=1)
    HybridDriver(schedule).run(state(), Toy(), np.random.default_rng(seed), n_total=n,
                               trace=trace)
    return trace


def test_the_exact_law_is_not_trivial():
    """Two well-separated modes and a nonuniform k: a check that can fail."""
    _, p = exact()
    assert p.max() < 0.5 and p.min() < 0.005


@pytest.mark.xfail(strict=True, reason=(
    "BirthDeathKernel.log_ratio uses p_d/p_b even where the move is forced (birth "
    "at k = 0, death at k = k_max), so the chain visits both boundaries half as "
    "often as the prior says. Harmless for NV baths (k = 0 and k_max = 32 are "
    "never visited); left unfixed so every arm keeps the shipped kernel."))
def test_birth_death_boundary_is_biased():
    """Flat target: the prior on k is uniform, so each k should get 1 / (K_MAX + 1)."""
    class Flat:
        def log_prob(self, s, beta=1.0):
            return np.zeros(s.n_replicas)
    trace = Trace(n_sites=N_SITES, k_max=K_MAX, n_exp=1)
    _rj().run(state(), Flat(), np.random.default_rng(9), n_steps=50_000, trace=trace)
    freq = np.bincount(trace.k, minlength=K_MAX + 1) / len(trace.k)
    assert np.allclose(freq, 1 / (K_MAX + 1), atol=0.02)


def test_birth_death_and_walk_reproduce_the_exact_law():
    trace = _run(Schedule([Step(_rj(), 1), Step(_walk(), 1)]), 120_000, 0)
    p, _ = chi_square_p(trace, 5_000, 20)
    assert p > P_MIN


def test_random_swap_tempering_reproduces_the_exact_law():
    pt = ParallelTempering(Schedule([Step(_walk(), 1), Step(_rj(), 1)]), n_replicas=3)
    trace = _run(Schedule([Step(_rj(), 2), Step(pt, 2)]), 60_000, 1)
    p, _ = chi_square_p(trace, 5_000, 10)
    assert p > P_MIN
