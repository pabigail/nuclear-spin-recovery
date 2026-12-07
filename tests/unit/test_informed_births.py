"""Residual-informed births: the gains are exact, and the proposal is usable."""

from __future__ import annotations

import numpy as np
import pytest

from nuclear_spin_recovery import (
    RJMCMC,
    AnalyticCCE1,
    BirthDeathKernel,
    Experiment,
    ExperimentSet,
    GaussianL2,
    ParameterBlock,
    ResidualBirths,
    SiteTable,
    State,
    StretchedExponential,
    Target,
    simulate_dataset,
    site_gains,
)


@pytest.fixture(scope="module")
def problem():
    from pathlib import Path
    table = SiteTable.from_ivady_file(Path(__file__).resolve().parents[2] / "nv-2.txt",
                                      strong_thresh=750.0, weak_thresh=5.0)
    model = AnalyticCCE1(StretchedExponential())
    rng = np.random.default_rng(0)
    mag = np.hypot(table.a_par, table.a_perp)
    truth = rng.choice(np.flatnonzero((mag > 10) & (mag < 60)), size=4, replace=False)
    ex = ExperimentSet([Experiment(tau=np.linspace(2e-3, 30e-3, 120), n_pulses=n,
                                   b_z=300.0, sigma=0.005,
                                   weight=np.where(np.arange(120) % 7 == 0, 0.0, 1.0))
                        for n in (16, 64)])

    def make(sites):
        return State.from_sites(np.asarray(sites, int), n_sites=len(table), n_exp=2,
                                lam=np.full((1, 2), 0.2), n_stretch=np.ones((1, 2)),
                                sigma=np.full((1, 2), 0.005), k_max=12)

    data = simulate_dataset(make(truth), ex, table, model, sigma=0.0025, rng=rng)
    return Target(data, model, GaussianL2(), table), make, truth, table


def test_gains_equal_the_brute_force_likelihood_change(problem):
    target, make, truth, table = problem
    state = make(truth[:2])
    g = site_gains(target, state)[0]
    base = target.log_prob(state)[0]
    rng = np.random.default_rng(1)
    free = np.flatnonzero(~state.occupied[0])
    for s in list(truth[2:]) + list(rng.choice(free, 25, replace=False)):
        plus = state.copy()
        plus.add_spin(0, int(s))
        brute = target.log_prob(plus)[0] - base
        assert g[s] == pytest.approx(brute, abs=1e-6 + 1e-6 * abs(brute))


def test_gains_scale_with_the_temperature(problem):
    target, make, truth, _ = problem
    state = make(truth[:1])
    assert np.allclose(site_gains(target, state, beta=0.25),
                       0.25 * site_gains(target, state, beta=1.0))


def test_the_best_free_site_belongs_to_a_missing_true_spin(problem):
    target, make, truth, table = problem
    state = make(truth[:1])
    g = site_gains(target, state)[0]
    free = np.flatnonzero(~state.occupied[0])
    groups = table.symmetry_groups(tol=0.1)
    best = free[np.argmax(g[free])]
    assert int(groups[best]) in {int(groups[s]) for s in truth[1:]}


def test_q_is_a_distribution_that_keeps_every_site_reachable():
    births = ResidualBirths(mix=0.2, sharpness=1.0)
    gains = np.array([0.0, 50.0, -3.0, 10.0, 0.0])
    free = np.array([0, 2, 3, 4])
    q = np.exp(births.log_q(gains, free))
    assert q.sum() == pytest.approx(1.0)
    assert q.min() >= 0.2 / free.size
    assert np.argmax(q) == 2          # site 3, the largest gain among the free


def test_mix_must_keep_a_uniform_part():
    with pytest.raises(ValueError, match="mix"):
        ResidualBirths(mix=0.0)


def test_informed_births_find_the_missing_spins_uniform_births_do_not(problem):
    """Starting with 3 of 4 weak spins missing: steps until every true group is held.

    Raw acceptance is the wrong measure: uniform births are accepted often, on
    sites no measurement sees, which is why they never find the right ones.
    """
    target, make, truth, table = problem
    groups = table.symmetry_groups(tol=0.1)
    want = {int(groups[s]) for s in truth}

    def steps_to_truth(births, seed, budget=300):
        mover = RJMCMC(ParameterBlock("sites"), BirthDeathKernel(k_max=12), births=births)
        st, rng = make(truth[:1]), np.random.default_rng(seed)
        for i in range(budget):
            st = mover.step(st, target, rng)
            if want <= {int(groups[s]) for s in st.site_idx[0, :st.k[0]]}:
                return i
        return None

    informed = [steps_to_truth(ResidualBirths(), seed) for seed in range(3)]
    uniform = [steps_to_truth(None, seed) for seed in range(3)]
    assert all(n is not None and n < 60 for n in informed)
    assert all(n is None for n in uniform)


def test_uniform_default_draws_exactly_as_before(problem):
    """births=None must consume the random stream exactly like the original kernel."""
    target, make, truth, _ = problem
    a = RJMCMC(ParameterBlock("sites"), BirthDeathKernel(k_max=12))
    b = RJMCMC(ParameterBlock("sites"), BirthDeathKernel(k_max=12), births=None)
    sa = a.run(make(truth[:2]), target, np.random.default_rng(3), n_steps=50)
    sb = b.run(make(truth[:2]), target, np.random.default_rng(3), n_steps=50)
    assert np.array_equal(sa.site_idx, sb.site_idx)
