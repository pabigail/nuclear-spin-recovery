"""The coupling-preserving relabel samples the exact law.

A toy whose likelihood depends on the absolute couplings of the live spins only,
through bumps in coupling space that several sites' offset priors cover: the
situation the move exists for.  With site memory every site has an offset and the
law factorises over sites,

    p(S) ∝ p(k) / C(n, k) * prod_{s in S} E_phi_s[exp f(A_s + o)]

with an occupied site's offset following phi_s(o) exp f(A_s + o), normalised.
Both are computed by quadrature and compared with what the chain visits.

The chain runs relabel (both weightings) with births / deaths and an offset walk;
the occupancy also mixes without relabel, so a wrong relabel ratio shows up as a
bias, which the guard checks the test can see.
"""

from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np
import pytest
from scipy import stats

from nuclear_spin_recovery import (
    RJMCMC,
    RWMH,
    AnalyticCCE1,
    BirthDeathKernel,
    Experiment,
    ExperimentSet,
    Envelope,
    GaussianL2,
    HybridDriver,
    ParameterBlock,
    Relabel,
    Schedule,
    SiteScaledOffset,
    SiteTable,
    State,
    Step,
    Target,
    Trace,
    simulate_dataset,
)

pytestmark = pytest.mark.slow
P_MIN = 1e-3

# three strong sites whose 5-sigma supports all cover (104, 42), two weak ones
# that cover (31, 11), one far away
A_PAR = np.array([100.0, 108.0, 94.0, 30.0, 33.0, 2.0])
A_PERP = np.array([40.0, 44.0, 37.0, 12.0, 10.0, 1.0])
N_SITES, K_MAX = len(A_PAR), 4
FRACTION, FLOOR, N_SIGMA = 0.1, 0.5, 5.0
WIDTH = np.column_stack([np.maximum(FLOOR, FRACTION * np.abs(A_PAR)),
                         np.maximum(FLOOR, FRACTION * np.abs(A_PERP))])
BUMPS = [((104.0, 42.0), (1.5, 1.5), 5.0), ((31.0, 11.0), (0.8, 0.8), 3.0)]
LOG_PK = np.array([-9.0, 0.0, 0.3, 0.0, -9.0])   # log p(k); ends suppressed, as the
# shipped birth-death kernel under-weights k = 0 and k = k_max (xfail elsewhere)
POSITIONS = np.column_stack([np.arange(N_SITES, dtype=float), np.zeros(N_SITES),
                             np.ones(N_SITES)])
TABLE = SiteTable(distance=np.linalg.norm(POSITIONS, axis=1), positions=POSITIONS,
                  a_par=A_PAR, a_perp=A_PERP, isotope=np.array(["13C"] * N_SITES),
                  gyro=np.full(N_SITES, 6.7283))


def f(c_par, c_perp):
    out = 0.0
    for (mp, mq), (sp, sq), h in BUMPS:
        out = out + h * np.exp(-0.5 * (((c_par - mp) / sp) ** 2 + ((c_perp - mq) / sq) ** 2))
    return out


class CouplingToy:
    """log L = sum over live spins of f(coupling) + log p(k): depends on couplings only."""

    site_table = TABLE

    def log_prob(self, state, beta=1.0):
        out = np.empty(state.n_replicas)
        for r in range(state.n_replicas):
            k = int(state.k[r])
            s = state.site_idx[r, :k]
            c_par = A_PAR[s] + state.dA_par[r, :k]
            c_perp = A_PERP[s] + state.dA_perp[r, :k]
            out[r] = float(np.sum(f(c_par, c_perp))) + LOG_PK[k]
        return beta * out


def _prior(radius=100.0):
    return SiteScaledOffset(radius, TABLE, fraction_par=FRACTION, fraction_perp=FRACTION,
                            floor=FLOOR, n_sigma=N_SIGMA, redraw_unoccupied=True)


def _quadrature(site, n=801):
    axes = [np.linspace(-N_SIGMA * w, N_SIGMA * w, n) for w in WIDTH[site]]
    P, Q = np.meshgrid(*axes, indexing="ij")
    phi = np.exp(-0.5 * ((P / WIDTH[site, 0]) ** 2 + (Q / WIDTH[site, 1]) ** 2))
    return axes, phi / phi.sum(), f(A_PAR[site] + P, A_PERP[site] + Q)


def exact_occupancy():
    z = {s: float((lambda q: (q[1] * np.exp(q[2])).sum())(_quadrature(s)))
         for s in range(N_SITES)}
    cfg = [frozenset(c) for k in range(K_MAX + 1) for c in combinations(range(N_SITES), k)]
    logp = np.array([LOG_PK[len(c)] - np.log(comb(N_SITES, len(c)))
                     + sum(np.log(z[s]) for s in c) for c in cfg])
    p = np.exp(logp - logp.max())
    return cfg, p / p.sum()


def exact_offset_cdf(site, component):
    axes, phi, b = _quadrature(site)
    w = phi * np.exp(b)
    marg = w.sum(axis=1 - component)
    cdf = np.cumsum(marg) / marg.sum()
    return lambda v: np.interp(v, axes[component], cdf)


def run(seed, n_steps, weights="prior", relabel_cls=Relabel, offset_radius=100.0):
    prior = _prior(offset_radius)
    relabel = relabel_cls(prior, TABLE, weights=weights)
    steps = [Step(relabel, 2),
             Step(RJMCMC(ParameterBlock("sites"), BirthDeathKernel(k_max=K_MAX)), 1),
             Step(RWMH(ParameterBlock("offsets"), prior), 2)]
    state = State.from_sites((0, 3), n_sites=N_SITES, n_exp=1, lam=np.array([[3e-3]]),
                             n_stretch=np.ones((1, 1)), sigma=np.array([[0.1]]),
                             k_max=K_MAX, site_memory=True)
    trace = Trace(n_sites=N_SITES, k_max=K_MAX, n_exp=1)
    HybridDriver(Schedule(steps)).run(state, CouplingToy(), np.random.default_rng(seed),
                                      n_steps, trace=trace)
    return trace, relabel


def occupancy_p(trace, burn, thin):
    cfg, p = exact_occupancy()
    index = {c: i for i, c in enumerate(cfg)}
    k = np.asarray(trace.k)[burn::thin]
    sites = np.asarray(trace.site_idx)[burn::thin]
    counts = np.zeros(len(cfg))
    for kk, row in zip(k, sites):
        counts[index[frozenset(int(x) for x in row[:kk])]] += 1
    expected = p * counts.sum()
    rare = expected < 5
    obs, exp = counts[~rare], expected[~rare]
    if rare.any():
        obs, exp = np.append(obs, counts[rare].sum()), np.append(exp, expected[rare].sum())
    return stats.chisquare(obs, exp).pvalue


def offsets_of(trace, site, burn, thin):
    s = np.asarray(trace.site_idx)[burn::thin]
    k = np.asarray(trace.k)[burn::thin]
    live = (np.arange(K_MAX)[None, :] < k[:, None]) & (s == site)
    return (np.asarray(trace.dA_par)[burn::thin][live],
            np.asarray(trace.dA_perp)[burn::thin][live])


# thin measured as in the strong-jump test: at thin 20 the chi-square sees the
# autocorrelation (p 1e-12 with relabel, 1e-27 without), at thin 400 it passes
BURN, THIN, N_STEPS = 2000, 300, 242000


@pytest.mark.parametrize("weights", ["prior", "uniform"])
def test_relabel_samples_the_exact_law(weights):
    trace, relabel = run(3, N_STEPS, weights=weights)
    st = relabel.stats
    assert st["relabel_proposed"] > 1000
    assert st["relabel_accepted"] > 0.2 * st["relabel_proposed"]
    assert occupancy_p(trace, BURN, THIN) > P_MIN
    for site in (0, 1, 2, 3, 4):
        for c, vals in enumerate(offsets_of(trace, site, BURN, THIN)):
            if vals.size < 50:
                continue
            assert stats.kstest(vals, exact_offset_cdf(site, c)).pvalue > P_MIN, (site, c)


def test_prior_weights_accept_every_move_on_a_coupling_only_likelihood():
    _, relabel = run(4, 3000, weights="prior")
    st = relabel.stats
    assert st["relabel_proposed"] > 100
    assert st["relabel_accepted"] == st["relabel_proposed"]


class NoPriorRatio(Relabel):
    """Uniform host choice without the phi_j(o') / phi_s(o) it needs."""

    def _log_phi(self, j, o):
        return 0.0 if np.isfinite(super()._log_phi(j, o)) else -np.inf


def test_the_relabel_check_can_fail():
    # small offset steps: the occupancy then moves mostly through relabels and
    # births, and the missing ratio has a visible effect
    trace, _ = run(5, N_STEPS, weights="uniform", relabel_cls=NoPriorRatio, offset_radius=0.5)
    p = occupancy_p(trace, BURN, THIN)
    off = min(stats.kstest(v, exact_offset_cdf(s, c)).pvalue
              for s in (0, 1, 2) for c, v in enumerate(offsets_of(trace, s, BURN, THIN))
              if v.size >= 50)
    assert min(p, off) < 1e-6


class NoEnvelope(Envelope):
    def __call__(self, tau, exp_id, lam, n_stretch):
        return np.ones_like(np.asarray(tau, dtype=float))


def test_relabel_keeps_the_analytic_likelihood():
    """On the real model a relabelled state has the same log-likelihood."""
    rng = np.random.default_rng(0)
    exps = ExperimentSet([Experiment(tau=np.linspace(2e-3, 3e-2, 120), n_pulses=n, b_z=400.0,
                                     weight=np.ones(120)) for n in (8, 16)])
    model = AnalyticCCE1(NoEnvelope())
    truth = State.from_sites((0, 3), n_sites=N_SITES, n_exp=2, lam=np.full((1, 2), 3e-3),
                             n_stretch=np.ones((1, 2)), sigma=np.full((1, 2), 0.02),
                             k_max=K_MAX, site_memory=True)
    data = simulate_dataset(truth, exps, TABLE, model, sigma=0.02, rng=rng)
    target = Target(data, model, GaussianL2(), TABLE)
    st = truth.copy()
    st.set_offset(0, 0, 0, 4.0)
    st.set_offset(0, 0, 1, 2.0)                 # site 0 at (104, 42)
    relabel = Relabel(_prior(), TABLE)
    cand, lw, _ = relabel.hosts(st, 0, 0)
    assert set(cand.tolist()) == {0, 1, 2}
    before = target.log_prob(st)[0]
    moved = 0
    for seed in range(40):
        out = relabel.step(st, target, np.random.default_rng(seed))
        if out.site_idx[0, 0] != 0:
            moved += 1
            j = int(out.site_idx[0, 0])
            assert A_PAR[j] + out.dA_par[0, 0] == pytest.approx(104.0)
            assert A_PERP[j] + out.dA_perp[0, 0] == pytest.approx(42.0)
            assert target.log_prob(out)[0] == pytest.approx(before, abs=1e-9)
            assert out.site_dA_par[0, j] == out.dA_par[0, 0]
    assert moved > 0
