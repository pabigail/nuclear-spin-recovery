"""Strong-spin merge / split samples the exact law, offsets included.

A toy whose likelihood depends on the occupied set *and* on the offsets of the
candidate sites, through a bump much narrower than the offset prior: the
situation the move exists for.  With site memory every site has an offset, so
the exact law factorises:

    p(S) ∝ exp(L_occ(S)) / C(n, k) * prod_{s in S, s candidate} E_phi_s[exp(bump_s(o))]

and an occupied candidate's offset follows phi_s(o) exp(bump_s(o)), normalised.
Both are computed by quadrature and compared with what the chain visits.

The offset closed form (``offset_gains``) is checked against direct likelihood
differences on the analytic model.
"""

from __future__ import annotations

from math import comb

import numpy as np
import pytest
from scipy import stats

from nuclear_spin_recovery import (
    RJMCMC,
    RWMH,
    AnalyticCCE1,
    BirthDeathKernel,
    Envelope,
    Experiment,
    ExperimentSet,
    GaussianL2,
    HybridDriver,
    OffsetPeaks,
    RemovalWeights,
    ParameterBlock,
    Schedule,
    SiteScaledOffset,
    SiteSelector,
    SiteTable,
    State,
    Step,
    StrongJump,
    Target,
    Trace,
    gyromagnetic_ratio,
    offset_gains,
    simulate_dataset,
)

from .exact_toy import FIELD, PAIR

pytestmark = pytest.mark.slow
P_MIN = 1e-3

A_PAR = np.array([120.0, -60.0, 20.0, 2.0, 80.0, 30.0])
A_PERP = np.array([45.0, 30.0, 10.0, 1.0, 5.0, 25.0])
N_SITES, K_MAX = len(A_PAR), 4
FRACTION, FLOOR, N_SIGMA = 0.1, 0.5, 5.0
WIDTH = np.column_stack([np.maximum(FLOOR, FRACTION * np.abs(A_PAR)),
                         np.maximum(FLOOR, FRACTION * np.abs(A_PERP))])
CANDIDATES = np.array([0, 1, 4])
# a bump of height 6 at 1.5 prior widths, a fifth of a width across
BUMP_H = 6.0
BUMP_MU = 1.5 * WIDTH
BUMP_SD = 0.2 * WIDTH
BOUNDARY = -9.0
POSITIONS = np.column_stack([np.arange(N_SITES, dtype=float), np.zeros(N_SITES),
                             np.ones(N_SITES)])
TABLE = SiteTable(distance=np.linalg.norm(POSITIONS, axis=1), positions=POSITIONS,
                  a_par=A_PAR, a_perp=A_PERP, isotope=np.array(["13C"] * N_SITES),
                  gyro=np.full(N_SITES, 6.7283))


def bump(site, o_par, o_perp):
    z = (((o_par - BUMP_MU[site, 0]) / BUMP_SD[site, 0]) ** 2
         + ((o_perp - BUMP_MU[site, 1]) / BUMP_SD[site, 1]) ** 2)
    return BUMP_H * np.exp(-0.5 * z)


def occ_like(sites):
    s = set(int(x) for x in sites)
    out = float(sum(FIELD[i] for i in s if i < len(FIELD)))
    out += sum(v for (a, b), v in PAIR.items() if a in s and b in s)
    if len(s) in (0, K_MAX):
        out += BOUNDARY
    return out


class BumpToy:
    site_table = TABLE

    def _one(self, sites, dpar, dperp):
        out = occ_like(sites)
        for s, a, b in zip(sites, dpar, dperp):
            if s in CANDIDATES:
                out += bump(int(s), a, b)
        return out

    def log_prob(self, state, beta=1.0):
        return beta * np.array([
            self._one([int(x) for x in state.site_idx[r, :state.k[r]]],
                      state.dA_par[r, :state.k[r]], state.dA_perp[r, :state.k[r]])
            for r in range(state.n_replicas)])

    def offset_gain(self, state, r, site, o_par, o_perp, beta=1.0):
        cur = [int(x) for x in state.site_idx[r, :state.k[r]]]
        d = occ_like(cur + [site]) - occ_like(cur)
        b = bump(site, np.asarray(o_par), np.asarray(o_perp)) if site in CANDIDATES else 0.0
        return beta * (d + b + np.zeros(np.size(o_par)))


def _prior():
    return SiteScaledOffset(100.0, TABLE, fraction_par=FRACTION, fraction_perp=FRACTION,
                            floor=FLOOR, n_sigma=N_SIGMA, redraw_unoccupied=True)


def _offset_quadrature(site, n=801):
    """Grid, prior weights and bump over the truncated support of ``site``."""
    axes = [np.linspace(-N_SIGMA * w, N_SIGMA * w, n) for w in WIDTH[site]]
    P, Q = np.meshgrid(*axes, indexing="ij")
    phi = np.exp(-0.5 * ((P / WIDTH[site, 0]) ** 2 + (Q / WIDTH[site, 1]) ** 2))
    return axes, phi / phi.sum(), bump(site, P, Q)


def exact_occupancy():
    from itertools import combinations
    factor = {}
    for s in CANDIDATES:
        _, phi, b = _offset_quadrature(int(s))
        factor[int(s)] = float((phi * np.exp(b)).sum())
    cfg = [frozenset(c) for k in range(K_MAX + 1) for c in combinations(range(N_SITES), k)]
    logp = np.array([occ_like(c) - np.log(comb(N_SITES, len(c)))
                     + sum(np.log(factor[s]) for s in c if s in factor) for c in cfg])
    p = np.exp(logp - logp.max())
    return cfg, p / p.sum()


def exact_offset_cdf(site, component):
    axes, phi, b = _offset_quadrature(site)
    w = phi * np.exp(b)
    marg = w.sum(axis=1 - component)
    cdf = np.cumsum(marg) / marg.sum()
    x = axes[component]
    return lambda v: np.interp(v, x, cdf)


def run(seed, n_steps, m_max, with_births, removal=None, order="remove_first"):
    prior = _prior()
    jump = StrongJump(CANDIDATES, K_MAX,
                      OffsetPeaks(prior, grid_sigma=4.0, grid_step=0.5, peak_sd=0.5,
                                  mix=0.3, sharpness=0.5),
                      m_max=m_max, merge_prob=0.4,
                      selector=SiteSelector(prior, step=1.0, rank_scale=1.0, mix=0.2),
                      removal=removal, order=order)
    offsets = RWMH(ParameterBlock("offsets"), prior)
    steps = [Step(jump, 1), Step(offsets, 3)]
    if with_births:
        steps.insert(1, Step(RJMCMC(ParameterBlock("sites"), BirthDeathKernel(k_max=K_MAX)), 1))
    state = State.from_sites((0, 2), n_sites=N_SITES, n_exp=1, lam=np.array([[3e-3]]),
                             n_stretch=np.ones((1, 1)), sigma=np.array([[0.1]]),
                             k_max=K_MAX, site_memory=True)
    trace = Trace(n_sites=N_SITES, k_max=K_MAX, n_exp=1)
    HybridDriver(Schedule(steps)).run(state, BumpToy(), np.random.default_rng(seed),
                                      n_steps, trace=trace)
    return trace, jump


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
    obs = np.append(counts[~rare], counts[rare].sum())
    exp = np.append(expected[~rare], expected[rare].sum())
    return stats.chisquare(obs, exp).pvalue


def offsets_of(trace, site, burn, thin):
    s = np.asarray(trace.site_idx)[burn::thin]
    k = np.asarray(trace.k)[burn::thin]
    live = (np.arange(K_MAX)[None, :] < k[:, None]) & (s == site)
    return (np.asarray(trace.dA_par)[burn::thin][live],
            np.asarray(trace.dA_perp)[burn::thin][live])


# Thinning is measured: without births the occupancy changes only on an
# accepted jump (about one step in thirty), and at thin 20 the chi-square is
# driven by autocorrelation (p 2e-18 on a chain that gives p 0.21 at thin 100
# and 0.70 at thin 200, with every offset KS test passing).  The offsets are
# slower still: at m_max = 0, thin 20 gives KS p-values down to 4e-4 on chains
# whose thin-100 p-values are all above 0.16, on two seeds.
# Informed removal at scale 0.2, mix 0.02: the toy's leave-one-out terms differ
# by a few nats, so the weights are far from uniform.  At scale 2 they are
# close enough to uniform that scoring D as uniform still passed (p 0.58); at
# 0.2 it fails at p < 1e-7 on two seeds (test_the_removal_check_can_fail).
@pytest.mark.parametrize("m_max,with_births,n_steps,thin,removal,order", [
    (0, True, 200_000, 100, None, "remove_first"),
    (2, False, 300_000, 150, None, "remove_first"),
    (2, True, 200_000, 100, None, "remove_first"),
    (2, False, 300_000, 150, RemovalWeights(0.2, 0.02), "remove_first"),
    (2, True, 200_000, 100, RemovalWeights(0.2, 0.02), "remove_first"),
    (3, False, 300_000, 150, None, "add_first"),
    (3, False, 300_000, 150, RemovalWeights(0.2, 0.02), "add_first"),
    (3, True, 200_000, 100, RemovalWeights(0.2, 0.02), "add_first")],
    ids=["m0", "m2", "m2-births", "m2-informed", "m2-informed-births",
         "add-first-m3", "add-first-m3-informed", "add-first-m3-informed-births"])
def test_merge_split_reproduces_the_exact_law(m_max, with_births, n_steps, thin, removal, order):
    trace, jump = run(seed=7 + m_max, n_steps=n_steps, m_max=m_max, with_births=with_births,
                      removal=removal, order=order)
    assert jump.stats.get("merge_accepted", 0) > 500 and jump.stats.get("split_accepted", 0) > 500
    assert occupancy_p(trace, 5_000, thin) > P_MIN
    for site in CANDIDATES:
        par, perp = offsets_of(trace, int(site), 5_000, thin)
        assert par.size > 200
        for comp, v in enumerate((par, perp)):
            p = stats.kstest(v, exact_offset_cdf(int(site), comp)).pvalue
            assert p > P_MIN, f"site {site} component {comp}: p = {p:.2g}"


def test_the_offset_check_can_fail():
    """Scored against the prior alone (no bump), the same draws must fail."""
    trace, _ = run(seed=7, n_steps=60_000, m_max=0, with_births=True)
    par, _ = offsets_of(trace, 0, 2_000, 20)
    wrong = stats.truncnorm(-N_SIGMA, N_SIGMA, scale=WIDTH[0, 0]).cdf
    assert stats.kstest(par, wrong).pvalue < 1e-6


# ------------------------------------------------------------------ closed form

class NoEnvelope(Envelope):
    def __call__(self, tau, exp_id, lam, n_stretch):
        return np.ones_like(np.asarray(tau, dtype=float))


def test_offset_gains_closed_form_matches_likelihood_differences():
    centres = np.array([(100.0, 100.0), (10.0, 10.0), (100.0, 50.0), (60.0, 80.0)])
    n = len(centres)
    pos = np.column_stack([np.arange(n, dtype=float), np.zeros(n), np.full(n, 2.0)])
    table = SiteTable(distance=np.linalg.norm(pos, axis=1), positions=pos,
                      a_par=centres[:, 0], a_perp=centres[:, 1],
                      isotope=np.array(["13C"] * n),
                      gyro=np.full(n, gyromagnetic_ratio("13C")))
    model = AnalyticCCE1(NoEnvelope())

    def make(sites):
        return State.from_sites(sites, n_sites=n, n_exp=1, lam=np.ones((1, 1)),
                                n_stretch=np.ones((1, 1)), sigma=np.full((1, 1), 0.02),
                                k_max=3, site_memory=True)

    truth = make((0, 2))
    truth.set_offset(0, 0, 0, 3.0)
    exp = Experiment(tau=np.linspace(2e-3, 3e-2, 120), n_pulses=16, b_z=403.0,
                     weight=np.ones(120))
    data = simulate_dataset(truth, ExperimentSet([exp]), table, model, sigma=0.01,
                            rng=np.random.default_rng(0))
    target = Target(data, model, GaussianL2(), table)
    base = make((1,))
    base.set_offset(0, 0, 1, -0.7)
    o_par = np.array([-4.0, 0.0, 2.5, 6.0])
    o_perp = np.array([1.0, -3.0, 0.0, 2.0])
    g = offset_gains(target, base, 0, 3, o_par, o_perp, beta=0.7)
    lp0 = target.log_prob(base, beta=0.7)[0]
    for i in range(o_par.size):
        s = base.copy()
        s.add_spin(0, 3)
        s.set_offset(0, 1, 0, o_par[i])
        s.set_offset(0, 1, 1, o_perp[i])
        assert np.isclose(g[i], target.log_prob(s, beta=0.7)[0] - lp0, rtol=1e-8, atol=1e-6)


def test_the_removal_check_can_fail():
    """Scoring an informed removal as if it were uniform must fail."""
    class AsIfUniform(RemovalWeights):
        @staticmethod
        def log_q(w, idx):
            return -np.log(comb(len(w), len(idx))) if idx else 0.0
    trace, _ = run(seed=11, n_steps=300_000, m_max=2, with_births=False,
                   removal=AsIfUniform(0.2, 0.02))
    assert occupancy_p(trace, 5_000, 150) < 1e-6


def test_the_add_first_removal_check_can_fail(monkeypatch):
    """Add-first: if the split scores its removal on x alone, without t, it must fail."""
    rw = RemovalWeights(0.2, 0.02)
    real = StrongJump._removal_lq
    monkeypatch.setattr(StrongJump, "_removal_lq",
                        lambda self, target, st, r, beta, idx, add:
                        real(self, target, st, r, beta, idx, None))
    trace, _ = run(seed=12, n_steps=300_000, m_max=3, with_births=False, removal=rw,
                   order="add_first")
    assert occupancy_p(trace, 5_000, 150) < 1e-6


def test_removal_set_probability_sums_to_one():
    w = np.array([0.5, 0.2, 0.2, 0.1])
    from itertools import combinations
    for m in (1, 2, 3):
        tot = sum(np.exp(RemovalWeights.log_q(w, c)) for c in combinations(range(4), m))
        assert np.isclose(tot, 1.0)
