"""Data-informed birth proposals for RJMCMC.

A uniform birth picks one of ~3,500 free sites; for a weak spin almost every
such proposal lands on a site the data do not support and is rejected.
:class:`ResidualBirths` instead proposes a site in proportion to how much adding
it would raise the log-likelihood of the **current** configuration,

    q(s | x) = eps / n_free + (1 - eps) * softmax_{free}( sharpness * g_s(x) ),

mixed with the uniform proposal (eps > 0) so that every free site stays
reachable.  ``g_s(x)`` is the tempered gain of adding a spin at site ``s`` to
``x`` at its table coupling (offsets are ignored: ``q`` may be any function of
``x``, it only has to be the one used in both directions).

Detailed balance needs the reverse probability as well: a death that removes
the spin at ``s`` from ``x'`` is the reverse of a birth of ``s`` into
``x = x' - s``, so its ratio carries ``q(s | x' - s)``, evaluated on the
post-death configuration.  With the package's prior (uniform on k, uniform over
configurations of a given k) the birth acceptance term becomes

    log_ratio(birth of s) = log(p_d / p_b) + dlogp(k) - log(n_free * q(s | x))

and the death term its negative with ``x`` the post-death state; with the
uniform proposal ``n_free * q = 1`` and both reduce to the original kernel.

The gain of every site for a Gaussian likelihood and the analytic CCE-1 model
is one matrix product.  With ``f`` the predicted coherence of ``x``,
``h = f - 1/2``, residual ``rho = d - f``, point weight ``c = w / sigma^2`` and
``U_s = 1 - M_s`` the single-spin modulation deficit of site ``s``,

    g_s = -sum_j c_j rho_j h_j U_sj - 1/2 sum_j c_j h_j^2 U_sj^2,

exactly the change in log-likelihood of adding ``s``.  ``U`` depends only on the
data's (tau, N, b_z), so it is computed once per target.  Sites whose
modulation never departs from 1 by more than ``min_deficit`` get gain 0 by
definition (part of ``q``, not an approximation of the target).
"""

from __future__ import annotations

import numpy as np

from ..forward.analytic import AnalyticCCE1, single_spin_modulation
from ..likelihood.gaussian import GaussianL2


class _Deficits:
    """U and U^2 for the sites that modulate at all, cached on a target."""

    def __init__(self, target, min_deficit):
        ex, table = target.expset, target.site_table
        live = np.asarray(ex.weight_all, float) > 0
        self.points = np.flatnonzero(live)
        tau = ex.tau_all[self.points][None, :]
        n = ex.n_pulses_per_point[self.points][None, :]
        b = ex.b_z_per_point[self.points][None, :]
        rows, keep = [], []
        for lo in range(0, len(table), 512):
            sl = slice(lo, min(lo + 512, len(table)))
            m = single_spin_modulation(tau, table.a_par[sl, None], table.a_perp[sl, None],
                                       n, b, table.gyro[sl, None])
            u = 1.0 - m
            ok = np.abs(u).max(axis=1) > min_deficit
            rows.append(u[ok])
            keep.append(np.arange(sl.start, sl.stop)[ok])
        self.sites = np.concatenate(keep)
        self.U = np.concatenate(rows) if rows else np.zeros((0, self.points.size))
        self.U2 = self.U ** 2
        self.n_sites = len(table)


def site_gains(target, state, beta=1.0, min_deficit=1e-4):
    """Tempered log-likelihood gain of adding a spin at each site. (R, n_sites)

    A target may supply its own ``site_gain(state, beta)``; otherwise the
    Gaussian / analytic-CCE-1 closed form above is used.
    """
    custom = getattr(target, "site_gain", None)
    if custom is not None:
        return np.asarray(custom(state, beta), float)
    if not isinstance(target.likelihood, GaussianL2) or not isinstance(target.model,
                                                                       AnalyticCCE1):
        raise TypeError("residual births need a GaussianL2 likelihood and the "
                        "AnalyticCCE1 model, or a target with site_gain()")
    cache = target.__dict__.get("_birth_deficits")
    if cache is None or cache[0] != min_deficit:
        cache = (min_deficit, _Deficits(target, min_deficit))
        target._birth_deficits = cache
    d = cache[1]
    ex = target.expset
    f = target.model.coherence(state, ex, target.site_table)[:, d.points]
    h = f - 0.5
    rho = ex.data_all[None, d.points] - f
    sigma = state.sigma[:, ex.exp_id[d.points]]
    c = ex.weight_all[None, d.points] / sigma ** 2
    g = -(c * rho * h) @ d.U.T - 0.5 * (c * h * h) @ d.U2.T
    out = np.zeros((state.n_replicas, d.n_sites))
    out[:, d.sites] = beta * g
    return out


class ResidualBirths:
    """Birth-site proposal: uniform mixed with a softmax of the site gains."""

    def __init__(self, mix=0.2, sharpness=1.0, min_deficit=1e-4):
        self.mix = float(mix)
        self.sharpness = float(sharpness)
        self.min_deficit = float(min_deficit)
        if not 0.0 < self.mix <= 1.0:
            raise ValueError(f"mix must be in (0, 1], got {mix}: the uniform part keeps "
                             "every free site reachable")
        if self.sharpness < 0:
            raise ValueError(f"sharpness must be non-negative, got {sharpness}")

    def gains(self, target, state, beta):
        return site_gains(target, state, beta, self.min_deficit)

    def log_q(self, gains_row, free):
        """log q(s) for every s in ``free`` (an index array), from one replica's gains."""
        n = free.size
        z = self.sharpness * gains_row[free]
        z = z - z.max()
        soft = np.exp(z)
        soft /= soft.sum()
        return np.log(self.mix / n + (1.0 - self.mix) * soft)
