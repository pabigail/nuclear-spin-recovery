"""Hierarchical slack: update the hyperparameters of a distance-dependent offset prior.

Why
---
Without DFT the table's error near the defect is unknown in size and in how fast it
falls off.  ``DistanceSlackOffset`` gives every site a width that depends on
theta = (s_par, s_perp, length); this move lets the data set theta, so the slack
need not be guessed.

The move
--------
State with site memory: every site j has an offset o_j (live if occupied,
remembered otherwise) with prior phi_j(o_j | theta), a Gaussian of width w_j(theta)
truncated at n_sigma widths, and theta has a log-uniform hyperprior on a box.
The joint prior is p(theta) prod_j phi_j(o_j | theta), and the likelihood does not
depend on theta.

Updating theta with every remembered offset held fixed would weigh all n_sites
memories (thousands of draws from the old prior) against the few occupied
offsets, and theta would hardly move.  So the proposal changes theta AND redraws
every unoccupied site's memory from the new prior:

    log theta'_i = log theta_i + step * N(0, 1)       (one learned component i)
    u'_j ~ phi_j(. | theta')                           (every unoccupied j)

The reverse move from (theta', u') proposes theta and u_j ~ phi_j(. | theta).
The acceptance ratio

    p(theta') prod_occ phi(o | theta') prod_unocc phi(u' | theta')
    -------------------------------------------------------------- x q-ratio
    p(theta)  prod_occ phi(o | theta)  prod_unocc phi(u | theta)

with q-ratio = prod_unocc phi(u | theta) / phi(u' | theta') times the random-walk
ratio: the unoccupied terms cancel exactly.  A random walk in log theta is
symmetric in log theta, and a log-uniform hyperprior is flat in log theta, so

    alpha = prod_occ phi_j(o_j | theta') / phi_j(o_j | theta)

(zero if theta' leaves its box or an occupied offset leaves its new support),
with the normalised densities: the 1 / w_j factors do not cancel.  Neither the
occupancy nor any live coupling changes, so the target (likelihood) is not called.

The first step on a state without ``State.slack`` gives every replica the prior's
default theta (which every move has been using until then), so the chain is
unchanged up to that point.
"""

from __future__ import annotations

import numpy as np

from .base import Algorithm, ParameterBlock


class SlackUpdate(Algorithm):
    """Random-walk update of learned slack hyperparameters (module docstring)."""

    def __init__(self, prior, step=0.2, repeats=10):
        self.block = ParameterBlock("offsets")
        if not getattr(prior, "hierarchical", False):
            raise ValueError("slack needs an offsets prior with learned hyperparameters "
                             "(width = 'distance' with a non-empty learn list)")
        self.prior = prior
        self.log_step = float(step)
        if self.log_step <= 0:
            raise ValueError(f"step must be positive, got {step}")
        # The move never calls the likelihood, so it is cheap: each step makes
        # ``repeats`` updates (a composition of exact kernels), keeping theta well
        # mixed without taking schedule steps from the moves that need the data.
        self.repeats = int(repeats)
        if self.repeats < 1:
            raise ValueError(f"repeats must be at least 1, got {repeats}")

    @property
    def label(self) -> str:
        return "slack:offsets"

    @staticmethod
    def ensure(state, prior):
        """Give ``state`` a per-replica theta (the prior's default) if it has none."""
        if state.slack is None:
            state.slack = np.repeat(prior.default[None, :], state.n_replicas, axis=0)
        return state

    def log_ratio_occupied(self, state, r, theta, theta_new):
        k = int(state.k[r])
        sites = state.site_idx[r, :k]
        o = np.column_stack([state.dA_par[r, :k], state.dA_perp[r, :k]])
        return (self.prior.log_density_sites(o, sites, theta_new)
                - self.prior.log_density_sites(o, sites, theta))

    def step(self, state, target, rng, beta=1.0):
        if not state.has_site_memory:
            raise ValueError("slack needs site memory: it redraws unoccupied sites' offsets")
        out = self.ensure(state.copy(), self.prior)
        proposed = accepted = 0
        for r in [r for r in range(out.n_replicas) for _ in range(self.repeats)]:
            theta = out.slack[r].copy()
            i = int(rng.choice(self.prior.learn_idx))
            new = theta.copy()
            new[i] = theta[i] * np.exp(self.log_step * rng.normal())
            proposed += 1
            if not self.prior.in_bounds(new):
                continue
            log_alpha = self.log_ratio_occupied(out, r, theta, new)
            if not np.log(rng.uniform()) < log_alpha:
                continue
            accepted += 1
            out.slack[r] = new
            free = np.flatnonzero(~out.occupied[r])
            draws = self.prior.draw_sites(rng, free, new)
            out.site_dA_par[r, free] = draws[:, 0]
            out.site_dA_perp[r, free] = draws[:, 1]
        self._count("slack_proposed", proposed)
        self._count("slack_accepted", accepted)
        return out
