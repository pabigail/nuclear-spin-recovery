"""Parallel tempering.

J replicas run at inverse temperatures beta_j = 2^-j, zero-indexed so replica 0
is the cold chain sampling the true posterior.  Hot replicas exist to carry
configurations across barriers; only the cold chain is retained.  See
docs/model-specification.md Sec. 8.4.

Two options decide how well the hot rungs can do that job.

``swap`` is which rungs exchange.  ``"random"`` (the original) proposes one
uniformly random pair per step; on a geometric ladder most such pairs are far
apart in temperature, and those swaps are almost never accepted.  ``"adjacent"``
proposes one random neighbouring pair.  ``"even_odd"`` alternates between all
even pairs (0,1), (2,3), ... and all odd pairs (1,2), (3,4), ... on successive
steps, the deterministic even-odd scheme of Okabe et al. (2001), studied as
non-reversible parallel tempering by Syed et al. (2022): a configuration can
then travel the whole ladder in J steps instead of diffusing over ~J^2.  Each
swap set is a composition of independent Metropolis exchanges of disjoint
pairs, so every step leaves the joint (product) distribution invariant.

``persistent`` keeps the hot rungs from one call of :meth:`run` to the next.
Without it each call starts every rung from the cold state, so a schedule
that interleaves a 40-step tempering block with other blocks restarts its hot
rungs every cycle and they never wander further than 40 steps.  With it the
hot rungs are auxiliary variables of an extended target, pi(x_0) times
prod_j pi_beta_j(x_j); the other blocks of the schedule update x_0 alone and
leave that target invariant, so the composition still samples pi on rung 0.
The ladder is forgotten by :meth:`reset`, which a new chain must call.
"""

from __future__ import annotations

import numpy as np

from .base import Algorithm


def geometric_ladder(n_replicas):
    """beta_j = 2 ** -j for j = 0 .. n_replicas - 1, so beta_0 = 1."""
    return [2.0 ** -j for j in range(int(n_replicas))]


class ParallelTempering(Algorithm):
    """Runs an inner schedule on each rung of a temperature ladder.

    The inner argument is a Schedule rather than a single algorithm: a rung
    typically advances both continuous and discrete blocks before a swap is
    attempted.
    """

    SWAPS = ("random", "adjacent", "even_odd")

    def __init__(self, inner, n_replicas=10, betas=None, swap="random",
                 persistent=False):
        self.inner = inner
        self.n_replicas = int(n_replicas)
        if swap not in self.SWAPS:
            raise ValueError(f"swap must be one of {list(self.SWAPS)}, got {swap!r}")
        self.swap = swap
        self.persistent = bool(persistent)
        self._ladder = None
        self._parity = 0
        betas = geometric_ladder(self.n_replicas) if betas is None else list(betas)
        if len(betas) != self.n_replicas:
            raise ValueError(
                f"{len(betas)} inverse temperatures for {self.n_replicas} replicas")
        if not np.isclose(betas[0], 1.0):
            raise ValueError(f"beta_0 must be 1, got {betas[0]}")
        if np.any(np.diff(betas) > 0):
            raise ValueError("inverse temperatures must be non-increasing")
        self.betas = betas
        #: ``(a, b, accepted)`` for the most recent swap attempt, or None
        #: before the first.  A diagnostic: nothing in the sampler reads it.
        self.last_swap = None

    @property
    def block(self):
        """PT has no single block; it inherits whatever its inner schedule updates."""
        return None

    @property
    def label(self) -> str:
        blocks = "+".join(
            step.algorithm.block.name for step in self.inner
            if getattr(step.algorithm, "block", None) is not None)
        return f"pt:{blocks}" if blocks else "pt"

    def step(self, state, target, rng, beta=1.0):
        """Advance every rung one inner pass, then attempt one swap.

        Expects a state already expanded to ``n_replicas`` replicas.
        """
        for step in self.inner:
            for _ in range(step.n_steps):
                state = self._advance_rungs(state, step.algorithm, target, rng)
        return self.attempt_swap(state, target, rng)

    def reset(self):
        """Clear the counters (the inner algorithms' too) and the kept ladder."""
        super().reset()
        self._ladder = None
        self._parity = 0
        for step in self.inner:
            step.algorithm.reset()

    @property
    def inner_stats(self) -> dict:
        """The inner algorithms' counters, summed over every rung, by label."""
        out = {}
        for step in self.inner:
            for key, n in step.algorithm.stats.items():
                name = f"{step.algorithm.label}.{key}"
                out[name] = out.get(name, 0) + n
        return out

    def _advance_rungs(self, state, algorithm, target, rng):
        """One inner step per rung, each against its own inverse temperature.

        Rungs are advanced one at a time because each needs a different beta;
        the algorithm itself is unchanged and unaware of the ladder.
        """
        out = state.copy()
        for j, beta in enumerate(self.betas):
            single = _extract(state, j)
            moved = algorithm.step(single, target, rng, beta=beta)
            _implant(out, j, moved)
        return out

    def attempt_swap(self, state, target, rng):
        """Propose exchanging two rungs, accept or reject, return the state.

        Computed in the reduced form of spec Sec. 8.4,

            log alpha = (beta_a - beta_b) (log L(p_b) - log L(p_a)),

        which needs only the untempered log-likelihoods and is numerically
        stable where the product of four tempered terms is not.
        """
        if self.n_replicas < 2:
            return state
        if self.swap == "random":
            a, b = (int(j) for j in rng.choice(self.n_replicas, size=2,
                                               replace=False))
        elif self.swap == "adjacent":
            a = int(rng.integers(self.n_replicas - 1))
            b = a + 1
        else:
            return self._swap_even_odd(state, target, rng)
        untempered = target.log_prob(state, beta=1.0)
        log_alpha = (self.betas[a] - self.betas[b]) * (
            untempered[b] - untempered[a])
        accepted = bool(np.log(rng.uniform()) < log_alpha)
        self.last_swap = (a, b, accepted)
        lo, hi = min(a, b), max(a, b)
        self._count(f"swap_{lo}_{hi}_proposed")
        self._count(f"swap_{lo}_{hi}_accepted", accepted)
        if not accepted:
            return state
        out = state.copy()
        for name in out.replica_fields():
            arr = getattr(out, name)
            arr[[a, b]] = arr[[b, a]]
        out.occupied[[a, b]] = out.occupied[[b, a]]
        return out

    def _swap_even_odd(self, state, target, rng):
        """Attempt every pair of one parity at once; the parity alternates per call."""
        untempered = target.log_prob(state, beta=1.0)
        pairs = range(self._parity, self.n_replicas - 1, 2)
        self._parity = 1 - self._parity
        out = state
        for a in pairs:
            b = a + 1
            log_alpha = (self.betas[a] - self.betas[b]) * (untempered[b] - untempered[a])
            accepted = bool(np.log(rng.uniform()) < log_alpha)
            self.last_swap = (a, b, accepted)
            self._count(f"swap_{a}_{b}_proposed")
            self._count(f"swap_{a}_{b}_accepted", accepted)
            if accepted:
                if out is state:
                    out = state.copy()
                for name in out.replica_fields():
                    arr = getattr(out, name)
                    arr[[a, b]] = arr[[b, a]]
                out.occupied[[a, b]] = out.occupied[[b, a]]
        return out

    def _start_ladder(self, state):
        """The ladder a call starts from: kept hot rungs under a new cold one, or fresh."""
        kept = self._ladder
        if (self.persistent and kept is not None
                and kept.n_exp == state.n_exp and kept.k_max == state.k_max
                and kept.n_sites == state.n_sites
                and kept.has_site_memory == state.has_site_memory):
            ladder = kept.copy()
            _implant(ladder, 0, state)
            return ladder
        return state.expand_replicas(self.n_replicas)

    def run(self, state, target, rng, n_steps, trace=None, beta=1.0):
        """Expand to the ladder, advance, then collapse to the cold chain.

        The ladder persists across the whole block: expanding and collapsing
        every step would restart the hot rungs from the cold one each time,
        which is exactly the exploration the ladder exists to accumulate.
        """
        ladder = self._start_ladder(state)
        for _ in range(int(n_steps)):
            ladder = self.step(ladder, target, rng)
            if trace is not None:
                cold = ladder.collapse_to_cold()
                trace.append(cold, target.log_prob(cold, beta=1.0), self.label)
        if self.persistent:
            self._ladder = ladder.copy()
        return ladder.collapse_to_cold()


def _extract(state, j):
    """Replica j as a standalone single-replica state."""
    out = state.collapse_to_cold()
    for name in state.replica_fields():
        getattr(out, name)[0] = getattr(state, name)[j]
    out.occupied[0] = state.occupied[j]
    return out


def _implant(state, j, single):
    """Write a single-replica state back into rung j."""
    for name in state.replica_fields():
        getattr(state, name)[j] = getattr(single, name)[0]
    state.occupied[j] = single.occupied[0]
