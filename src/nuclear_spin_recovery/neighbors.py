"""Radius-limited neighbour lists over lattice sites.

Precomputed once per site table and reused by the discrete random walk, which
proposes a move to another site within ``radius`` of the current one.  The
radius is bounded below by the nearest-neighbour distance of the lattice
(1.54 Angstrom in diamond).  See docs/model-specification.md Sec. 8.2.
"""

from __future__ import annotations

import numpy as np


class NeighborIndex:
    """Sites within a fixed radius of each site, excluding the site itself."""

    def __init__(self, positions, radius):
        self.positions = np.asarray(positions, dtype=float)
        self.radius = float(radius)
        if self.radius <= 0.0:
            raise ValueError(f"radius must be positive, got {radius}")
        self._lists = self._build()

    def _build(self):
        pos = self.positions
        n = len(pos)
        lists = []
        for i in range(n):
            d = np.linalg.norm(pos - pos[i], axis=1)
            within = (d <= self.radius) & (np.arange(n) != i)
            lists.append(np.flatnonzero(within))
        return lists

    def __len__(self) -> int:
        return len(self.positions)

    def neighbors(self, site):
        """Indices of sites within ``radius`` of ``site``, ascending."""
        return self._lists[int(site)]

    def count_available(self, site, occupied, ignore=None):
        """Number of unoccupied neighbours of ``site``.

        ``ignore`` is the site of the spin currently being moved, which must
        not count against its own move.  This count is what makes the discrete
        proposal asymmetric; see :class:`~nuclear_spin_recovery.proposals.
        DiscreteLatticeWalk`.
        """
        nb = self._lists[int(site)]
        if nb.size == 0:
            return 0
        free = ~np.asarray(occupied, dtype=bool)[nb]
        if ignore is not None:
            free |= nb == int(ignore)
        return int(free.sum())


class CouplingNeighborIndex(NeighborIndex):
    """Sites whose hyperfine couplings, not positions, are within ``radius``.

    The lattice walk moves a spin to a nearby *site*; the alternatives that
    actually compete for a weak spin are sites with nearly the same
    (A_par, A_perp), which are often nowhere near it in space.  This index is
    the same radius rule in coupling space, on the coordinates

        u = scale * asinh(A_par / scale),   v = scale * asinh(A_perp / scale),

    which are the couplings themselves (kHz) well below ``scale`` and their
    logarithm well above it: a fixed radius is then about ``radius`` kHz for
    weak spins and a fixed *fraction* for strong ones.  Symmetry-equivalent
    sites (closer than ``min_separation``) are not neighbours: a move between
    them changes nothing the data can see.  Both rules are symmetric in the
    pair, which is what the walk's proposal ratio relies on.
    """

    def __init__(self, a_par, a_perp, radius, scale=5.0, min_separation=0.05):
        self.scale = float(scale)
        self.min_separation = float(min_separation)
        if self.scale <= 0:
            raise ValueError(f"scale must be positive, got {scale}")
        coords = self.scale * np.arcsinh(
            np.column_stack([np.asarray(a_par, float), np.asarray(a_perp, float)]) / self.scale)
        super().__init__(coords, radius)

    def _build(self):
        pos = self.positions
        lists = []
        for i in range(len(pos)):
            d = np.linalg.norm(pos - pos[i], axis=1)
            lists.append(np.flatnonzero((d <= self.radius) & (d > self.min_separation)))
        return lists
