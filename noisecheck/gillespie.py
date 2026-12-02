"""Gillespie's direct method: one stochastic trajectory.

Each step uses two random numbers:

  r1  decides WHEN the next reaction happens.
      The waiting time is exponential with rate a0 (the total propensity):
          tau = ln(1 / r1) / a0
      r1 is taken as 1 - u with u uniform on [0, 1), so r1 is never 0.

  r2  decides WHICH reaction happens.
      We walk through the reactions adding up their propensities and pick the
      first one whose running sum passes r2 * a0.  Reaction j is therefore
      chosen with probability a_j / a0, and a reaction with propensity 0 can
      never be chosen.

The run stops when a0 is 0 (nothing can ever happen again) or when the next
reaction would happen after the end time.  The trajectory has one row for the
start (time 0) plus one row per reaction firing.

This file is deliberately written as a plain Python loop so it can be read
line by line.  No library does the simulation for us.
"""

from __future__ import annotations

import math
import secrets
from dataclasses import dataclass
from typing import Dict, List, Optional, Union

import numpy as np

from .model import BIMOLECULAR, DIMER, FIRST_ORDER, ZERO_ORDER, Model

SeedLike = Union[None, int, np.random.SeedSequence]

# Random numbers are drawn from the generator in blocks for speed.  The order in
# which they are used is still strictly one after another (r1, r2, r1, r2, ...).
_RANDOM_BLOCK = 4096


@dataclass
class Trajectory:
    species: List[str]
    times: np.ndarray      # shape (n_rows,)       time of start and of each firing
    counts: np.ndarray     # shape (n_rows, n_species)
    t_end: float
    seed: object           # the seed actually used, so the run can be repeated
    stop_reason: str       # "end_time" or "no_reactions_possible"

    @property
    def n_firings(self) -> int:
        return len(self.times) - 1

    def column(self, species: str) -> np.ndarray:
        return self.counts[:, self.species.index(species)]

    def value_at(self, t: float) -> np.ndarray:
        """Counts at time t: the state after the last firing at or before t."""
        i = int(np.searchsorted(self.times, t, side="right")) - 1
        return self.counts[i]


def new_seed() -> int:
    """A fresh random seed, reported back to the user so the run can be repeated."""
    return secrets.randbelow(2**31)


def make_rng(seed: SeedLike):
    if seed is None:
        seed = new_seed()
    return np.random.Generator(np.random.PCG64(seed)), seed


def simulate(model: Model, t_end: float, seed: SeedLike = None,
             overrides: Optional[Dict[str, float]] = None,
             max_firings: int = 5_000_000) -> Trajectory:
    """Run the Gillespie direct method once from time 0 to t_end."""
    if not (t_end > 0):
        raise ValueError("End time must be greater than 0.")
    m = model.with_overrides(overrides)
    rng, seed_used = make_rng(seed)

    # --- set-up: turn the model into plain Python lists for a fast loop -----
    n_rxn = m.n_reactions
    kinds, idx1, idx2 = (list(map(int, a)) for a in m.propensity_spec())
    k = [float(v) for v in m.rate_vector()]
    S = m.stoichiometry()
    # For each reaction, the (species index, change) pairs that are non-zero.
    # Boundary species have all-zero rows, so they are never changed.
    changes = [[(i, int(S[i, j])) for i in range(m.n_species) if S[i, j] != 0]
               for j in range(n_rxn)]

    x = [int(v) for v in m.initial_vector()]   # current counts
    t = 0.0
    times = [0.0]
    rows = [tuple(x)]
    a = [0.0] * n_rxn
    stop_reason = "end_time"

    uniforms = rng.random(_RANDOM_BLOCK)
    pos = 0

    while True:
        # 1. propensity of every reaction, and their total a0
        a0 = 0.0
        for j in range(n_rxn):
            kind = kinds[j]
            if kind == ZERO_ORDER:
                aj = k[j]
            elif kind == FIRST_ORDER:
                aj = k[j] * x[idx1[j]]
            elif kind == BIMOLECULAR:
                aj = k[j] * x[idx1[j]] * x[idx2[j]]
            else:  # DIMER
                n = x[idx1[j]]
                aj = k[j] * n * (n - 1) / 2.0
            a[j] = aj
            a0 += aj

        # 2. nothing can happen any more: counts stay as they are for ever
        if a0 <= 0.0:
            stop_reason = "no_reactions_possible"
            break

        # 3. two random numbers
        if pos + 2 > _RANDOM_BLOCK:
            uniforms = rng.random(_RANDOM_BLOCK)
            pos = 0
        r1 = 1.0 - uniforms[pos]          # in (0, 1], so ln(1/r1) is finite
        r2 = uniforms[pos + 1]            # in [0, 1)
        pos += 2

        # 4. WHEN: exponential waiting time with rate a0
        tau = math.log(1.0 / r1) / a0
        if t + tau > t_end:
            break

        # 5. WHICH: first reaction whose running sum passes r2 * a0
        target = r2 * a0
        running = 0.0
        chosen = -1
        for j in range(n_rxn):
            running += a[j]
            if running > target:
                chosen = j
                break
        if chosen < 0:
            # Only possible through floating-point rounding when r2 is very
            # close to 1: pick the last reaction that can actually fire.
            chosen = max(j for j in range(n_rxn) if a[j] > 0)

        # 6. advance the clock, update counts, record the new state
        t += tau
        for i, d in changes[chosen]:
            x[i] += d
        times.append(t)
        rows.append(tuple(x))

        if len(times) > max_firings:
            raise RuntimeError(
                f"Stopped after {max_firings:,} reactions at time {t:.4g} of {t_end}. "
                f"The model may be growing without limit; try a shorter end time.")

    return Trajectory(species=list(m.species), times=np.array(times),
                      counts=np.array(rows, dtype=np.int64).reshape(len(rows), m.n_species),
                      t_end=float(t_end), seed=seed_used, stop_reason=stop_reason)
