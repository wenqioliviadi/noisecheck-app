"""Validation tests V1 and V3, runnable from the command line or the web page.

Pass criteria are fixed here in advance, as in the specification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
from scipy import stats

from .ensemble import ensemble, run_seed
from .gillespie import simulate
from .output import ensemble_csv, trajectory_csv
from .parser import load

BIRTH_DEATH_TEXT = """\
# Birth-death model for V1: steady state is Poisson with mean k1/k2 = 100
birth: -> A; k1
death: A -> ; k2
A = 0
k1 = 10
k2 = 0.1
"""


@dataclass
class V1SeedResult:
    seed: int
    mean: float
    variance: float
    fano: float            # variance / mean, should be 1 for a Poisson distribution
    chi2_p: float
    passed: bool
    finals: np.ndarray = field(repr=False)


@dataclass
class V1Result:
    seeds: List[V1SeedResult]
    expected_mean: float
    n_runs: int
    t_end: float
    passed: bool
    criteria: str


def _chi_square_poisson(values: np.ndarray, lam: float):
    """Goodness of fit of integer data to Poisson(lam).

    Bins are single values, merged from the left until each has an expected
    count of at least 5; the lowest bin also takes everything below it and the
    highest everything above, so expected counts add up to N.
    """
    n = len(values)
    lo, hi = int(stats.poisson.ppf(1e-9, lam)), int(stats.poisson.isf(1e-9, lam)) + 1
    ks = np.arange(lo, hi + 1)
    expected = n * stats.poisson.pmf(ks, lam)
    expected[0] = n * stats.poisson.cdf(lo, lam)
    expected[-1] = n * stats.poisson.sf(hi - 1, lam)
    observed = np.array([np.sum(values <= lo)] +
                        [np.sum(values == k) for k in ks[1:-1]] +
                        [np.sum(values >= hi)], dtype=float)
    bins_o, bins_e, acc_o, acc_e = [], [], 0.0, 0.0
    for o, e in zip(observed, expected):
        acc_o += o; acc_e += e
        if acc_e >= 5:
            bins_o.append(acc_o); bins_e.append(acc_e); acc_o = acc_e = 0.0
    if acc_e > 0:
        bins_o[-1] += acc_o; bins_e[-1] += acc_e
    bins_o, bins_e = np.array(bins_o), np.array(bins_e)
    bins_e *= bins_o.sum() / bins_e.sum()
    return stats.chisquare(bins_o, bins_e).pvalue


def run_v1(seeds=(1, 2, 3, 4, 5), n_runs: int = 1000, t_end: float = 100.0,
           progress=None) -> V1Result:
    """V1: the right amount of randomness.

    Birth-death model, 1000 runs to t = 100, final A collected.  Each seed
    passes if variance/mean is within 0.865-1.135 (three standard errors), the
    mean is within 1 of 100, and a chi-square test against the Poisson
    distribution gives p > 0.01.  V1 passes if at least 4 of 5 seeds pass.
    """
    model = load(BIRTH_DEATH_TEXT)
    k1, k2 = model.rates["k1"], model.rates["k2"]
    lam = k1 / k2 * (1 - math.exp(-k2 * t_end))   # exact Poisson mean at t_end
    results = []
    for s in seeds:
        res = ensemble(model, t_end, n_runs, t_end, seed=s, keep_runs=0)
        finals = res.final[:, 0].astype(float)
        mean, var = finals.mean(), finals.var(ddof=1)
        fano = var / mean
        p = _chi_square_poisson(finals, lam)
        ok = (0.865 <= fano <= 1.135) and abs(mean - k1 / k2) < 1 and p > 0.01
        results.append(V1SeedResult(s, mean, var, fano, p, ok, finals))
        if progress:
            progress(len(results), len(seeds))
    return V1Result(seeds=results, expected_mean=lam, n_runs=n_runs, t_end=t_end,
                    passed=sum(r.passed for r in results) >= 4,
                    criteria="variance/mean in [0.865, 1.135], |mean - 100| < 1, chi-square p > 0.01; "
                             "at least 4 of 5 seeds must pass")


@dataclass
class V3Result:
    checks: Dict[str, bool]
    passed: bool


def run_v3(model=None, t_end: float = 50.0) -> V3Result:
    """V3: the same seed gives identical output files; different seeds do not."""
    if model is None:
        model = load(BIRTH_DEATH_TEXT)
    single = lambda s: trajectory_csv(simulate(model, t_end, seed=s))
    ens = lambda s: ensemble_csv(ensemble(model, t_end, 50, 1.0, seed=s, keep_runs=0))
    r_ens = ensemble(model, t_end, 20, 1.0, seed=7)
    alone = simulate(model, t_end, seed=run_seed(7, 13))
    checks = {
        "single run: same seed gives an identical CSV": single(123) == single(123),
        "single run: different seeds give different CSVs": single(123) != single(124),
        "ensemble: same seed gives an identical CSV": ens(123) == ens(123),
        "ensemble: different seeds give different CSVs": ens(123) != ens(124),
        "ensemble: run 13 can be repeated on its own": trajectory_csv(alone) == trajectory_csv(r_ens.runs[13]),
    }
    return V3Result(checks=checks, passed=all(checks.values()))
