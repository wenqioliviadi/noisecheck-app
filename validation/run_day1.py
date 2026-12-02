"""Run V1 and V3 and save the figures and a results summary for the report.

    python validation/run_day1.py
"""

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from noisecheck import ensemble, load, simulate                     # noqa: E402
from noisecheck.validation import run_v1, run_v3                    # noqa: E402

OUT = ROOT / "validation" / "results"
OUT.mkdir(parents=True, exist_ok=True)


def v1():
    t0 = time.time()
    res = run_v1()
    print(f"V1 ({time.time() - t0:.1f} s): {'PASS' if res.passed else 'FAIL'}")
    for r in res.seeds:
        print(f"  seed {r.seed}: mean {r.mean:7.3f}  var {r.variance:7.3f}  var/mean {r.fano:.3f}  "
              f"chi2 p {r.chi2_p:.3f}  {'pass' if r.passed else 'FAIL'}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    first = res.seeds[0]
    lo, hi = int(first.finals.min()) - 2, int(first.finals.max()) + 3
    ax.hist(first.finals, bins=np.arange(lo, hi) - 0.5, color="#9db9e8", edgecolor="#2a6fdb",
            label=f"NoiseCheck, {res.n_runs} runs (seed {first.seed})")
    ks = np.arange(lo, hi)
    ax.plot(ks, res.n_runs * stats.poisson.pmf(ks, res.expected_mean), "o-", color="#e4572e",
            ms=3, lw=1.2, label="Poisson, mean 100 (exact)")
    ax.set_xlabel(f"A at t = {res.t_end:g}")
    ax.set_ylabel("Number of runs")
    ax.set_title("V1: final A in the birth–death model")
    ax.legend(frameon=False)

    ax = axes[1]
    xs = [r.seed for r in res.seeds]
    ax.axhspan(0.865, 1.135, color="#29a36a", alpha=0.15, label="pass band (±3 SE)")
    ax.axhline(1, color="#29a36a", lw=1)
    ax.plot(xs, [r.fano for r in res.seeds], "o", color="#2a6fdb", ms=7, label="variance / mean")
    ax.set_xticks(xs); ax.set_xlabel("Seed"); ax.set_ylim(0.8, 1.2)
    ax.set_title(f"Variance/mean per seed: {sum(r.passed for r in res.seeds)}/5 pass")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "v1_poisson.png", dpi=150)
    plt.close(fig)
    return {
        "passed": res.passed, "criteria": res.criteria, "n_runs": res.n_runs, "t_end": res.t_end,
        "seeds": [{"seed": r.seed, "mean": r.mean, "variance": r.variance, "var_over_mean": r.fano,
                   "chi2_p": r.chi2_p, "passed": r.passed} for r in res.seeds],
    }


def v3():
    res = run_v3()
    print(f"V3: {'PASS' if res.passed else 'FAIL'}")
    for k, v in res.checks.items():
        print(f"  {'pass' if v else 'FAIL'}  {k}")

    model = load((ROOT / "examples" / "birth_death.txt").read_text())
    fig, ax = plt.subplots(figsize=(8, 4))
    for seed, style, color, label in [(123, "-", "#2a6fdb", "seed 123, run 1"),
                                      (123, "--", "#e4572e", "seed 123, run 2 (identical)"),
                                      (124, "-", "#29a36a", "seed 124")]:
        tr = simulate(model, 30, seed=seed)
        ax.step(np.append(tr.times, 30), np.append(tr.column("A"), tr.column("A")[-1]),
                where="post", ls=style, color=color, lw=1.3, label=label)
    ax.set_xlabel("Time"); ax.set_ylabel("A"); ax.set_title("V3: same seed → same run")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "v3_seeds.png", dpi=150)
    plt.close(fig)
    return {"passed": res.passed, "checks": res.checks}


def demo_figures():
    """Single-run step plot and ensemble band for the assignment's example model."""
    model = load((ROOT / "examples" / "assignment_example.txt").read_text())
    tr = simulate(model, 100, seed=1)
    fig, ax = plt.subplots(figsize=(8, 4))
    for s, c in zip(["A", "B", "C", "D"], ["#2a6fdb", "#e4572e", "#29a36a", "#a352cc"]):
        ax.step(np.append(tr.times, 100), np.append(tr.column(s), tr.column(s)[-1]),
                where="post", color=c, lw=1, label=s)
    ax.set_xlabel("Time"); ax.set_ylabel("Molecule count")
    ax.set_title("One run of the assignment's example model (seed 1)")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "example_single_run.png", dpi=150); plt.close(fig)

    res = ensemble(model, 100, 500, 1.0, seed=1, keep_runs=10)
    fig, ax = plt.subplots(figsize=(8, 4))
    for s, c in zip(["A", "B", "C", "D"], ["#2a6fdb", "#e4572e", "#29a36a", "#a352cc"]):
        for tr in res.runs[:5]:
            ax.step(np.append(tr.times, 100), np.append(tr.column(s), tr.column(s)[-1]),
                    where="post", color=c, lw=0.5, alpha=0.3)
        m, sd = res.mean_of(s), res.sd_of(s)
        ax.fill_between(res.grid, m - sd, m + sd, color=c, alpha=0.2, lw=0)
        ax.plot(res.grid, m, color=c, lw=2, label=f"{s} mean ± 1 SD")
    ax.set_xlabel("Time"); ax.set_ylabel("Molecule count")
    ax.set_title("Ensemble of 500 runs, with 5 individual runs overlaid")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout(); fig.savefig(OUT / "example_ensemble.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    summary = {"V1": v1(), "V3": v3()}
    demo_figures()
    (OUT / "day1_results.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(f"Figures and results written to {OUT}")
