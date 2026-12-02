"""Write results to CSV files."""

from __future__ import annotations

import csv
import io

from .ensemble import EnsembleResult
from .gillespie import Trajectory


def _fmt(t: float) -> str:
    # repr gives the shortest text that reads back as exactly the same number,
    # so two identical runs give byte-identical files.
    return repr(float(t))


def trajectory_csv(traj: Trajectory) -> str:
    """One row per firing (plus the start row): time, A, B, ..."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["time"] + traj.species)
    for t, row in zip(traj.times, traj.counts):
        w.writerow([_fmt(t)] + [int(v) for v in row])
    return buf.getvalue()


def ensemble_csv(res: EnsembleResult) -> str:
    """One row per grid time: time, A_mean, A_sd, B_mean, B_sd, ..."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    header = ["time"]
    for s in res.species:
        header += [f"{s}_mean", f"{s}_sd"]
    w.writerow(header)
    for j, t in enumerate(res.grid):
        row = [_fmt(t)]
        for i in range(len(res.species)):
            row += [_fmt(res.mean[j, i]), _fmt(res.sd[j, i])]
        w.writerow(row)
    return buf.getvalue()


def write_text(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)
