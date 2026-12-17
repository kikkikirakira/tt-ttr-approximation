"""Run a reproducible finite-grid comparison of TT-TTR, exact, and Monte Carlo."""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .approximation import (
    TTTTR, histogram_from_value_tt_by_enumeration, exact_histogram_small,
    make_named_nonlinear_function, default_bins_for_named_nonlinear,
    monte_carlo_samples,
)

KINDS = ("sinc_sum", "min", "pairwise", "local_peak", "mixed_nonlinear",
         "arrival_time", "min_two_functions", "dice_sum")


def run(kind="sinc_sum", d=4, n=7, rank=20, sweeps=4, seed=10,
        max_states=1_000_000, samples=10_000, eps=1e-10, output="outputs"):
    """Compare on independent uniform grids. Save raw bin masses and metrics."""
    if min(d, n, rank, sweeps, max_states, samples) < 1 or eps <= 0:
        raise ValueError("dimensions, rank, sweeps, state limit, samples and eps must be positive")
    if kind == "arrival_time" and d < 4:
        raise ValueError("arrival_time requires d >= 4")
    if kind == "dice_sum":
        n = 6
        support = np.arange(1, 7, dtype=float)
        bins = np.arange(d - 0.5, 6 * d + 1.5)
        func = lambda X: np.sum(X, axis=-1)
    else:
        support = np.linspace(-1, 1, n)
        func, _ = make_named_nonlinear_function(kind)
        bins = default_bins_for_named_nonlinear(kind, d=d)
    total = n ** d
    if total > max_states:
        raise ValueError(f"{total:,} states exceeds --max-states={max_states:,}; "
                         "use a smaller grid or deliberately raise the limit")
    values = [support.copy() for _ in range(d)]
    masses = [np.full(n, 1/n) for _ in range(d)]
    dist = TTTTR(values, masses)

    t0 = time.perf_counter()
    tt, info = dist.value_tt(func, eps=eps, max_rank=rank, sweeps=sweeps,
                            seed=seed, init_rank=5, verbose=False)
    cross_seconds = time.perf_counter() - t0
    p_tt, collect = histogram_from_value_tt_by_enumeration(
        tt, dist.mass_tt, bins, max_states=max_states, normalize=False)
    t0 = time.perf_counter()
    p_gt, mean_gt, std_gt, _ = exact_histogram_small(
        values, masses, func, bins, max_states=max_states, normalize=False)
    gt_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    mc = monte_carlo_samples(values, masses, func, num_samples=samples, seed=seed + 1)
    p_mc = np.histogram(mc, bins=bins)[0] / samples
    mc_seconds = time.perf_counter() - t0

    # Second moment of the approximated value tensor, without enumerating it.
    env = np.ones((1, 1))
    for g, p in zip(tt.cores, masses):
        env = np.einsum("ab,air,bis,i->rs", env, g, g, p, optimize=True)
    mean_tt = dist.expectation_from_value_tt(tt)
    std_tt = math.sqrt(max(float(env[0, 0]) - mean_tt ** 2, 0.0))
    value_entries = sum(g.size for g in tt.cores)
    mass_entries = sum(g.size for g in dist.mass_tt.cores)

    def errors(p):
        return {"histogram_l1": float(np.abs(p - p_gt).sum()),
                "histogram_linf": float(np.abs(p - p_gt).max()),
                "in_bin_probability": float(p.sum())}

    metrics = {
        "kind": kind, "dimension": d, "support_points_per_dimension": n,
        "states": total, "seed": seed, "max_rank": rank, "sweeps": sweeps,
        "eps": eps, "mc_samples": samples, "tt_ranks": list(tt.ranks),
        "unique_cross_evaluations": info["num_evals"],
        "stored_value_tt_entries": value_entries,
        "stored_mass_tt_entries": mass_entries,
        "dense_value_and_mass_entries": 2 * total,
        "dense_to_tt_entry_ratio": (2 * total) / (value_entries + mass_entries),
        "tt": {**errors(p_tt), "mean": mean_tt, "std": std_tt,
               "cross_seconds": cross_seconds, "collection_seconds": collect["time_sec"]},
        "exact": {"mean": mean_gt, "std": std_gt,
                  "in_bin_probability": float(p_gt.sum()), "seconds": gt_seconds},
        "mc": {**errors(p_mc), "mean": float(mc.mean()), "std": float(mc.std()),
               "seconds": mc_seconds},
    }

    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{kind}_d{d}_n{n}"
    (out / f"{stem}.json").write_text(json.dumps(metrics, indent=2) + "\n")
    with (out / f"{stem}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["bin_left", "bin_right", "tt_ttr", "exact", "monte_carlo"])
        writer.writerows(zip(bins[:-1], bins[1:], p_tt, p_gt, p_mc))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
    for ax, probs, label, color in zip(axes, (p_tt, p_mc), ("TT-TTR", f"Monte Carlo ({samples:,})"), ("#2563eb", "#c2410c")):
        ax.bar(bins[:-1], p_gt, width=np.diff(bins), align="edge", alpha=.32,
               color="#64748b", label="Exact enumeration")
        ax.stairs(probs, bins, color=color, linewidth=1.8, label=label)
        ax.set_title(label)
        ax.set_xlabel("Output value")
        ax.grid(axis="y", alpha=.2)
        ax.legend()
    axes[0].set_ylabel("Probability mass")
    fig.suptitle(f"{kind.replace('_', ' ')} · d={d}, n={n}")
    fig.savefig(out / f"{stem}.png", dpi=150)
    plt.close(fig)
    print(json.dumps(metrics, indent=2))
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", choices=KINDS, default="sinc_sum")
    p.add_argument("--d", type=int, default=4, help="Number of inputs")
    p.add_argument("--n", type=int, default=7, help="Support size (fixed at 6 for dice_sum)")
    p.add_argument("--rank", type=int, default=20, help="Maximum TT rank")
    p.add_argument("--sweeps", type=int, default=4)
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--max-states", type=int, default=1_000_000)
    p.add_argument("--samples", type=int, default=10_000)
    p.add_argument("--eps", type=float, default=1e-10)
    p.add_argument("--output", default="outputs")
    run(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
