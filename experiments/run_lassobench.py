#!/usr/bin/env python3
"""Benchmark super_gpr::BayesianOptimizer on LassoBench with BO effectiveness metrics."""

import argparse
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import spearmanr

import LassoBench


DEFAULT_RUNNER = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "build",
    "release",
    "bin",
    "bo_stdio_runner",
)

STRATEGIES: Dict[str, List[str]] = {
    "LogEI+2Stage": ["--acq", "logei", "--incumbent", "mean", "--turbo", "0", "--weak-prior", "1"],
    "LogEI+TuRBO": ["--acq", "logei", "--incumbent", "mean", "--turbo", "1", "--weak-prior", "1"],
    "LogEI+NoPrior": ["--acq", "logei", "--incumbent", "mean", "--turbo", "0", "--weak-prior", "0"],
    "LogEI+TuRBO+NoP": ["--acq", "logei", "--incumbent", "mean", "--turbo", "1", "--weak-prior", "0"],
    "LegacyEI": ["--acq", "ei", "--incumbent", "obs", "--turbo", "0", "--weak-prior", "0"],
    "LCB-Sched": ["--acq", "lcb", "--incumbent", "mean", "--turbo", "0", "--weak-prior", "1"],
}


def make_benchmark(name: str, seed: int):
    if name == "diabetes":
        return LassoBench.RealBenchmark(pick_data="diabetes", seed=seed)
    if name == "breast_cancer":
        return LassoBench.RealBenchmark(pick_data="breast_cancer", seed=seed)
    if name == "dna":
        return LassoBench.RealBenchmark(pick_data="dna", seed=seed)
    if name == "synt_simple":
        return LassoBench.SyntheticBenchmark(pick_bench="synt_simple", noise=False, seed=seed)
    if name == "synt_simple_noisy":
        return LassoBench.SyntheticBenchmark(pick_bench="synt_simple", noise=True, seed=seed)
    if name == "synt_medium":
        return LassoBench.SyntheticBenchmark(pick_bench="synt_medium", noise=False, seed=seed)
    if name == "synt_high":
        return LassoBench.SyntheticBenchmark(pick_bench="synt_high", noise=False, seed=seed)
    raise ValueError(f"Unknown problem: {name}")


def run_1d_grid(bench, n_alphas: int = 100) -> Tuple[float, float, float]:
    t0 = time.perf_counter()
    d = bench.n_features
    best_y = float("inf")
    best_x = np.zeros(d)
    for val in np.linspace(-1.0, 1.0, n_alphas):
        x = np.full(d, val, dtype=float)
        y = float(bench.evaluate(x))
        if np.isfinite(y) and y < best_y:
            best_y = y
            best_x = x
    mspe = float(bench.test(best_x)["mspe"])
    return best_y, mspe, (time.perf_counter() - t0) * 1000.0


def run_random(bench, budget: int, init_n: int, seed: int) -> Dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    d = bench.n_features
    best_y = float("inf")
    best_x = np.zeros(d)
    init_ys: List[float] = []
    trace: List[float] = []
    bo_steps = 0
    beat_med = 0
    imps = 0
    init_med = 0.0
    for t in range(budget):
        x = rng.uniform(-1.0, 1.0, size=d)
        y = float(bench.evaluate(x))
        trace.append(y)
        if t < init_n:
            init_ys.append(y)
            if t + 1 == init_n:
                init_med = float(np.median(init_ys))
        else:
            bo_steps += 1
            if np.isfinite(y) and y < init_med:
                beat_med += 1
            if np.isfinite(y) and y < best_y:
                imps += 1
        if np.isfinite(y) and y < best_y:
            best_y = y
            best_x = x
    mspe = float(bench.test(best_x)["mspe"])
    return {
        "best_y": best_y,
        "mspe": mspe,
        "total_ms": (time.perf_counter() - t0) * 1000.0,
        "bo_ms": 0.0,
        "bo_steps": bo_steps,
        "beat_med": beat_med,
        "imps": imps,
        "pred_down": 0,
        "pred_hits": 0,
        "cov_total": 0,
        "cov_hits": 0,
        "rho": float("nan"),
        "trace": trace,
    }


def run_bo_stdio(
    runner: str,
    bench,
    strategy_args: List[str],
    budget: int,
    seed: int,
    gp_budget_ms: float,
    acq_budget_ms: float,
    raw_samples: int,
    restarts: int,
    initial: int,
    refit_every: int,
) -> Dict:
    d = bench.n_features
    cmd = [
        runner,
        "--dims",
        str(d),
        "--lower",
        "-1.0",
        "--upper",
        "1.0",
        "--initial",
        str(initial),
        "--raw-samples",
        str(raw_samples),
        "--restarts",
        str(restarts),
        "--refit-every",
        str(refit_every),
        "--gp-budget-ms",
        str(gp_budget_ms),
        "--acq-budget-ms",
        str(acq_budget_ms),
        "--seed",
        str(seed),
    ] + strategy_args

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None

    t0 = time.perf_counter()
    eval_ms = 0.0
    best_y = float("inf")
    best_x = np.zeros(d)
    init_ys: List[float] = []
    trace: List[float] = []
    pred_mus: List[float] = []
    realized_ys: List[float] = []
    bo_steps = 0
    beat_med = 0
    imps = 0
    pred_down = 0
    pred_hits = 0
    cov_total = 0
    cov_hits = 0
    init_med = 0.0

    try:
        for t in range(budget):
            proc.stdin.write("SUGGEST_META\n")
            proc.stdin.flush()
            header = proc.stdout.readline().strip()
            if not header.startswith("OK"):
                stderr_tail = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"SUGGEST_META failed: {header!r} {stderr_tail}")
            parts = header.split()
            rows, cols = int(parts[1]), int(parts[2])
            has_pred = int(parts[3]) == 1
            pred_mu = float(parts[4])
            pred_std = float(parts[5])
            best_mu = float(parts[6])
            if rows != 1 or cols != d:
                raise RuntimeError(f"Unexpected shape: {rows}x{cols} vs 1x{d}")
            vals = [float(v) for v in proc.stdout.readline().strip().split()]
            x = np.asarray(vals, dtype=float)

            te = time.perf_counter()
            y = float(bench.evaluate(x))
            eval_ms += (time.perf_counter() - te) * 1000.0
            trace.append(y)

            if t < initial:
                init_ys.append(y)
                if t + 1 == initial:
                    init_med = float(np.median(init_ys))
            else:
                bo_steps += 1
                if np.isfinite(y) and y < init_med:
                    beat_med += 1
                if np.isfinite(y) and y < best_y:
                    imps += 1
                if has_pred and np.isfinite(y):
                    pred_mus.append(pred_mu)
                    realized_ys.append(y)
                    if pred_std >= 0.0 and np.isfinite(pred_std):
                        cov_total += 1
                        if abs(y - pred_mu) <= 1.96 * pred_std:
                            cov_hits += 1
                    if pred_mu < best_mu:
                        pred_down += 1
                        if y < best_y:
                            pred_hits += 1

            if np.isfinite(y):
                if y < best_y:
                    best_y = y
                    best_x = x.copy()
                coords = " ".join(f"{v:.17g}" for v in x)
                proc.stdin.write(f"TELL {y:.17g} {coords}\n")
            else:
                coords = " ".join(f"{v:.17g}" for v in x)
                proc.stdin.write(f"FAIL {coords}\n")
            proc.stdin.flush()
            ack = proc.stdout.readline().strip()
            if ack != "OK":
                raise RuntimeError(f"TELL/FAIL failed: {ack!r}")

        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()

    total_ms = (time.perf_counter() - t0) * 1000.0
    mspe = float(bench.test(best_x)["mspe"])
    rho = float("nan")
    if len(pred_mus) >= 3:
        r = spearmanr(pred_mus, realized_ys).statistic
        if np.isfinite(r):
            rho = float(r)
    return {
        "best_y": best_y,
        "mspe": mspe,
        "total_ms": total_ms,
        "bo_ms": total_ms - eval_ms,
        "bo_steps": bo_steps,
        "beat_med": beat_med,
        "imps": imps,
        "pred_down": pred_down,
        "pred_hits": pred_hits,
        "cov_total": cov_total,
        "cov_hits": cov_hits,
        "rho": rho,
        "trace": trace,
    }


def format_speedup(runs: List[Dict], rand_bests: List[float], budget: int) -> str:
    wins = 0
    sum_spd = 0.0
    for r, rb in zip(runs, rand_bests):
        match_t: Optional[int] = None
        for idx, y in enumerate(r["trace"]):
            if np.isfinite(y) and y <= rb:
                match_t = idx + 1
                break
        if match_t is not None:
            wins += 1
            sum_spd += float(budget) / float(match_t)
    if wins == 0:
        return f"<1x(0/{len(runs)})"
    return f"{sum_spd / len(runs):.1f}x({wins}/{len(runs)})"


def print_row(name: str, runs: List[Dict], rand_bests: List[float], budget: int, show_pred: bool):
    vals = [r["best_y"] for r in runs]
    bo_steps = sum(r["bo_steps"] for r in runs)
    beat_pct = 100.0 * sum(r["beat_med"] for r in runs) / bo_steps if bo_steps > 0 else 0.0
    iir_pct = 100.0 * sum(r["imps"] for r in runs) / bo_steps if bo_steps > 0 else 0.0
    pd = sum(r["pred_down"] for r in runs)
    ph = sum(r["pred_hits"] for r in runs)
    hit_str = f"{100.0 * ph / pd:.0f}%({ph}/{pd})" if show_pred and pd > 0 else "-"
    ct = sum(r["cov_total"] for r in runs)
    ch = sum(r["cov_hits"] for r in runs)
    cov_str = f"{100.0 * ch / ct:.0f}%" if show_pred and ct > 0 else "-"
    rhos = [r["rho"] for r in runs if np.isfinite(r["rho"])]
    rho_str = f"{np.mean(rhos):.2f}" if show_pred and rhos else "-"
    spd_str = format_speedup(runs, rand_bests, budget) if show_pred else "1.0x"
    bo_s = float(np.mean([r["bo_ms"] for r in runs])) / 1000.0
    print(
        f"  {name:<15} {np.median(vals):10.5f} {beat_pct:7.1f}% {iir_pct:6.1f}% "
        f"{hit_str:>12} {cov_str:>6} {rho_str:>6} {spd_str:>12} {bo_s:7.2f}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", default=DEFAULT_RUNNER)
    parser.add_argument(
        "--problems",
        nargs="+",
        default=["diabetes", "breast_cancer", "synt_simple", "synt_simple_noisy", "synt_medium"],
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["LogEI+2Stage", "LogEI+TuRBO", "LogEI+NoPrior", "LCB-Sched"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--budget", type=int, default=50)
    parser.add_argument("--initial", type=int, default=10)
    parser.add_argument("--raw-samples", type=int, default=512)
    parser.add_argument("--restarts", type=int, default=8)
    parser.add_argument("--refit-every", type=int, default=1)
    parser.add_argument("--gp-budget-ms", type=float, default=250.0)
    parser.add_argument("--acq-budget-ms", type=float, default=0.0)
    parser.add_argument("--grid-alphas", type=int, default=100)
    args = parser.parse_args()

    if not os.path.exists(args.runner):
        sys.exit(f"Runner binary not found: {args.runner}")

    for prob in args.problems:
        benches = [make_benchmark(prob, seed=s) for s in args.seeds]
        d = benches[0].n_features
        print(
            f"\n=== LassoBench: {prob} (d={d}, budget={args.budget}, init={args.initial}, "
            f"seeds={args.seeds}) ===",
            flush=True,
        )
        print(
            f"  {'Strategy':<15} {'med_cv':>10} {'BeatMed':>8} {'IIR':>7} "
            f"{'PredHit':>12} {'Cov95':>6} {'rho':>6} {'Speedup':>12} {'bo_s':>7}",
            flush=True,
        )

        g_vals = [run_1d_grid(b, n_alphas=args.grid_alphas)[0] for b in benches]
        print(f"  {'1D-Grid-' + str(args.grid_alphas):<15} {np.median(g_vals):10.5f}", flush=True)

        rand_runs = [run_random(b, args.budget, args.initial, 1000 + s) for b, s in zip(benches, args.seeds)]
        rand_bests = [r["best_y"] for r in rand_runs]
        print_row("Random", rand_runs, rand_bests, args.budget, False)

        for strat in args.strategies:
            runs = [
                run_bo_stdio(
                    args.runner,
                    b,
                    STRATEGIES[strat],
                    budget=args.budget,
                    seed=s,
                    gp_budget_ms=args.gp_budget_ms,
                    acq_budget_ms=args.acq_budget_ms,
                    raw_samples=args.raw_samples,
                    restarts=args.restarts,
                    initial=args.initial,
                    refit_every=args.refit_every,
                )
                for b, s in zip(benches, args.seeds)
            ]
            print_row(strat, runs, rand_bests, args.budget, True)


if __name__ == "__main__":
    main()
