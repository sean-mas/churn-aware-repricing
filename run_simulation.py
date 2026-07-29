"""Experiment runner: Monte Carlo policy comparison and sensitivity analysis.

Defaults come from config.yaml; every one of them can be overridden by a flag.
Run with --help for the full list.
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm

from config import Config, load_config
from model import RepricingModel

DATA_DIR = "outputs/data"
FIGURE_DIR = "outputs/figures"

ALL_POLICIES = ["baseline", "hard", "phased"]


def ensure_output_dirs():
    """Creates the output directories. Safe to call on a fresh clone."""
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(FIGURE_DIR, exist_ok=True)


def run_single_simulation(cfg: Config, policy: str, seed: int):
    """Runs one replication and returns its time series and final agent state."""
    model = RepricingModel(
        policy=policy,
        phasing_gamma=cfg.phased_gamma,
        underpricing_threshold_bps=cfg.underpricing_threshold_bps,
        churn_alpha=cfg.churn_alpha,
        churn_beta=cfg.churn_beta,
        seed=seed,
        months=cfg.months,
        num_rms=cfg.num_rms,
        customers_per_rm=cfg.customers_per_rm,
        repricing_capacity_per_month=cfg.repricing_capacity_per_month,
    )
    for _ in range(cfg.months):
        model.step()

    model_df = model.datacollector.get_model_vars_dataframe()

    agent_df = model.datacollector.get_agent_vars_dataframe()
    last_step = agent_df.index.get_level_values("Step").max()
    final_agents = agent_df.xs(last_step, level="Step")

    return model_df, final_agents


def evaluate_churn(
    cfg: Config, alpha: float, n_runs: int, seed_base: int, policy="hard"
):
    """Mean cumulative churn rate across `n_runs` replications for one alpha."""
    cfg = cfg.with_overrides(churn_alpha=alpha)
    rates = []
    for i in range(n_runs):
        model_df, _ = run_single_simulation(cfg, policy, seed=seed_base + i)
        rates.append(model_df["Cumulative Churn"].iloc[-1] / cfg.num_customers)
    return float(np.mean(rates))


def calibrate_alpha(cfg: Config, target_min=0.01, target_max=0.03, max_iter=20):
    """Binary-searches the logit intercept onto a realistic churn band.

    Churn rises monotonically with alpha, so a plain bisection converges.
    """
    print("Starting binary search calibration for alpha...")
    low, high = -8.0, -1.0
    mid = (low + high) / 2.0

    for i in range(max_iter):
        mid = (low + high) / 2.0
        churn = evaluate_churn(cfg, mid, n_runs=10, seed_base=1000)
        print(f"Iter {i}: alpha={mid:.4f}, mean_churn={churn:.4%}")

        if target_min <= churn <= target_max:
            print(f"Calibration successful: alpha={mid:.4f} gives churn={churn:.4%}")
            return mid

        if churn < target_min:
            low = mid
        else:
            high = mid

    print(f"Calibration hit max iterations. Using alpha={mid:.4f}")
    return mid


def run_oat_sweep(cfg: Config, runs_per_point=20):
    """One-at-a-time sensitivity sweep over the phasing factor and churn intercept.

    Each policy run is paired with a baseline run on the same seed so the uplift
    is measured against an identical client book.
    """
    print("Running OAT Sensitivity Analysis...")
    gammas = [0.5, 0.7, 1.0]
    alphas = [cfg.churn_alpha - 0.5, cfg.churn_alpha, cfg.churn_alpha + 0.5]

    results = []

    def sweep(param_varied, variants, seed_base):
        for value in variants:
            print(f"  Sweeping {param_varied}={value}...")
            point_cfg = cfg.with_overrides(
                **{"phased_gamma" if param_varied == "gamma" else "churn_alpha": value}
            )
            churns, uplifts = [], []
            for i in range(runs_per_point):
                seed = seed_base + i
                base_df, _ = run_single_simulation(point_cfg, "baseline", seed)
                test_df, _ = run_single_simulation(point_cfg, "phased", seed)

                base_rev = base_df["Total Monthly Revenue"].sum()
                test_rev = test_df["Total Monthly Revenue"].sum()

                churns.append(
                    test_df["Cumulative Churn"].iloc[-1] / point_cfg.num_customers
                )
                uplifts.append(
                    (test_rev - base_rev) / base_rev if base_rev > 0 else 0.0
                )

            results.append(
                {
                    "param_varied": param_varied,
                    "gamma": point_cfg.phased_gamma,
                    "alpha": point_cfg.churn_alpha,
                    "mean_churn": np.mean(churns),
                    "mean_uplift": np.mean(uplifts),
                }
            )

    sweep("gamma", gammas, seed_base=2000)
    sweep("alpha", alphas, seed_base=3000)

    ensure_output_dirs()
    df = pd.DataFrame(results)
    df.to_csv(f"{DATA_DIR}/oat_results.csv", index=False)
    print(f"OAT results saved to {DATA_DIR}/oat_results.csv")


def run_experiment(cfg: Config, policies):
    """Runs `cfg.runs` replications of each policy and writes the results."""
    print(f"Running experiment: policies={', '.join(policies)}, runs={cfg.runs}")

    all_time_series = []
    all_final = []

    for policy in policies:
        print(f"Simulating {policy}...")
        for i in tqdm(range(cfg.runs)):
            model_df, _ = run_single_simulation(cfg, policy, seed=cfg.seed + i)

            model_df["policy"] = policy
            model_df["run"] = i
            model_df["step"] = model_df.index
            all_time_series.append(model_df)

            all_final.append(
                {
                    "policy": policy,
                    "run": i,
                    "total_churn": model_df["Cumulative Churn"].iloc[-1],
                    "total_6m_revenue": model_df["Total Monthly Revenue"].sum(),
                }
            )

    ensure_output_dirs()

    ts_df = pd.concat(all_time_series)
    ts_df.to_csv(f"{DATA_DIR}/timeseries.csv", index=False)

    final_df = pd.DataFrame(all_final)
    final_df.to_csv(f"{DATA_DIR}/final_results.csv", index=False)

    plt.figure(figsize=(10, 6))
    sns.lineplot(data=ts_df, x="step", y="Cumulative Churn", hue="policy")
    plt.title("Cumulative Churn over Time")
    plt.savefig(f"{FIGURE_DIR}/churn_over_time.png")
    plt.close()

    print(f"Simulation complete. Results written to {DATA_DIR}/.")
    print("Run 'uv run visualize_results.py' to regenerate the analysis figures.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Repricing simulation runner. Defaults come from config.yaml."
    )
    parser.add_argument(
        "--policy",
        choices=[*ALL_POLICIES, "all"],
        default="all",
        help="Policy to simulate. 'all' runs every arm so the comparison plots "
        "have a baseline to measure uplift against (default).",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        help="Share of the fee gap the phased policy closes per event.",
    )
    parser.add_argument(
        "--alpha", type=float, help="Logit intercept of the churn model."
    )
    parser.add_argument("--runs", type=int, help="Monte Carlo replications per policy.")
    parser.add_argument("--months", type=int, help="Length of the campaign in months.")
    parser.add_argument("--seed", type=int, help="Base seed; run i uses seed + i.")
    parser.add_argument(
        "--calibrate-alpha",
        action="store_true",
        help="Binary-search the churn intercept onto a 1-3%% band first, then "
        "use the calibrated value for the experiment.",
    )
    parser.add_argument(
        "--oat-sweep",
        action="store_true",
        help="Also run the one-at-a-time sensitivity analysis.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    cfg = load_config().with_overrides(
        phased_gamma=args.gamma,
        churn_alpha=args.alpha,
        runs=args.runs,
        months=args.months,
        seed=args.seed,
    )

    if args.calibrate_alpha:
        cfg = cfg.with_overrides(churn_alpha=calibrate_alpha(cfg))

    if args.oat_sweep:
        run_oat_sweep(cfg)

    policies = ALL_POLICIES if args.policy == "all" else [args.policy]
    run_experiment(cfg, policies)


if __name__ == "__main__":
    main()
