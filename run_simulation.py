import argparse
import os

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from model import RepricingModel

NUM_CUSTOMERS = 3000.0  # Default number of customers in the model

DATA_DIR = "outputs/data"
FIGURE_DIR = "outputs/figures"


def ensure_output_dirs():
    """Creates the output directories. Safe to call on a fresh clone."""
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(FIGURE_DIR, exist_ok=True)

def run_single_simulation(policy, gamma, alpha, seed, months=6):
    model = RepricingModel(
        policy=policy,
        phasing_gamma=gamma,
        churn_alpha=alpha,
        seed=seed,
        months=months
    )
    for _ in range(months):
        model.step()
    
    # Collect final datacollector state (metrics history)
    model_df = model.datacollector.get_model_vars_dataframe()
    
    # Collect final agent state
    agent_df = model.datacollector.get_agent_vars_dataframe()
    # We want only the last step state for "Difference" or final status
    # But Mesa agent df has multi-index (Step, AgentID).
    # Get last step
    last_step = agent_df.index.get_level_values('Step').max()
    final_agents = agent_df.xs(last_step, level='Step')
    
    return model_df, final_agents

def evaluate_churn(alpha, n_runs, seed_base, policy="hard", gamma=0.7):
    """
    Evaluates mean cumulative churn rate for a given alpha.
    """
    total_churn_rates = []
    for i in range(n_runs):
        model_df, _ = run_single_simulation(
            policy=policy,
            gamma=gamma,
            alpha=alpha,
            seed=seed_base + i
        )
        final_churn_count = model_df["Cumulative Churn"].iloc[-1]
        churn_rate = final_churn_count / NUM_CUSTOMERS
        total_churn_rates.append(churn_rate)
    
    return np.mean(total_churn_rates)

def calibrate_alpha(target_min=0.01, target_max=0.03, max_iter=20):
    print("Starting binary search calibration for alpha...")
    low = -8.0
    high = -1.0
    
    for i in range(max_iter):
        mid = (low + high) / 2.0
        churn = evaluate_churn(mid, n_runs=10, seed_base=1000)
        print(f"Iter {i}: alpha={mid:.4f}, mean_churn={churn:.4%}")
        
        if target_min <= churn <= target_max:
            print(f"Calibration successful! Found alpha={mid:.4f} with churn={churn:.4%}")
            return mid
        
        if churn < target_min:
            # Churn too low, need to increase probability -> increase exponent -> decrease negative alpha magnitude?
            # p ~ 1/(1+exp(-(alpha + ...))). If alpha increases (less negative), p increases.
            low = mid
        else:
            high = mid
            
    print(f"Calibration finished (max iter). Using alpha={mid:.4f}")
    return mid

def run_oat_sweep(base_alpha, base_gamma=0.7):
    print("Running OAT Sensitivity Analysis...")
    gammas = [0.5, 0.7, 1.0]
    alphas = [base_alpha - 0.5, base_alpha, base_alpha + 0.5]
    
    results = []
    
    # Sweep Gamma (fixed Alpha)
    for g in gammas:
        print(f"  Sweeping Gamma={g}...")
        churns = []
        uplifts = []
        for i in range(20): # 20 runs per point
            # Run baseline for uplift comparison
            base_df, _ = run_single_simulation("baseline", 0.0, base_alpha, seed=2000+i)
            # Run test
            test_df, _ = run_single_simulation("phased", g, base_alpha, seed=2000+i)
            
            base_rev = base_df["Total Monthly Revenue"].sum()
            test_rev = test_df["Total Monthly Revenue"].sum()
            
            churns.append(test_df["Cumulative Churn"].iloc[-1] / NUM_CUSTOMERS)
            uplifts.append((test_rev - base_rev) / base_rev if base_rev > 0 else 0)
            
        results.append({
            "param_varied": "gamma",
            "gamma": g,
            "alpha": base_alpha,
            "mean_churn": np.mean(churns),
            "mean_uplift": np.mean(uplifts)
        })

    # Sweep Alpha (fixed Gamma)
    for a in alphas:
        print(f"  Sweeping Alpha={a}...")
        churns = []
        uplifts = []
        for i in range(20):
            base_df, _ = run_single_simulation("baseline", 0.0, a, seed=3000+i)
            test_df, _ = run_single_simulation("phased", base_gamma, a, seed=3000+i)
            
            base_rev = base_df["Total Monthly Revenue"].sum()
            test_rev = test_df["Total Monthly Revenue"].sum()
            
            churns.append(test_df["Cumulative Churn"].iloc[-1] / NUM_CUSTOMERS)
            uplifts.append((test_rev - base_rev) / base_rev if base_rev > 0 else 0)
            
        results.append({
            "param_varied": "alpha",
            "gamma": base_gamma,
            "alpha": a,
            "mean_churn": np.mean(churns),
            "mean_uplift": np.mean(uplifts)
        })
        
    ensure_output_dirs()
    df = pd.DataFrame(results)
    df.to_csv(f"{DATA_DIR}/oat_results.csv", index=False)
    print(f"OAT results saved to {DATA_DIR}/oat_results.csv")

def main():
    parser = argparse.ArgumentParser(description="Repricing Simulation Runner")
    parser.add_argument(
        "--policy",
        choices=["baseline", "hard", "phased", "all"],
        default="all",
        help="Policy to simulate. 'all' runs baseline, hard and phased so the "
        "comparison plots have every arm (default).",
    )
    parser.add_argument("--gamma", type=float, default=0.7)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibrate-alpha", action="store_true")
    parser.add_argument("--oat-sweep", action="store_true")
    
    args = parser.parse_args()
    
    # 1. Calibration (optional)
    alpha = -4.0 # Default
    if args.calibrate_alpha:
        alpha = calibrate_alpha()
        
    # 2. OAT Sweep (optional)
    if args.oat_sweep:
        run_oat_sweep(alpha, args.gamma)
    
    # 3. Standard Experiment Run
    print(f"Running Standard Experiment: Policy={args.policy}, Runs={args.runs}")
    
    all_time_series = []
    all_final = []

    policies_to_run = (
        ["baseline", "hard", "phased"] if args.policy == "all" else [args.policy]
    )

    for pol in policies_to_run:
        print(f"Simulating {pol}...")
        for i in tqdm(range(args.runs)):
            seed = args.seed + i
            # Use gamma only if phased, else 0 (irrelevant)
            g = args.gamma if pol == "phased" else 0.0
            
            model_df, final_agents = run_single_simulation(pol, g, alpha, seed)
            
            model_df["policy"] = pol
            model_df["run"] = i
            model_df["step"] = model_df.index
            all_time_series.append(model_df)
            
            # Final stats
            churn_cnt = model_df["Cumulative Churn"].iloc[-1]
            total_rev = model_df["Total Monthly Revenue"].sum() # Aggregate over 6 months
            
            all_final.append({
                "policy": pol,
                "run": i,
                "total_churn": churn_cnt,
                "total_6m_revenue": total_rev
            })
            
    # Save results
    ensure_output_dirs()

    ts_df = pd.concat(all_time_series)
    ts_df.to_csv(f"{DATA_DIR}/timeseries.csv", index=False)

    final_df = pd.DataFrame(all_final)
    final_df.to_csv(f"{DATA_DIR}/final_results.csv", index=False)

    plt.figure(figsize=(10, 6))
    sns.lineplot(data=ts_df, x="step", y="Cumulative Churn", hue="policy")
    plt.title("Cumulative Churn over Time")
    plt.savefig(f"{FIGURE_DIR}/churn_over_time.png")

    print(f"Simulation complete. Results written to {DATA_DIR}/.")
    print("Run 'uv run visualize_results.py' to regenerate the analysis figures.")

if __name__ == "__main__":
    main()
