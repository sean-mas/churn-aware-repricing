"""Plotting helpers for the repricing experiment.

Each plot function takes a dataframe and returns a figure, so the notebook can
display them inline while this module's __main__ writes them to disk.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

DATA_DIR = "outputs/data"
FIGURE_DIR = "outputs/figures"

CHURN_COLOUR = "#c0392b"
UPLIFT_COLOUR = "#1e8449"

# Seaborn's confidence bands are bootstrapped, so without a fixed seed the same
# data renders slightly different figures each time.
BOOTSTRAP_SEED = 0


def _save(fig, filename):
    os.makedirs(FIGURE_DIR, exist_ok=True)
    path = f"{FIGURE_DIR}/{filename}"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    return path


def policy_summary(final_df, num_customers=3000):
    """Per-policy churn and revenue, with uplift measured against baseline."""
    summary = final_df.groupby("policy").agg(
        churn_mean=("total_churn", "mean"),
        churn_sd=("total_churn", "std"),
        revenue_mean=("total_6m_revenue", "mean"),
        revenue_sd=("total_6m_revenue", "std"),
    )
    summary["churn_pct"] = summary.churn_mean / num_customers * 100

    if "baseline" in summary.index:
        baseline = summary.loc["baseline", "revenue_mean"]
        summary["uplift_pct"] = (summary.revenue_mean - baseline) / baseline * 100
    else:
        summary["uplift_pct"] = float("nan")

    return summary


def plot_churn_over_time(ts_df, save=False):
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.lineplot(
        data=ts_df,
        x="step",
        y="Cumulative Churn",
        hue="policy",
        ax=ax,
        seed=BOOTSTRAP_SEED,
    )
    ax.set_title("Cumulative churn over the campaign (mean of 50 runs, 95% CI)")
    ax.set_ylabel("Clients lost (count)")
    ax.set_xlabel("Month")
    if save:
        _save(fig, "1_churn_over_time.png")
    return fig


def plot_aum_over_time(ts_df, save=False):
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.lineplot(
        data=ts_df,
        x="step",
        y="Total AUM",
        hue="policy",
        ax=ax,
        seed=BOOTSTRAP_SEED,
    )
    ax.set_title("Assets under management retained")
    ax.set_ylabel("AUM (EUR million)")
    ax.set_xlabel("Month")
    if save:
        _save(fig, "2_aum_over_time.png")
    return fig


def plot_revenue_comparison(final_df, baseline_rev, save=False):
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(
        data=final_df,
        x="policy",
        y="total_6m_revenue",
        ax=ax,
        errorbar="sd",
        seed=BOOTSTRAP_SEED,
    )
    ax.axhline(baseline_rev, color=CHURN_COLOUR, linestyle="--", label="Baseline mean")
    ax.set_title("Six-month fee revenue by policy (error bars: 1 SD)")
    ax.set_ylabel("Revenue (EUR)")
    ax.set_xlabel("Policy")
    ax.legend()
    if save:
        _save(fig, "3_revenue_comparison.png")
    return fig


def plot_oat_sensitivity(oat_df, save=False):
    """One panel per swept parameter, churn against uplift on twin axes.

    A heatmap would be the wrong form here: the sweep is one-at-a-time, so the
    parameter grid is a sparse cross rather than a filled surface.
    """
    swept = [
        ("gamma", "Phasing factor gamma", "Share of the fee gap closed per event"),
        ("alpha", "Churn intercept alpha", "Logit intercept of the churn model"),
    ]
    fig, axes = plt.subplots(1, len(swept), figsize=(13, 5))

    for ax, (param, title, xlabel) in zip(axes, swept):
        subset = oat_df[oat_df.param_varied == param].sort_values(param)
        if subset.empty:
            ax.set_visible(False)
            continue

        x = subset[param]
        ax.plot(x, subset.mean_churn * 100, "o-", color=CHURN_COLOUR, label="Churn")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Mean churn (% of book)", color=CHURN_COLOUR)
        ax.tick_params(axis="y", labelcolor=CHURN_COLOUR)
        ax.set_xticks(list(x))
        ax.grid(True, alpha=0.3)

        twin = ax.twinx()
        twin.plot(
            x, subset.mean_uplift * 100, "s--", color=UPLIFT_COLOUR, label="Uplift"
        )
        twin.set_ylabel("Mean revenue uplift (%)", color=UPLIFT_COLOUR)
        twin.tick_params(axis="y", labelcolor=UPLIFT_COLOUR)
        twin.grid(False)

        ax.set_title(f"Sensitivity to {title}")

    fig.suptitle(
        "One-at-a-time sensitivity, 20 runs per point. Gamma buys uplift by "
        "spending churn; a more churn-prone book costs both.",
        y=1.02,
    )
    fig.tight_layout()
    if save:
        _save(fig, "4_oat_sensitivity.png")
    return fig


def visualize_and_interpret():
    print("Loading data...")
    try:
        ts_df = pd.read_csv(f"{DATA_DIR}/timeseries.csv")
        final_df = pd.read_csv(f"{DATA_DIR}/final_results.csv")
    except FileNotFoundError:
        print("Data not found. Run 'uv run run_simulation.py' first.")
        return

    oat_path = f"{DATA_DIR}/oat_results.csv"
    oat_df = pd.read_csv(oat_path) if os.path.exists(oat_path) else None

    sns.set_theme(style="whitegrid")

    for fig, name in (
        (plot_churn_over_time(ts_df, save=True), "1_churn_over_time.png"),
        (plot_aum_over_time(ts_df, save=True), "2_aum_over_time.png"),
    ):
        plt.close(fig)
        print(f"Generated {FIGURE_DIR}/{name}")

    summary = policy_summary(final_df)
    if "baseline" in summary.index:
        fig = plot_revenue_comparison(
            final_df, summary.loc["baseline", "revenue_mean"], save=True
        )
        plt.close(fig)
        print(f"Generated {FIGURE_DIR}/3_revenue_comparison.png")
    else:
        print(
            "Skipping revenue comparison: no baseline arm in the data. "
            "Re-run with '--policy all' to compare policies."
        )

    if oat_df is not None:
        fig = plot_oat_sensitivity(oat_df, save=True)
        plt.close(fig)
        print(f"Generated {FIGURE_DIR}/4_oat_sensitivity.png")

    print()
    print("Policy summary")
    print(summary[["churn_mean", "churn_pct", "revenue_mean", "uplift_pct"]].round(2))


if __name__ == "__main__":
    visualize_and_interpret()
