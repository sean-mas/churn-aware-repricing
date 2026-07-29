import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os


def plot_churn_over_time(ts_df, save=False):
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.lineplot(data=ts_df, x="step", y="Cumulative Churn", hue="policy", ax=ax)
    ax.set_title("Cumulative Churn over Time (6 Months)")
    ax.set_ylabel("Customers Churned (Count)")
    ax.set_xlabel("Month")
    if save:
        os.makedirs("outputs/figures", exist_ok=True)
        fig.savefig("outputs/figures/1_churn_over_time.png")
    return fig


def plot_aum_over_time(ts_df, save=False):
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.lineplot(data=ts_df, x="step", y="Total AUM", hue="policy", ax=ax)
    ax.set_title("Total AUM Evolution")
    ax.set_ylabel("AUM (M)")
    if save:
        os.makedirs("outputs/figures", exist_ok=True)
        fig.savefig("outputs/figures/2_aum_over_time.png")
    return fig


def plot_revenue_comparison(final_df, baseline_rev, save=False):
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=final_df, x="policy", y="total_6m_revenue", ax=ax, errorbar="sd")
    ax.axhline(baseline_rev, color="r", linestyle="--", label="Baseline Mean")
    ax.set_title("Total 6-Month Revenue by Policy")
    ax.set_ylabel("Total Revenue (EUR)")
    ax.legend()
    if save:
        os.makedirs("outputs/figures", exist_ok=True)
        fig.savefig("outputs/figures/3_revenue_comparison.png")
    return fig


def plot_oat_heatmap(oat_df, save=False):
    pivot_churn = oat_df.pivot_table(
        values="mean_churn", index="alpha", columns="gamma"
    )
    pivot_uplift = oat_df.pivot_table(
        values="mean_uplift", index="alpha", columns="gamma"
    )

    fig, ax = plt.subplots(1, 2, figsize=(16, 6))

    sns.heatmap(pivot_churn, annot=True, fmt=".2%", cmap="Reds", ax=ax[0])
    ax[0].set_title("OAT: Mean Churn Rate")

    sns.heatmap(pivot_uplift, annot=True, fmt=".2%", cmap="Greens", ax=ax[1])
    ax[1].set_title("OAT: Mean Profit Uplift")

    if save:
        os.makedirs("outputs/figures", exist_ok=True)
        fig.savefig("outputs/figures/4_oat_heatmap.png")
    return fig


def visualize_and_interpret():
    print("Loading data...")
    try:
        ts_df = pd.read_csv("outputs/data/timeseries.csv")
        final_df = pd.read_csv("outputs/data/final_results.csv")
        oat_df = (
            pd.read_csv("outputs/data/oat_results.csv")
            if os.path.exists("outputs/data/oat_results.csv")
            else None
        )
    except FileNotFoundError:
        print("Data not found. Please run the simulation first.")
        return

    sns.set_theme(style="whitegrid")

    # 1. Churn Over Time
    fig1 = plot_churn_over_time(ts_df, save=True)
    plt.close(fig1)
    print("Generated outputs/figures/1_churn_over_time.png")

    # 2. AUM Over Time
    fig2 = plot_aum_over_time(ts_df, save=True)
    plt.close(fig2)
    print("Generated outputs/figures/2_aum_over_time.png")

    # 3. Revenue — needs the baseline arm to express uplift against.
    rev_stats = final_df.groupby("policy")["total_6m_revenue"].agg(["mean", "std"])
    if "baseline" in rev_stats.index:
        baseline_rev = rev_stats.loc["baseline", "mean"]
        fig3 = plot_revenue_comparison(final_df, baseline_rev, save=True)
        plt.close(fig3)
        print("Generated outputs/figures/3_revenue_comparison.png")
    else:
        print(
            "Skipping revenue comparison: no baseline arm in the data. "
            "Re-run with '--policy all' to compare policies."
        )

    # 4. OAT
    if oat_df is not None:
        fig4 = plot_oat_heatmap(oat_df, save=True)
        plt.close(fig4)
        print("Generated outputs/figures/4_oat_heatmap.png")


if __name__ == "__main__":
    visualize_and_interpret()
