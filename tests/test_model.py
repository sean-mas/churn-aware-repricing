"""Tests for the model mechanics: horizon, policies, capacity and determinism."""

import pytest

from agents import CustomerAgent
from model import RepricingModel, compute_monthly_revenue

# A deliberately small book so the tests stay fast.
SMALL_BOOK = {"num_rms": 3, "customers_per_rm": 6}


def build(policy="hard", seed=42, **overrides):
    params = {**SMALL_BOOK, "policy": policy, "seed": seed, "months": 6}
    params.update(overrides)
    return RepricingModel(**params)


def run(policy="hard", seed=42, **overrides):
    """Runs a model to completion and returns (model, time series dataframe)."""
    model = build(policy, seed, **overrides)
    for _ in range(model.months):
        model.step()
    return model, model.datacollector.get_model_vars_dataframe()


def customers(model):
    return [a for a in model.agents if isinstance(a, CustomerAgent)]


class TestHorizon:
    def test_collects_month_zero_plus_every_month(self):
        model, df = run()
        assert len(df) == model.months + 1

    def test_every_month_reprices_including_the_last(self):
        """Regression: the sixth month used to be skipped entirely.

        With capacity 1 and 6 clients per RM the campaign needs all six months,
        so a truncated horizon leaves clients unrepriced.
        """
        model, df = run(
            repricing_capacity_per_month=1,
            underpricing_threshold_bps=-1e9,  # make every client a candidate
        )
        repriced = df["Repriced Count"]
        assert repriced.iloc[-1] == model.num_customers
        assert repriced.is_monotonic_increasing
        # The final month must still do work, not sit idle.
        assert repriced.iloc[-1] > repriced.iloc[-2]

    def test_months_parameter_is_respected(self):
        _, df = run(months=3)
        assert len(df) == 4


class TestPolicies:
    def test_baseline_never_reprices_or_churns(self):
        model, df = run(policy="baseline")
        assert df["Cumulative Churn"].max() == 0
        assert df["Repriced Count"].max() == 0
        assert not any(c.repriced for c in customers(model))

    def test_hard_closes_the_whole_gap(self):
        model, _ = run(policy="hard")
        repriced = [c for c in customers(model) if c.repriced]
        assert repriced, "expected the campaign to reprice somebody"
        for c in repriced:
            assert c.fee_bps_current == pytest.approx(c.fee_bps_target)

    def test_phased_closes_only_gamma_of_the_gap(self):
        gamma = 0.7
        model, _ = run(policy="phased", phasing_gamma=gamma)
        repriced = [c for c in customers(model) if c.repriced]
        assert repriced
        for c in repriced:
            # A gamma share of the original gap was closed, so a (1 - gamma)
            # share of it must remain.
            original_gap = c.delta_fee_bps / gamma
            assert c.underpricing_bps == pytest.approx(original_gap * (1 - gamma))

    def test_phased_churns_less_than_hard(self):
        """The central trade-off: a softer shock should retain more clients."""
        hard_churn = sum(
            run(policy="hard", seed=s)[1]["Cumulative Churn"].iloc[-1]
            for s in range(20)
        )
        phased_churn = sum(
            run(policy="phased", seed=s)[1]["Cumulative Churn"].iloc[-1]
            for s in range(20)
        )
        assert phased_churn < hard_churn

    def test_repricing_raises_the_average_fee(self):
        _, df = run(policy="hard")
        assert df["Avg Fee bps"].iloc[-1] > df["Avg Fee bps"].iloc[0]

    def test_apply_repricing_rejects_a_non_repricing_policy(self):
        model = build()
        customer = customers(model)[0]
        with pytest.raises(ValueError, match="does not reprice"):
            customer.apply_repricing("baseline", 0.7)


class TestCapacity:
    def test_monthly_repricing_never_exceeds_capacity(self):
        capacity = 2
        model, df = run(
            repricing_capacity_per_month=capacity,
            underpricing_threshold_bps=-1e9,
        )
        monthly = df["Repriced Count"].diff().dropna()
        assert monthly.max() <= capacity * model.num_rms

    def test_clients_close_to_target_are_left_alone(self):
        """A high threshold should stop the campaign finding any candidates."""
        _, df = run(underpricing_threshold_bps=1e9)
        assert df["Repriced Count"].max() == 0


class TestDeterminism:
    def test_same_seed_reproduces_the_run(self):
        _, first = run(seed=7)
        _, second = run(seed=7)
        assert first.equals(second)

    def test_different_seeds_diverge(self):
        _, first = run(seed=7)
        _, second = run(seed=8)
        assert not first.equals(second)


class TestReporters:
    def test_churned_clients_stop_producing_revenue(self):
        model = build()
        before = compute_monthly_revenue(model)
        customers(model)[0].churned = True
        assert compute_monthly_revenue(model) < before

    def test_book_size_is_derived_from_the_population(self):
        model = build()
        assert model.num_customers == model.num_rms * model.customers_per_rm
        assert len(customers(model)) == model.num_customers
