"""Tests for the fee schedule and the churn probability function."""

import pytest

from utils import (
    FEE_ANCHOR_HIGH,
    FEE_ANCHOR_LOW,
    SMALL_INCREASE_BPS,
    calculate_churn_probability,
    fee_bps_target,
    fee_rate_target,
)


def churn(delta, alpha=-4.0, beta=0.1, sensitivity=1.0, relationship=0.0):
    """Convenience wrapper with the calibrated defaults."""
    return calculate_churn_probability(delta, alpha, beta, sensitivity, relationship)


class TestFeeSchedule:
    def test_anchor_points_are_exact(self):
        low_aum, low_rate = FEE_ANCHOR_LOW
        high_aum, high_rate = FEE_ANCHOR_HIGH
        assert fee_rate_target(low_aum) == pytest.approx(low_rate)
        assert fee_rate_target(high_aum) == pytest.approx(high_rate)

    def test_flat_outside_the_anchors(self):
        """Very small and very large portfolios do not extrapolate off the curve."""
        assert fee_rate_target(0.5) == pytest.approx(FEE_ANCHOR_LOW[1])
        assert fee_rate_target(500.0) == pytest.approx(FEE_ANCHOR_HIGH[1])

    def test_larger_portfolios_pay_a_lower_rate(self):
        rates = [fee_rate_target(aum) for aum in (3, 8, 15, 22, 30)]
        assert rates == sorted(rates, reverse=True)

    def test_midpoint_is_linearly_interpolated(self):
        midpoint_aum = (FEE_ANCHOR_LOW[0] + FEE_ANCHOR_HIGH[0]) / 2
        expected = (FEE_ANCHOR_LOW[1] + FEE_ANCHOR_HIGH[1]) / 2
        assert fee_rate_target(midpoint_aum) == pytest.approx(expected)

    def test_bps_conversion(self):
        assert fee_bps_target(FEE_ANCHOR_LOW[0]) == pytest.approx(250.0)
        assert fee_bps_target(FEE_ANCHOR_HIGH[0]) == pytest.approx(100.0)


class TestChurnProbability:
    def test_no_fee_change_keeps_churn_low(self):
        """With no price shock the logit intercept alone must stay modest."""
        assert churn(0.0, alpha=-5.0) <= 0.01

    def test_rises_monotonically_with_the_increase(self):
        probs = [churn(d) for d in (0, 10, 25, 50, 100, 200)]
        assert probs == sorted(probs)

    def test_saturates_at_one_rather_than_overflowing(self):
        assert churn(10_000.0) == 1.0

    def test_stays_within_bounds_across_a_wide_range(self):
        for delta in (-500, -1, 0, 1, 15, 900, 1e6):
            assert 0.0 <= churn(delta) <= 1.0

    def test_strong_relationship_mitigates_churn(self):
        """The (1 - R^2) term must make loyal clients markedly stickier."""
        loyal = churn(80.0, relationship=0.9)
        detached = churn(80.0, relationship=0.0)
        assert loyal < detached

    def test_perfect_relationship_eliminates_churn(self):
        assert churn(500.0, relationship=1.0) == 0.0

    def test_price_sensitivity_scales_churn_linearly(self):
        base = churn(80.0, sensitivity=1.0)
        assert churn(80.0, sensitivity=0.5) == pytest.approx(base * 0.5)

    def test_zero_sensitivity_eliminates_churn(self):
        assert churn(500.0, sensitivity=0.0) == 0.0

    def test_small_increases_are_damped(self):
        """A rise below the threshold should not be treated as a full shock."""
        just_below = churn(SMALL_INCREASE_BPS - 0.01)
        just_above = churn(SMALL_INCREASE_BPS)
        assert just_below < just_above

    def test_returns_a_plain_float(self):
        """Downstream comparisons and CSV writing expect a scalar, not an array."""
        assert isinstance(churn(50.0), float)
