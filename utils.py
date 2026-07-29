"""Fee schedule and churn probability for the repricing model.

These are the model's structural rules rather than experiment knobs, so the
constants live here instead of in config.yaml.
"""

import numpy as np

# Target fee schedule: larger portfolios pay a lower rate. The rate is linearly
# interpolated between the two anchor points and flat outside them.
FEE_ANCHOR_LOW = (3.0, 0.025)  # 3M AUM -> 2.5% p.a.
FEE_ANCHOR_HIGH = (30.0, 0.010)  # 30M AUM -> 1.0% p.a.

# A fee rise this small reads as an administrative adjustment rather than a
# price shock, so only a fraction of it feeds into the churn decision.
SMALL_INCREASE_BPS = 15.0
SMALL_INCREASE_DAMPING = 0.3

# Beyond this the exponential overflows float64; the probability has already
# saturated by then, so clamp instead.
_EXP_LIMIT = 700.0


def fee_rate_target(aum_m: float) -> float:
    """Target fee rate p.a. as a decimal, for a client with `aum_m` million."""
    low_aum, low_rate = FEE_ANCHOR_LOW
    high_aum, high_rate = FEE_ANCHOR_HIGH

    if aum_m <= low_aum:
        return low_rate
    if aum_m >= high_aum:
        return high_rate

    slope = (high_rate - low_rate) / (high_aum - low_aum)
    return low_rate + slope * (aum_m - low_aum)


def fee_bps_target(aum_m: float) -> float:
    """Target fee in basis points."""
    return fee_rate_target(aum_m) * 10_000.0


def calculate_churn_probability(
    delta_fee_bps: float,
    alpha: float,
    beta: float,
    price_sensitivity: float,
    relationship_strength: float,
) -> float:
    """Churn probability for one client after a fee increase.

    A standard logit gives the generic response to a price rise; the two
    multipliers add the heterogeneity that matters in wealth management:

        P(churn) = p0 * S * (1 - R^2)

    S (price sensitivity) lets clients react differently to the same increase.
    (1 - R^2) lets a strong adviser relationship absorb the price annoyance,
    quadratically, so trust is weighted disproportionately.

    Args:
        delta_fee_bps: Fee increase in basis points.
        alpha: Logit intercept, calibrated to a realistic baseline churn level.
        beta: Logit slope on the fee increase.
        price_sensitivity: Client-specific multiplier in [0, 1].
        relationship_strength: Client-specific mitigator in [0, 1].
    """
    eff_delta = delta_fee_bps
    if eff_delta < SMALL_INCREASE_BPS:
        eff_delta *= SMALL_INCREASE_DAMPING

    exponent = -(alpha + beta * eff_delta)
    if exponent > _EXP_LIMIT:
        p0 = 0.0
    elif exponent < -_EXP_LIMIT:
        p0 = 1.0
    else:
        p0 = 1.0 / (1.0 + np.exp(exponent))

    p = p0 * price_sensitivity * (1.0 - relationship_strength**2)
    return float(np.clip(p, 0.0, 1.0))
