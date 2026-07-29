import numpy as np

def fee_rate_target(aum_m: float) -> float:
    """
    Calculates the target fee rate (percentage p.a.) based on AUM.
    Linear interpolation:
    3M -> 2.5%
    30M -> 1.0%
    """
    if aum_m <= 3.0:
        return 0.025
    elif aum_m >= 30.0:
        return 0.010
    else:
        # Linear interpolation
        # slope = (y2 - y1) / (x2 - x1)
        # y = y1 + slope * (x - x1)
        slope = (0.010 - 0.025) / (30.0 - 3.0)
        return 0.025 + slope * (aum_m - 3.0)

def fee_bps_target(aum_m: float) -> float:
    """Calculates target fee in basis points."""
    rate = fee_rate_target(aum_m)
    return rate * 10000.0

def calculate_churn_probability(delta_fee_bps: float, 
                                alpha: float, 
                                beta: float, 
                                price_sensitivity: float, 
                                relationship_strength: float) -> float:
    """
    Calculates churn probability using a logit model with modifiers.
    
    Args:
        delta_fee_bps: Change in fee in basis points.
        alpha: Intercept for logit (calibration parameter).
        beta: Coefficient for delta_fee (sensitivity/slope).
        price_sensitivity: Agent specific multiplier [0, 1].
        relationship_strength: Agent specific mitigator [0, 1].
    """
    # Damping for small increases
    eff_delta = delta_fee_bps
    if eff_delta < 15.0:
        eff_delta *= 0.3
    
    # Logit base probability
    # p0 = 1 / (1 + exp(-(alpha + beta * delta)))
    # We assume 'alpha' is negative enough to keep base churn low when delta is 0
    exponent = -(alpha + beta * eff_delta)
    
    # Avoid overflow
    if exponent > 700:
        p0 = 0.0
    elif exponent < -700:
        p0 = 1.0
    else:
        p0 = 1.0 / (1.0 + np.exp(exponent))
        
    # Apply modifiers
    # p = p0 * sensitivity * (1 - relationship^2)
    p = p0 * price_sensitivity * (1.0 - relationship_strength**2)
    
    return np.clip(p, 0.0, 1.0)
