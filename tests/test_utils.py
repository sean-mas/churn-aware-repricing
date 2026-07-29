from utils import calculate_churn_probability

def test_churn_prob_zero_delta():
    # Test that delta=0 does not produce > 1% churn
    prob = calculate_churn_probability(
        delta_fee_bps=0.0,
        alpha=-5.0,
        beta=0.1,
        price_sensitivity=1.0,
        relationship_strength=0.0
    )
    assert prob <= 0.01

def test_churn_prob_high_delta():
    # Test that > 700bps correctly clips to 1.0 (or very close)
    # The exponent is -(alpha + beta * eff_delta). If exponent > 700, it should be 1.0.
    prob = calculate_churn_probability(
        delta_fee_bps=8000.0, # Large enough to trigger the >700 condition when beta=0.1
        alpha=-4.0,
        beta=0.1,
        price_sensitivity=1.0, # max sensitivity
        relationship_strength=0.0 # no mitigator
    )
    assert prob >= 0.99
    
    # Also verify the exact exponent clip logic (exponent > 700 -> p0 = 0.0 which means no overflow error but result is 0.0??)
    # Wait, if exponent > 700, p0 = 0.0 . The exponent is -(alpha + beta * eff_delta).
    # If delta is positive, eff_delta is positive. beta is positive.
    # So exponent is negative.
    # Therefore exponent < -700 should be the one clipping to 1.0.
    # Let's check utils.py again:
    # exponent = -(alpha + beta * eff_delta)
    # if exponent < -700: p0 = 1.0
    # Let's pass large delta_fee_bps to get exponent < -700.
    
def test_churn_prob_bounds():
    prob = calculate_churn_probability(
        delta_fee_bps=10000.0,
        alpha=-4.0,
        beta=0.1,
        price_sensitivity=1.0,
        relationship_strength=0.0
    )
    assert prob == 1.0
