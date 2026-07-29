"""Mesa model for a multi-month fee-repricing campaign."""

import numpy as np
from mesa import Model
from mesa.datacollection import DataCollector

from agents import CustomerAgent, RMAgent
from utils import fee_bps_target

# Distribution assumptions for the simulated client book. These describe the
# structure of the bank rather than the experiment, so they are deliberately not
# exposed in config.yaml -- see the README on which parameters are sweepable.
AUM_RANGE_M = (3.0, 30.0)  # uniform draw of assets under management, millions
RELATIONSHIP_BETA = (5.0, 2.0)  # beta draw, skewed towards loyal clients
PRICE_SENSITIVITY_BETA = (2.0, 5.0)  # beta draw, skewed towards tolerant clients
RM_DISCOUNT_MU = (-30.0, 10.0)  # normal draw of an RM's average legacy discount, bps
RM_DISCOUNT_SIGMA_RANGE = (5.0, 20.0)  # uniform draw of that RM's discount spread
FEE_BPS_BOUNDS = (50.0, 400.0)  # plausibility clamp on inherited legacy fees


class RepricingModel(Model):
    """A book of clients repriced month by month under one pricing policy.

    Relationship managers pick their most underpriced clients each month, raise
    their fee according to the policy, and each repriced client then draws
    against their individual churn probability.
    """

    def __init__(
        self,
        policy: str = "baseline",
        phasing_gamma: float = 0.7,
        underpricing_threshold_bps: float = 5.0,
        churn_alpha: float = -4.0,
        churn_beta: float = 0.1,
        seed: int | None = None,
        months: int = 6,
        num_rms: int = 100,
        customers_per_rm: int = 30,
        repricing_capacity_per_month: int = 5,
    ):
        super().__init__(seed=seed)
        self.policy = policy
        self.phasing_gamma = phasing_gamma
        self.underpricing_threshold_bps = underpricing_threshold_bps
        self.churn_alpha = churn_alpha
        self.churn_beta = churn_beta
        self.months = months

        self.num_rms = num_rms
        self.customers_per_rm = customers_per_rm
        self.repricing_capacity_per_month = repricing_capacity_per_month
        self.num_customers = num_rms * customers_per_rm

        self.running = True

        self._init_agents()

        self.datacollector = DataCollector(
            model_reporters={
                "Total AUM": compute_total_aum,
                "Total Monthly Revenue": compute_monthly_revenue,
                "Cumulative Churn": compute_cumulative_churn,
                "Avg Fee bps": compute_avg_fee_bps,
                "Repriced Count": compute_repriced_count,
            },
            agent_reporters={
                "AUM": lambda a: getattr(a, "aum_m", None),
                "Fee Current": lambda a: getattr(a, "fee_bps_current", None),
                "Fee Target": lambda a: getattr(a, "fee_bps_target", None),
                "Churned": lambda a: getattr(a, "churned", None),
                "Repriced": lambda a: getattr(a, "repriced", None),
                "Churn Prob": lambda a: getattr(a, "churn_prob", None),
            },
        )

        # Month 0: the book as inherited, before any repricing.
        self.datacollector.collect(self)

    def _init_agents(self):
        """Builds each RM's portfolio with its own legacy discounting style."""
        for _ in range(self.num_rms):
            rm = RMAgent(
                model=self,
                customers=[],
                repricing_capacity_per_month=self.repricing_capacity_per_month,
            )

            # Each RM has discounted historically in their own way, which is why
            # underpricing is clustered by portfolio rather than spread evenly.
            discount_mu = self.rng.normal(*RM_DISCOUNT_MU)
            discount_sigma = self.rng.uniform(*RM_DISCOUNT_SIGMA_RANGE)

            for _ in range(self.customers_per_rm):
                aum = self.rng.uniform(*AUM_RANGE_M)
                rel_strength = self.rng.beta(*RELATIONSHIP_BETA)
                price_sens = self.rng.beta(*PRICE_SENSITIVITY_BETA)

                target = fee_bps_target(aum)
                discount = self.rng.normal(discount_mu, discount_sigma)
                initial_fee = np.clip(target + discount, *FEE_BPS_BOUNDS)

                rm.customers.append(
                    CustomerAgent(
                        model=self,
                        aum_m=aum,
                        fee_bps_current=initial_fee,
                        price_sensitivity=price_sens,
                        relationship_strength=rel_strength,
                    )
                )

    def step(self):
        # Mesa increments self.steps before this body runs, so the first call is
        # month 1 and the guard must fire only once month `months` is done.
        if self.steps > self.months:
            self.running = False
            return

        self.agents.shuffle_do("step")
        self.datacollector.collect(self)


def _active_customers(model):
    """Clients still on the book: customer agents that have not churned."""
    return [a for a in model.agents if isinstance(a, CustomerAgent) and not a.churned]


def compute_total_aum(model):
    return sum(a.aum_m for a in _active_customers(model))


def compute_monthly_revenue(model):
    """Fee revenue for one month, in EUR."""
    return sum(
        (a.fee_bps_current / 10_000.0) * (a.aum_m * 1e6) / 12.0
        for a in _active_customers(model)
    )


def compute_cumulative_churn(model):
    return sum(1 for a in model.agents if isinstance(a, CustomerAgent) and a.churned)


def compute_avg_fee_bps(model):
    fees = [a.fee_bps_current for a in _active_customers(model)]
    return np.mean(fees) if fees else 0.0


def compute_repriced_count(model):
    return sum(1 for a in model.agents if isinstance(a, CustomerAgent) and a.repriced)
