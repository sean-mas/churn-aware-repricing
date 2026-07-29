"""Agents for the repricing model: private banking clients and their RMs."""

from mesa import Agent, Model

from utils import calculate_churn_probability, fee_bps_target


class CustomerAgent(Agent):
    """A private banking client with an inherited fee and a target fee.

    Clients are passive: they never act on their own, they only react to being
    repriced by their relationship manager.
    """

    def __init__(
        self,
        model: Model,
        aum_m: float,
        fee_bps_current: float,
        price_sensitivity: float,
        relationship_strength: float,
    ):
        super().__init__(model)

        self.aum_m = aum_m
        self.fee_bps_current = fee_bps_current
        self.price_sensitivity = price_sensitivity
        self.relationship_strength = relationship_strength

        self.fee_bps_target = fee_bps_target(self.aum_m)
        self.repriced = False
        self.month_repriced = None
        self.churned = False
        self.churn_prob = 0.0
        self.delta_fee_bps = 0.0

        self.compute_underpricing()

    def compute_underpricing(self):
        """How far below the target fee this client currently sits, in bps."""
        self.underpricing_bps = self.fee_bps_target - self.fee_bps_current

    def apply_repricing(self, policy: str, phasing_gamma: float):
        """Raises the fee according to the policy and records the delta.

        `hard` closes the whole gap to target at once; `phased` closes only
        `phasing_gamma` of it, trading uplift for a smaller price shock.
        """
        if self.churned:
            return

        gap = self.fee_bps_target - self.fee_bps_current
        if policy == "hard":
            new_fee = self.fee_bps_target
        elif policy == "phased":
            new_fee = self.fee_bps_current + phasing_gamma * gap
        else:
            raise ValueError(
                f"{policy!r} does not reprice; expected 'hard' or 'phased'"
            )

        self.delta_fee_bps = new_fee - self.fee_bps_current
        self.fee_bps_current = new_fee
        self.repriced = True
        self.month_repriced = self.model.steps
        self.compute_underpricing()

    def step(self):
        pass


class RMAgent(Agent):
    """A relationship manager working through their own portfolio."""

    def __init__(
        self,
        model: Model,
        customers: list["CustomerAgent"],
        repricing_capacity_per_month: int = 5,
    ):
        super().__init__(model)
        self.customers = customers
        self.repricing_capacity_per_month = repricing_capacity_per_month

    def select_customers_to_reprice(self):
        """Picks this month's candidates: the most underpriced clients first.

        Capacity is the binding constraint, so RMs work down their portfolio
        worst-first and clients priced close to target are left alone.
        """
        candidates = [
            c
            for c in self.customers
            if not c.churned
            and not c.repriced
            and c.underpricing_bps > self.model.underpricing_threshold_bps
        ]
        candidates.sort(key=lambda c: c.underpricing_bps, reverse=True)
        return candidates[: self.repricing_capacity_per_month]

    def reprice_selected(self):
        """Reprices this month's candidates and draws their churn outcome."""
        if self.model.policy == "baseline":
            return

        for customer in self.select_customers_to_reprice():
            customer.apply_repricing(self.model.policy, self.model.phasing_gamma)

            customer.churn_prob = calculate_churn_probability(
                customer.delta_fee_bps,
                self.model.churn_alpha,
                self.model.churn_beta,
                customer.price_sensitivity,
                customer.relationship_strength,
            )

            if self.model.random.random() < customer.churn_prob:
                customer.churned = True

    def step(self):
        self.reprice_selected()
