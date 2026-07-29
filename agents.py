from mesa import Agent, Model
from utils import fee_bps_target, calculate_churn_probability

class CustomerAgent(Agent):
    """
    Represents a client in wealthy management.
    """
    def __init__(self, unique_id: int, model: Model, aum_m: float, fee_bps_current: float, price_sensitivity: float, relationship_strength: float):
        super().__init__(model) # Mesa 3.0: unique_id is flexible, usually handled or passed.
        # Wait, usually super().__init__(model) is enough if unique_id is set property?
        # Let's check Mesa 3.0 migration guide patterns.
        # Actually Model.register_agent handles unique_id assignment if using Model.agents.
        # BUT I passed unique_id to constructor.
        self.unique_id = unique_id
        
        self.aum_m = aum_m
        self.fee_bps_current = fee_bps_current
        self.price_sensitivity = price_sensitivity
        self.relationship_strength = relationship_strength
        
        # Derived
        self.fee_bps_target = fee_bps_target(self.aum_m)
        self.repriced = False
        self.month_repriced = None
        self.churned = False
        self.churn_prob = 0.0
        self.delta_fee_bps = 0.0
        
        self.compute_underpricing()

    def compute_underpricing(self):
        """Calculates current underpricing."""
        self.underpricing_bps = self.fee_bps_target - self.fee_bps_current

    def apply_repricing(self, policy, phasing_gamma):
        """
        Applies repricing logic based on policy.
        """
        if self.churned:
            return
            
        old_fee = self.fee_bps_current
        
        if policy == "hard":
            new_fee = self.fee_bps_target
        elif policy == "phased":
            gap = self.fee_bps_target - self.fee_bps_current
            new_fee = self.fee_bps_current + phasing_gamma * gap
        else:
             # Should not happen if baseline doesn't call this
            new_fee = self.fee_bps_current

        self.fee_bps_current = new_fee
        self.delta_fee_bps = new_fee - old_fee
        self.repriced = True
        self.month_repriced = self.model.steps 
        self.compute_underpricing()

    def step(self):
        # Customers don't do anything autonomously in this model
        pass

class RMAgent(Agent):
    """
    Relationship Manager who manages a portfolio of customers.
    """
    def __init__(self, unique_id: str, model: Model, customers: list['CustomerAgent']):
        super().__init__(model)
        self.unique_id: str = unique_id
        self.customers: list['CustomerAgent'] = customers # List of CustomerAgent objects
        self.repricing_capacity_per_month: int = 5

    def select_customers_to_reprice(self):
        """
        Selects up to capacity customers with highest underpricing > threshold.
        """
        # Filter applicable customers: not churned, not repriced
        candidates = [c for c in self.customers if not c.churned and not c.repriced]
        
        # Sort by underpricing descending
        candidates.sort(key=lambda c: c.underpricing_bps, reverse=True)
        
        # Filter by threshold
        candidates = [c for c in candidates if c.underpricing_bps > self.model.underpricing_threshold_bps]
        
        return candidates[:self.repricing_capacity_per_month]

    def reprice_selected(self):
        """
        Orchestrates selection, repricing, and churn check.
        """
        if self.model.policy == "baseline":
            return

        selected = self.select_customers_to_reprice()
        
        for customer in selected:
            # 1. Reprice
            customer.apply_repricing(self.model.policy, self.model.phasing_gamma)
            
            # 2. Calculate Churn Prob
            prob = calculate_churn_probability(
                customer.delta_fee_bps,
                self.model.churn_alpha,
                self.model.churn_beta,
                customer.price_sensitivity,
                customer.relationship_strength
            )
            customer.churn_prob = prob
            
            # 3. Churn Draw
            # Use model.random or model.rng
            # RepricingModel exposes self.random (stdlib) and self.rng (numpy)
            # Legacy code used self.model.random.random() which is stdlib.
            if self.model.random.random() < prob:
                customer.churned = True

    def step(self):
        self.reprice_selected()
