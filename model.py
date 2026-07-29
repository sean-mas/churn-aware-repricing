from mesa import Model
from mesa.datacollection import DataCollector
import numpy as np
from agents import CustomerAgent, RMAgent
from utils import fee_bps_target

class RepricingModel(Model):
    """
    Simulation of a repricing campaign.
    """
    def __init__(self, 
                 policy: str = "baseline", 
                 phasing_gamma: float = 0.7, 
                 underpricing_threshold_bps: float = 5.0,
                 churn_alpha: float = -4.0, 
                 churn_beta: float = 0.1, # Sensitivity slope
                 seed: int | None = None,
                 months: int = 6):
        
        super().__init__(seed=seed)
        self.policy = policy
        self.phasing_gamma = phasing_gamma
        self.underpricing_threshold_bps = underpricing_threshold_bps
        self.churn_alpha = churn_alpha
        self.churn_beta = churn_beta
        self.months = months
        
        # In Mesa 3.0+, we use self.random (stdlib) or self.rng (numpy)
        # self.rng is already initialized by super().__init__ if seed is provided.
        # But we want to ensure we have a convenient numpy generator if needed.
        # usage: self.rng.random() or self.rng.normal(...)
        
        # Initialization parameters (fixed)
        self.num_rms = 100
        self.customers_per_rm = 30
        self.num_customers = self.num_rms * self.customers_per_rm
        
        self.running = True
        
        self._init_agents()
        
        # Data Collection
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
                "Churn Prob": lambda a: getattr(a, "churn_prob", None)
            }
        )
        
        # Collect initial state
        self.datacollector.collect(self)

    def _init_agents(self):
        # Create RMs and Customers
        cust_id_counter = 0
        
        for i in range(self.num_rms):
            rm = RMAgent(model=self, unique_id=f"RM_{i}", customers=[])
            # Agent is automatically registered to self.agents
            
            # RM Specific Discount Style
            discount_mu = self.rng.normal(-30, 10)
            discount_sigma = self.rng.uniform(5, 20)
            
            rm_customers = []
            for j in range(self.customers_per_rm):
                # Customer Attributes
                aum = self.rng.uniform(3, 30)
                rel_strength = self.rng.beta(5, 2)
                price_sens = self.rng.beta(2, 5)
                
                # Fee Initialization
                target = fee_bps_target(aum)
                discount = self.rng.normal(discount_mu, discount_sigma)
                
                # Ensure discount is usually negative (underpriced), but clamp fee
                initial_fee = target + discount
                initial_fee = np.clip(initial_fee, 50.0, 400.0) # Sanity clamp
                
                cust = CustomerAgent(
                    unique_id=cust_id_counter,
                    model=self,
                    aum_m=aum,
                    fee_bps_current=initial_fee,
                    price_sensitivity=price_sens,
                    relationship_strength=rel_strength
                )
                cust_id_counter += 1
                rm_customers.append(cust)
                # self.agents.add(cust) # Automatic
            
            rm.customers = rm_customers

    def step(self):
        # Mesa increments self.steps before this body runs, so the first call
        # is month 1 and the guard must fire only once month `months` is done.
        if self.steps > self.months:
            self.running = False
            return


        # Agent activation: Random order (equivalent to RandomActivation)
        self.agents.shuffle_do("step")
        
        self.datacollector.collect(self)

# Reporter Functions
# In Mesa 3.0, model.agents is the AgentSet
def compute_total_aum(model):
    return sum([a.aum_m for a in model.agents if isinstance(a, CustomerAgent) and not a.churned])

def compute_monthly_revenue(model):
    # Revenue = (Fee bps / 10000) * (AUM * 1e6) / 12
    revenue = 0
    for a in model.agents:
        if isinstance(a, CustomerAgent) and not a.churned:
            revenue += (a.fee_bps_current / 10000.0) * (a.aum_m * 1e6) / 12.0
    return revenue

def compute_cumulative_churn(model):
    return sum([1 for a in model.agents if isinstance(a, CustomerAgent) and a.churned])

def compute_avg_fee_bps(model):
    fees = [a.fee_bps_current for a in model.agents if isinstance(a, CustomerAgent) and not a.churned]
    return np.mean(fees) if fees else 0.0

def compute_repriced_count(model):
    return sum([1 for a in model.agents if isinstance(a, CustomerAgent) and a.repriced])
