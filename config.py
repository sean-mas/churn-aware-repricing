"""Typed access to the defaults declared in config.yaml.

config.yaml is the single source of truth for run parameters. The CLI in
run_simulation.py loads this config and overrides individual fields, so a
parameter never has two competing defaults in the codebase.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).parent / "config.yaml"


@dataclass(frozen=True)
class Config:
    """Run parameters for one experiment."""

    num_rms: int
    customers_per_rm: int
    repricing_capacity_per_month: int
    churn_alpha: float
    churn_beta: float
    underpricing_threshold_bps: float
    phased_gamma: float
    months: int
    runs: int
    seed: int

    @property
    def num_customers(self) -> int:
        """Total client book size, derived rather than configured separately."""
        return self.num_rms * self.customers_per_rm

    def with_overrides(self, **overrides) -> "Config":
        """Returns a copy with any non-None overrides applied."""
        applied = {k: v for k, v in overrides.items() if v is not None}
        return replace(self, **applied)


def load_config(path: Path | str = CONFIG_PATH) -> Config:
    """Reads config.yaml into a Config, failing loudly on missing keys."""
    with open(path) as handle:
        raw = yaml.safe_load(handle)

    return Config(
        num_rms=raw["population"]["num_rms"],
        customers_per_rm=raw["population"]["customers_per_rm"],
        repricing_capacity_per_month=raw["population"]["repricing_capacity_per_month"],
        churn_alpha=raw["churn_model"]["alpha"],
        churn_beta=raw["churn_model"]["beta"],
        underpricing_threshold_bps=raw["policies"]["underpricing_threshold_bps"],
        phased_gamma=raw["policies"]["phased_gamma"],
        months=raw["experiment"]["months"],
        runs=raw["experiment"]["runs"],
        seed=raw["experiment"]["seed"],
    )
